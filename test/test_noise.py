import json
from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_filters import matrix_filter
from test_synth import check_audio
from test_synth_demo import publish_flac
from ufor import envelfo, synth_trace
from ufor.events import ControlChange, Release, Trigger
from ufor.instrument_trace import VoiceRetirement
from ufor.samples.processing import FilterOrder, ResonantFilter
from ufor.segments import Segment
from ufor.synth import SynthInstrumentScore

from enge import _native, filters, noise, synth

SOURCES: list[str | dict[str, object]] = [
    "white",
    "pink",
    "brown",
    "blue",
    "violet",
    "binary",
    "gaussian",
    {"kind": "colored", "slope_db_per_octave": -2.5},
    {"kind": "colored", "slope_db_per_octave": 4.5},
    {"kind": "dust", "density_hz": 600},
    {"kind": "velvet", "density_hz": 3000},
    {"kind": "stepped", "rate_hz": 1000},
    {"kind": "interpolated", "rate_hz": 1000},
    {"kind": "lfsr", "bits": 7},
    {"kind": "lfsr", "bits": 15},
    {"kind": "lfsr", "bits": 23},
    {"kind": "crackle", "chaos": 1.95},
    {"kind": "band_limited", "low_hz": 400, "high_hz": 3000},
    {"kind": "pitched", "frequency_hz": 200},
]


def score() -> SynthInstrumentScore:
    return SynthInstrumentScore.model_validate_json(
        (Path(__file__).parents[1] / "conformance/noise-instrument.json").read_text()
    )


def trigger(frame: int = 0, name: str = "note") -> Trigger:
    return Trigger(tick=frame, ordinal=0, part="main", trigger_id=name, key=60)


def change(frame: int, value: float) -> ControlChange:
    return ControlChange(
        tick=frame,
        ordinal=1,
        control="color",
        value=value,
        scope="trigger",
        part="main",
        trigger_id="note",
    )


def scalar_noise(key: int, start: int, count: int) -> np.ndarray:
    result = []
    mask = 2**64 - 1
    for i in range(start, start + count):
        word = (key + (i + 1) * 0x9E3779B97F4A7C15) & mask
        word = ((word ^ (word >> 30)) * 0xBF58476D1CE4E5B9) & mask
        word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & mask
        word ^= word >> 31
        result.append(2 * ((word >> 11) / 2**53) - 1)
    return np.array(result)[:, None]


def definition() -> noise.PreparedVoice:
    return noise.PreparedVoice(
        sample_rate=48000,
        envelope=envelfo.Envelope(
            segments=[Segment(duration=0, to=1)],
            release=[Segment(duration="1/10 s", to=0)],
        ),
        routes=[[1, 0.5]],
    )


def test_noise_raw_matches_oracle_and_statistics(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    renderer = noise.VoiceRenderer.start(definition(), 0, backend)
    actual = renderer.render(48000, np.ones(48000))
    expected = scalar_noise(0, 0, 48000) * [[1, 0.5]]
    check_audio(tmp_path / "noise-white.wav", actual, expected)
    np.testing.assert_array_equal(actual, expected)
    assert -1 <= actual[:, 0].min() < actual[:, 0].max() < 1
    # Fixed seed, 48k samples: generous statistical bounds, independent of parity.
    assert abs(actual[:, 0].mean()) < 0.015
    assert abs(actual[:, 0].var() - 1 / 3) < 0.015
    for lag in (1, 7, 31):
        assert abs(np.corrcoef(actual[:-lag, 0], actual[lag:, 0])[0, 1]) < 0.025
    assert renderer.frame_count == 48000


def test_noise_portable_vectors_and_exhaustion() -> None:
    from enge import _native

    vectors = json.loads(
        (Path(__file__).parents[1] / "conformance/noise-v1.json").read_text()
    )
    for v in vectors["samples"]:
        expected = 2 * ((v["word"] >> 11) / 2**53) - 1
        assert expected == v["sample"]
        assert noise.noise_samples(v["key"], v["index"], 1)[0, 0] == expected
        audio, _, _ = _native.render_noise(
            v["key"],
            v["index"],
            48000,
            np.ones(1),
            np.array([[0, 1, 1, 0, 0, 1, 0, 0]], dtype=float),
            np.ones(1),
            ([], np.zeros((0, 0, 2)), np.zeros((1, 0, 2))),
        )
        assert audio[0, 0] == expected
    assert noise.noise_samples(0, 2**64, 0).shape == (0, 1)
    with pytest.raises(synth.EngineError, match="exhausted"):
        noise.noise_samples(0, 2**64, 1)


@pytest.mark.parametrize("block", [64, 128, 256, 997, 1024])
def test_noise_partitions_and_json_restore(
    tmp_path: Path, backend: Literal["numpy", "native"], block: int
) -> None:
    document = score()
    events = [
        trigger(),
        change(1201, 1),
        change(1300, 0.2),
        trigger(1703, "second"),
        Release(tick=3503, ordinal=0, part="main", trigger_id="note"),
    ]
    actions = synth_trace.prepare(document.body, events, seed=19).actions
    prepared = noise.prepare(document)
    active_end = 9000
    second_voice = next(
        a
        for a in actions
        if isinstance(a, synth_trace.VoiceStart) and a.trigger_id == "second"
    )
    stop = VoiceRetirement(
        tick=active_end,
        ordinal=0,
        voice_id=second_voice.voice_id,
        cause="transport_stop",
        action="stop",
    )
    whole = noise.OfflineNoise(prepared, backend)
    expected = np.empty((48000, 2))
    expected[:active_end] = whole.advance(actions, 0, active_end)
    baseline = whole.snapshot()
    expected[active_end:] = whole.advance([stop], active_end, 48000)
    partitioned = noise.OfflineNoise(prepared, backend)
    actual = np.empty_like(expected)
    for start in range(0, active_end, block):
        end = min(active_end, start + block)
        actual[start:end] = partitioned.advance(
            [a for a in actions if start <= a.tick < end], start, end
        )
        if any(start < boundary <= end for boundary in (2003, 4503)):
            snapshot = noise.NoiseSnapshot.model_validate_json(
                partitioned.snapshot().model_dump_json()
            )
            partitioned = noise.OfflineNoise(prepared, backend)
            partitioned.restore(snapshot)
    assert partitioned.snapshot() == baseline
    actual[active_end:] = partitioned.advance([stop], active_end, 48000)
    check_audio(tmp_path / "noise-partitions.wav", actual, expected)
    assert partitioned.snapshot() == whole.snapshot()


@pytest.mark.parametrize("order", ["before_amplitude", "after_amplitude"])
def test_noise_dynamic_filter_and_minimum_hold_match_oracle(
    tmp_path: Path, backend: Literal["numpy", "native"], order: str
) -> None:
    prepared = definition().model_copy(
        update={
            "minimum_hold_seconds": 0.5,
            "filter_order": FilterOrder(order),
            "filters": [
                ResonantFilter(name="tone", response="lowpass", cutoff_hz=1200, q=0.7)
            ],
        }
    )
    renderer = noise.VoiceRenderer.start(prepared, 42, backend)
    assert renderer.release()
    assert not renderer.release()
    assert renderer.release_frame == 24000
    count = 28800
    values = np.empty((count, 1, 2))
    values[:, 0, 0] = np.linspace(1200, 8000, count)
    values[:, 0, 1] = np.linspace(0.7, 2, count)
    gains = np.ones(count)
    gains[:1000] = 0
    actual = renderer.render(48000, gains, values)
    expected = np.zeros_like(actual)
    audio = scalar_noise(42, 0, count)
    envelope = np.minimum(1, 1 - (np.arange(count) - 24000) / 4800)
    if order == "after_amplitude":
        audio *= (envelope * gains)[:, None]
    filtered = matrix_filter(prepared.filters, audio, values)
    if order == "before_amplitude":
        filtered *= (envelope * gains)[:, None]
    expected[:count] = filtered * [[1, 0.5]]
    check_audio(tmp_path / "noise-filter-release.wav", actual, expected)
    assert renderer.complete
    assert renderer.frame_count == count
    np.testing.assert_array_equal(renderer.render(0, np.empty(0)), np.empty((0, 2)))
    assert renderer.frame_count == count


@pytest.mark.parametrize("order", ["before_amplitude", "after_amplitude"])
@pytest.mark.parametrize("color", SOURCES)
def test_noise_backends_match_across_blocks_and_restore(
    tmp_path: Path,
    order: str,
    color: str | dict[str, object],
) -> None:
    name = color if isinstance(color, str) else color["kind"]
    raw = score().model_dump()
    voice = raw["body"]["voices"][0]
    voice["noise"] = color
    voice["processing"]["filter_order"] = order
    voice["minimum_hold_seconds"] = "9001/96000"
    voice["envelope"]["segments"][0]["duration"] = "1/800 s"
    voice["envelope"]["release"][0]["duration"] = "1/80 s"
    voice["bindings"][0]["smoothing"] = "1/160"
    document = SynthInstrumentScore.model_validate(raw)
    events = [
        trigger(),
        change(1501, 1),
        trigger(2127, "second"),
        Release(tick=4377, ordinal=0, part="main", trigger_id="note"),
        trigger(5501, "third"),
    ]
    actions = synth_trace.prepare(document.body, events, seed=19).actions
    cursor, reuse_split, active_end = 3001, 5200, 6500
    sustained_voices = [
        a.voice_id
        for a in actions
        if isinstance(a, synth_trace.VoiceStart) and a.trigger_id in ("second", "third")
    ]
    actions.extend(
        VoiceRetirement(
            tick=active_end,
            ordinal=i,
            voice_id=voice_id,
            action="stop",
            cause="transport_stop",
        )
        for i, voice_id in enumerate(sustained_voices)
    )
    prepared = noise.prepare(document)
    expected = noise.OfflineNoise(prepared, "numpy").advance(actions, 0, 48000)
    for backend in ("numpy", "native"):
        offline = noise.OfflineNoise(prepared, backend)
        head = offline.advance([a for a in actions if a.tick < cursor], 0, cursor)
        saved = noise.NoiseSnapshot.model_validate_json(
            offline.snapshot().model_dump_json()
        )
        offline = noise.OfflineNoise(prepared, backend)
        offline.restore(saved)
        tail = offline.advance([a for a in actions if a.tick >= cursor], cursor, 48000)
        check_audio(
            tmp_path / f"offline-{name}-{backend}.wav",
            np.concatenate([head, tail]),
            expected,
        )
    engine = noise.PersistentNoise(prepared, voices=2)
    chunks = []
    boundaries = [0, 997, 1502, 2128, cursor, 4378, reuse_split, active_end, 48000]
    for start, end in pairwise(boundaries):
        chunks.append(
            engine.advance([a for a in actions if start <= a.tick < end], start, end)
        )
        if end == cursor:
            snapshot = engine.snapshot()
    actual = np.concatenate(chunks)
    restored = noise.PersistentNoise(prepared, voices=2)
    restored.restore(snapshot)
    replay = np.concatenate(
        [
            restored.advance([a for a in actions if start <= a.tick < end], start, end)
            for start, end in pairwise([cursor, reuse_split, 48000])
        ]
    )

    check_audio(tmp_path / f"persistent-{name}.wav", actual, expected)
    np.testing.assert_allclose(replay, actual[cursor:], atol=0)


@pytest.mark.parametrize("source", SOURCES[3:])
def test_noise_source_characteristics(
    tmp_path: Path, source: str | dict[str, object]
) -> None:
    prepared = noise.PreparedVoice.model_validate(
        definition().model_dump() | {"noise": source}
    )
    expected = noise.VoiceRenderer.start(prepared, 42).render(48000, np.ones(48000))
    actual = noise.VoiceRenderer.start(prepared, 42, "native").render(
        48000, np.ones(48000)
    )
    check_audio(tmp_path / "source.wav", actual, expected)
    x = actual[:, 0]
    assert np.std(x) > 1e-4
    kind = source if isinstance(source, str) else source["kind"]
    if kind in ("blue", "violet", "colored", "band_limited"):
        power = abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        if kind == "band_limited":
            assert power[700:1500].mean() > 1000 * max(
                power[20:100].mean(), power[10000:].mean()
            )
            return
        slope = (
            {"blue": 3, "violet": 6}[source]
            if isinstance(source, str)
            else source["slope_db_per_octave"]
        )
        levels = [
            10 * np.log10(power[i : 2 * i].mean())
            for i in (125, 250, 500, 1000, 2000, 4000)
        ]
        assert np.polyfit(np.arange(6), levels, 1)[0] == pytest.approx(slope, abs=0.6)
    elif kind == "binary":
        assert set(x) == {-1, 1}
    elif kind == "gaussian":
        assert x.std() == pytest.approx(0.25, abs=0.005)
        assert np.mean((x / x.std()) ** 4) == pytest.approx(3, abs=0.1)
    elif kind == "dust":
        assert 510 < np.count_nonzero(x) < 690
    elif kind == "velvet":
        assert np.all(np.sum(abs(x.reshape(-1, 16)), axis=1) == 1)
    elif kind == "stepped":
        assert np.count_nonzero(np.diff(x)) == 999
    elif kind == "interpolated":
        assert np.max(abs(np.diff(x.reshape(-1, 48), n=2, axis=1))) < 1e-14
    elif kind == "lfsr":
        assert isinstance(source, dict) and isinstance(source["bits"], int)
        period = 2 ** source["bits"] - 1
        assert set(x) == {-1, 1}
        if period < len(x):
            np.testing.assert_array_equal(x[period:], x[:-period])
    elif kind == "pitched":
        np.testing.assert_array_equal(x[240:], x[:-240])
    elif kind == "crackle":
        assert np.isfinite(x).all() and abs(x.mean()) < 0.001


@pytest.mark.parametrize(
    ("kind", "field", "base", "amount"),
    [
        ("colored", "slope_db_per_octave", -3, 6),
        ("stepped", "rate_hz", 500, 1000),
        ("interpolated", "rate_hz", 500, 1000),
        ("dust", "density_hz", 300, 3000),
        ("pitched", "frequency_hz", 200, 300),
    ],
)
def test_noise_control_changes_source_during_note(
    tmp_path: Path, kind: str, field: str, base: float, amount: float
) -> None:
    raw = score().model_dump()
    voice = raw["body"]["voices"][0]
    voice["noise"] = {"kind": kind, field: base}
    voice["processing"] = {}
    voice["envelope"] = definition().envelope.model_dump()
    voice["bindings"][0]["smoothing"] = 0
    target = {"name": "noise", "parameter": field}
    unit = "db" if kind == "colored" else "hz"
    voice["modulation"]["parameters"][0].update(
        target=target, unit=unit, minimum=base, default=base, maximum=base + amount
    )
    route = voice["modulation"]["routes"][0]
    route.update(target=target, unit=unit)
    route["points"][1]["amount"] = amount
    document = SynthInstrumentScore.model_validate(raw)
    actions = synth_trace.prepare(
        document.body, [trigger(), change(16000, 1)], seed=22
    ).actions
    start = next(a for a in actions if isinstance(a, synth_trace.VoiceStart))
    assert start.noise_key is not None
    prepared = noise.prepare(_native.PreparedSynthScore(document.model_dump_json()))
    source = noise.PreparedVoice.model_validate(
        definition().model_dump() | {"noise": voice["noise"]}
    )
    renderer = noise.VoiceRenderer.start(source, start.noise_key)
    expected = renderer.render(
        48000,
        np.ones(48000),
        source_values=np.where(
            np.arange(48000) < 16000, float(base), float(base + amount)
        ),
    )
    for engine in (
        noise.OfflineNoise(prepared),
        noise.OfflineNoise(prepared, "native"),
        noise.PersistentNoise(prepared),
    ):
        head = engine.advance([a for a in actions if a.tick < 20000], 0, 20000)
        saved = engine.snapshot()
        tail = engine.advance([], 20000, 48000)
        engine.restore(saved)
        np.testing.assert_array_equal(engine.advance([], 20000, 48000), tail)
        check_audio(
            tmp_path / f"control-{kind}.wav", np.concatenate([head, tail]), expected
        )


@pytest.mark.parametrize(
    "source",
    [
        {"kind": "band_limited", "low_hz": 100, "high_hz": 24000},
        {"kind": "stepped", "rate_hz": 48001},
        {"kind": "dust", "density_hz": 48001},
        {"kind": "pitched", "frequency_hz": 24001},
    ],
)
def test_noise_rejects_sources_outside_the_sample_rate(
    source: dict[str, object],
) -> None:
    raw = score().model_dump()
    raw["body"]["voices"][0]["noise"] = source
    with pytest.raises(ValueError, match="Nyquist|sample rate|period"):
        noise.prepare(SynthInstrumentScore.model_validate(raw))


def test_noise_rejects_incomplete_filter_history() -> None:
    prepared = noise.PreparedVoice.model_validate(
        definition().model_dump()
        | {"noise": {"kind": "colored", "slope_db_per_octave": 1}}
    )
    state = noise.VoiceRenderer.start(prepared, 42).model_dump()
    state["source_state"].pop()
    with pytest.raises(ValueError, match="source state"):
        noise.VoiceRenderer.model_validate(state)


def test_white_noise_reads_snapshots_without_brown_state() -> None:
    old = noise.VoiceRenderer.start(definition(), 0).model_dump(
        exclude={"brown_previous", "source_state"}
    )
    assert noise.VoiceRenderer.model_validate(old).brown_previous is None


def test_brown_noise_rejects_snapshots_without_accumulator() -> None:
    prepared = definition().model_copy(update={"noise": "brown"})
    renderer = noise.VoiceRenderer.start(prepared, 0)
    state = renderer.model_dump(exclude={"brown_previous"}) | {"frame_count": 1}
    with pytest.raises(ValueError, match="requires a previous sample"):
        noise.VoiceRenderer.model_validate(state)


@pytest.mark.parametrize("playback", ["once", "loop", "ping_pong"])
def test_persistent_noise_applies_envelope_playback(
    tmp_path: Path, playback: str
) -> None:
    raw = score().model_dump()
    voice = raw["body"]["voices"][0]
    voice["envelfos"] = {
        "envelfo": {
            "kind": "envelope",
            "playback": playback,
            "initial": 0,
            "segments": [{"duration": "1/4 s", "to": 1}],
            "release": [{"duration": "1/4 s", "to": 0}],
        }
    }
    voice["bindings"] = [{"name": "envelfo", "kind": "envelfo", "reference": "envelfo"}]
    voice["modulation"] = {
        "sources": [{"name": "envelfo", "scope": "voice", "minimum": 0, "maximum": 1}],
        "parameters": [
            {
                "target": {"name": "processing", "parameter": "amplitude"},
                "unit": "ratio",
                "scope": "voice",
                "minimum": 0,
                "maximum": 1,
                "default": 1,
            }
        ],
        "routes": [
            {
                "name": "envelfo",
                "source": "envelfo",
                "target": {"name": "processing", "parameter": "amplitude"},
                "operation": "multiply",
                "unit": "ratio",
                "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 1}],
            }
        ],
    }
    document = SynthInstrumentScore.model_validate(raw)
    actions = synth_trace.prepare(
        document.body,
        [trigger(), Release(tick=36000, ordinal=0, part="main", trigger_id="note")],
        seed=0,
    ).actions
    prepared = noise.prepare(document)
    expected = noise.OfflineNoise(prepared, "numpy").advance(actions, 0, 48000)
    persistent = noise.PersistentNoise(prepared, voices=4)
    actual = np.empty_like(expected)
    for start in range(0, 48000, 997):
        end = min(48000, start + 997)
        actual[start:end] = persistent.advance(
            [action for action in actions if start <= action.tick < end], start, end
        )
        if end == 24925:
            snapshot = persistent.snapshot()
    restored = noise.PersistentNoise(prepared, voices=4)
    restored.restore(snapshot)
    replay = restored.advance(
        [action for action in actions if 24925 <= action.tick < 48000], 24925, 48000
    )

    check_audio(
        tmp_path / f"persistent-noise-envelope-{playback}.wav", actual, expected
    )
    np.testing.assert_allclose(replay, actual[24925:], atol=0)


def test_noise_streams_ignore_pitch_and_other_renderers(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    document = score()
    events = [trigger(), trigger(0, "second").model_copy(update={"ordinal": 1})]
    actions = synth_trace.prepare(document.body, events, seed=0).actions
    pitched = synth_trace.prepare(
        document.body, [e.model_copy(update={"pitch_hz": 123}) for e in events], seed=0
    ).actions
    engine = noise.OfflineNoise(noise.prepare(document), backend)
    other = noise.OfflineNoise(noise.prepare(document), backend)
    actual = engine.advance(actions, 0, 48000)
    expected = other.advance(pitched, 0, 48000)
    check_audio(tmp_path / "noise-pitch.wav", actual, expected)
    keys = [v.renderer.stream_key for v in engine.snapshot().voices]
    assert keys[0] != keys[1]


def test_noise_demo_and_backend_parity(
    tmp_path: Path, pytestconfig: pytest.Config, backend: Literal["numpy", "native"]
) -> None:
    document = score()
    events = [
        trigger(),
        change(12000, 1),
        change(13200, 0.3),
        Release(tick=36000, ordinal=0, part="main", trigger_id="note"),
        trigger(48000, "wind"),
    ]
    actions = synth_trace.prepare(document.body, events, seed=5).actions
    actions.append(
        VoiceRetirement(
            tick=90000,
            ordinal=0,
            voice_id="voice-1",
            cause="transport_stop",
            action="stop",
        )
    )
    engine = noise.OfflineNoise(noise.prepare(document), backend)
    actual = engine.advance(actions, 0, 96000)
    expected = noise.OfflineNoise(noise.prepare(document)).advance(actions, 0, 96000)
    check_audio(tmp_path / "noise-demo.wav", actual, expected)
    assert engine.snapshot().voices == []
    publish_flac(
        tmp_path / "noise-demo-actual.wav",
        pytestconfig.cache.mkdir("audio") / f"noise-demo-{backend}.flac",
    )


@pytest.mark.parametrize("color", ["white", "pink", "brown"])
def test_native_noise_has_no_python_dsp_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, color: str
) -> None:
    prepared = definition().model_copy(update={"noise": color})
    expected = noise.VoiceRenderer.start(prepared, 7).render(48000, np.ones(48000))

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Native noise called Python DSP")

    monkeypatch.setattr(noise, "noise_samples", forbidden)
    monkeypatch.setattr(noise, "sample", forbidden)
    monkeypatch.setattr(synth.VoiceEnvelopeRenderer, "amplitude_samples", forbidden)
    monkeypatch.setattr(synth, "route_samples", forbidden)
    monkeypatch.setattr(filters, "filter_samples", forbidden)
    actual = noise.VoiceRenderer.start(prepared, 7, "native").render(
        48000, np.ones(48000)
    )
    check_audio(tmp_path / "noise-native.wav", actual, expected)


def test_noise_snapshot_rejects_incompatible_state() -> None:
    prepared = noise.prepare(score())
    reference = noise.OfflineNoise(prepared)
    native = noise.OfflineNoise(prepared, "native")
    with pytest.raises(synth.EngineError, match="backend"):
        native.restore(reference.snapshot())
    with pytest.raises(synth.EngineError, match="prepared"):
        reference.restore(
            reference.snapshot().model_copy(
                update={
                    "definition": prepared.model_copy(update={"sample_rate": 44100})
                }
            )
        )
    with pytest.raises(synth.EngineError, match="Unknown noise backend"):
        noise.OfflineNoise(prepared, "invalid")  # type: ignore[arg-type]


def test_noise_muting_and_interleaving_preserve_stream(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    renderer = noise.VoiceRenderer.start(definition(), 19, backend)
    unrelated = noise.VoiceRenderer.start(definition(), 23, backend)
    actual = np.empty((48000, 2))
    actual[:12000] = renderer.render(12000, np.zeros(12000))
    unrelated.render(48000, np.ones(48000))
    actual[12000:] = renderer.render(36000, np.ones(36000))
    expected = scalar_noise(19, 0, 48000) * [[1, 0.5]]
    expected[:12000] = 0
    check_audio(tmp_path / "noise-muted.wav", actual, expected)
    assert renderer.frame_count == 48000


@pytest.mark.parametrize("color", [False, True])
def test_noise_lfo_modulates_amplitude_or_color(
    tmp_path: Path, backend: Literal["numpy", "native"], color: bool
) -> None:
    raw = score().model_dump()
    voice = raw["body"]["voices"][0]
    voice["processing"] = {"volume_db": -12}
    voice["envelope"] = {
        "segments": [{"duration": 0, "to": 1}],
        "release": [{"duration": 0, "to": 0}],
    }
    voice["envelfos"] = {"pulse": {"kind": "lfo", "shape": "sine", "rate": 2}}
    if color:
        voice["noise"] = {"kind": "colored", "slope_db_per_octave": 0}
    target = (
        {"name": "noise", "parameter": "slope_db_per_octave"}
        if color
        else {"name": "processing", "parameter": "amplitude"}
    )
    unit = "db" if color else "ratio"
    base, depth = (0, 6) if color else (1, 1)
    voice["modulation"] = {
        "sources": [{"name": "pulse", "scope": "voice", "minimum": -1, "maximum": 1}],
        "parameters": [
            {
                "target": target,
                "unit": unit,
                "scope": "voice",
                "minimum": base - depth,
                "maximum": base + depth,
                "default": base,
            }
        ],
        "routes": [
            {
                "name": "pulse",
                "source": "pulse",
                "target": target,
                "unit": unit,
                "operation": "add",
                "points": [
                    {"input": -1, "amount": -depth},
                    {"input": 1, "amount": depth},
                ],
            }
        ],
    }
    voice["bindings"] = [{"name": "pulse", "kind": "envelfo", "reference": "pulse"}]
    document = SynthInstrumentScore.model_validate(raw)
    actions = synth_trace.prepare(document.body, [trigger()], seed=1).actions
    start = next(a for a in actions if isinstance(a, synth_trace.VoiceStart))
    assert start.noise_key is not None
    actual = noise.OfflineNoise(noise.prepare(document), backend).advance(
        actions, 0, 48000
    )
    signal = base + depth * np.sin(2 * np.pi * 2 * np.arange(48000) / 48000)
    if color:
        prepared = noise.PreparedVoice.model_validate(
            definition().model_dump() | {"noise": voice["noise"]}
        )
        expected = noise.VoiceRenderer.start(prepared, start.noise_key).render(
            48000, np.full(48000, 10 ** (-12 / 20)), source_values=signal
        )
        if backend == "native":
            live = noise.PersistentNoise(noise.prepare(document)).advance(
                actions, 0, 48000
            )
            check_audio(tmp_path / "live-color-lfo.wav", live, expected)
    else:
        gain = signal * 10 ** (-12 / 20)
        expected = scalar_noise(start.noise_key, 0, 48000) * gain[:, None] * [[1, 0.5]]
    check_audio(tmp_path / "noise-lfo.wav", actual, expected)


def test_noise_counter_survives_json_and_rejects_overflow(
    backend: Literal["numpy", "native"],
) -> None:
    renderer = noise.VoiceRenderer.start(definition(), 2**64 - 1, backend)
    renderer.frame_count = 2**64
    restored = noise.VoiceRenderer.model_validate_json(renderer.model_dump_json())
    assert restored == renderer
    assert restored.render(0, np.empty(0)).shape == (0, 2)
    with pytest.raises(synth.EngineError, match="exhausted"):
        restored.render(1, np.ones(1))
    assert restored == renderer


def test_native_noise_owns_strided_buffers(tmp_path: Path) -> None:
    from enge import _native

    gains = np.ones(96000)[::2]
    routes = np.array([1, 0, 0.5, 0])[::2]
    spans = np.array([[0, 48000, 1, 0, 0, 1, 0, 0]], dtype=float)
    memory = np.zeros((1, 1, 2))
    values = np.tile([[[1200, 0.7]]], (96000, 1, 1))[::2]
    originals = [a.copy() for a in (gains, routes, spans, memory, values)]
    audio, state, _ = _native.render_noise(
        13, 0, 48000, gains, spans, routes, ([0], memory, values)
    )
    expected = matrix_filter(
        [ResonantFilter(name="tone", response="lowpass", cutoff_hz=1200, q=0.7)],
        scalar_noise(13, 0, 48000),
        values,
    ) * [[1, 0.5]]
    check_audio(tmp_path / "noise-owned.wav", audio, expected)
    for original, current in zip(
        originals, (gains, routes, spans, memory, values), strict=True
    ):
        np.testing.assert_array_equal(original, current)
        assert not np.shares_memory(audio, current)
        assert not np.shares_memory(state, current)


@pytest.mark.parametrize("case", ["rate", "gain", "routes", "counter", "filter_shape"])
def test_native_noise_rejects_invalid_buffers(case: str) -> None:
    from enge import _native

    with pytest.raises(ValueError):
        _native.render_noise(
            0,
            2**64 if case == "counter" else 0,
            0 if case == "rate" else 48000,
            np.array([np.nan if case == "gain" else 1.0]),
            np.array([[0, 1, 1, 0, 0, 1, 0, 0]], dtype=float),
            np.empty(0) if case == "routes" else np.ones(1),
            (
                [],
                np.zeros((0, 0, 2)),
                np.zeros((2 if case == "filter_shape" else 1, 0, 2)),
            ),
        )
