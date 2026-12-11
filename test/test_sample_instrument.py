from fractions import Fraction
from itertools import pairwise
from math import cos, pi, sin
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_dynamic_synth import change, dynamic_score, onset
from test_synth import check_audio, score
from ufor import synth_trace
from ufor.control import TempoMap, TempoPoint
from ufor.envelfo import Envelope
from ufor.events import ControlChange, PerformanceEvent, Release, Trigger
from ufor.instrument_trace import (
    RetirementCause,
    TraceAction,
    TriggerRelease,
    VoiceRetirement,
)
from ufor.noise import white_sample
from ufor.samples import instrument, trace
from ufor.samples.enums import LoopMode
from ufor.samples.playback import Loop, Playback, Slice
from ufor.samples.processing import (
    BiquadCoefficients,
    FilterOrder,
    FilterResponse,
    ResonantFilter,
)
from ufor.samples.source import SineSource
from ufor.segments import Segment
from ufor.synth import SynthInstrument

from enge import live, sample_instrument, sampler, synth
from enge.synth import EngineError


def test_native_sampler_grid_matches_prepared_and_raw_paths() -> None:
    rate = 48000
    raw = sample_score(frames=rate).model_dump(mode="json")
    raw["body"]["slots"][0]["onset_grid"] = {"period_beats": "1/4"}
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(document, {"asset": np.zeros((rate, 2))})
    tempo_map = TempoMap(points=[TempoPoint(at_seconds=0, beat=0, bpm=120)])
    events: list[PerformanceEvent] = [
        onset(300, "grid", pitch=440).model_copy(update={"controls": {}})
    ]
    expected = trace.prepare(
        document.body, events, seed=0, tempo_map=tempo_map, sample_rate=rate
    )
    assert [a.tick for a in expected.actions] == [300, 6000]
    assert (
        sample_instrument.prepare_trace(
            document.body, events, seed=0, tempo_map=tempo_map, sample_rate=rate
        )
        == expected
    )
    assert (
        sample_instrument.prepare_trace(prepared, events, seed=0, tempo_map=tempo_map)
        == expected
    )
    with pytest.raises(ValueError, match="require a host tempo map"):
        sample_instrument.prepare_trace(prepared, events, seed=0)
    with pytest.raises(EngineError, match="match the prepared output rate"):
        sample_instrument.prepare_trace(
            prepared, events, seed=0, tempo_map=tempo_map, sample_rate=44100
        )


def test_native_trace_releases_latest_trigger_after_accumulating_history() -> None:
    events: list[PerformanceEvent] = []
    for i in range(2_048):
        identity = f"note-{i}"
        events.extend(
            [
                Trigger(
                    tick=2 * i, ordinal=0, part="main", trigger_id=identity, key=60
                ),
                Release(tick=2 * i + 1, ordinal=0, part="main", trigger_id=identity),
            ]
        )
    prepared = sample_instrument.prepare_trace(
        sample_score(frames=32).body, events, 0, max_records=64
    )
    releases = [a for a in prepared.actions if isinstance(a, TriggerRelease)]
    assert len(releases) == 2_048
    assert releases[-1].trigger_id == "note-2047"
    assert prepared.snapshots[-1].triggers[-1].logical_released


def test_sampler_trace_and_renderer_resume_at_the_same_frame(tmp_path: Path) -> None:
    rate = 48000
    split = 9000
    raw = sample_score(frames=rate).model_dump(mode="json")
    raw["body"]["slots"][0]["onset_grid"] = {"period_beats": "1/4"}
    document = instrument.SampleInstrumentScore.model_validate(raw)
    audio = np.column_stack(
        [np.sin(2 * pi * 220 * np.arange(rate) / rate), np.zeros(rate)]
    )
    prepared = sample_instrument.prepare(document, {"asset": audio})
    fresh = sample_instrument.prepare(document, {"asset": audio})
    tempo = TempoMap(points=[TempoPoint(at_seconds=0, beat=0, bpm=120)])
    prefix: list[PerformanceEvent] = [
        onset(300, "playing", pitch=440).model_copy(update={"controls": {}}),
        onset(6500, "queued", pitch=440).model_copy(update={"controls": {}}),
    ]
    suffix: list[PerformanceEvent] = [
        Release(tick=17000, ordinal=0, part="main", trigger_id="playing")
    ]
    expected_actions = sample_instrument.prepare_trace(
        prepared, prefix + suffix, 9, tempo_map=tempo
    ).actions
    first, checkpoint = sample_instrument.prepare_trace_window(
        prepared, prefix, 9, 0, split, tempo_map=tempo
    )
    pending, next_checkpoint = sample_instrument.prepare_trace_window(
        fresh, [], 9, split, 13000, tempo_map=tempo, checkpoint=checkpoint
    )
    last, _ = sample_instrument.prepare_trace_window(
        fresh, suffix, 9, 13000, rate, tempo_map=tempo, checkpoint=next_checkpoint
    )
    assert first + pending + last == expected_actions
    assert [a.tick for a in pending] == [12000]
    with pytest.raises(ValueError, match="checkpoint frame"):
        sample_instrument.prepare_trace_window(
            fresh, [], 9, split + 1, 13000, tempo_map=tempo, checkpoint=checkpoint
        )

    for backend in ("numpy", "native"):
        expected = sample_instrument.OfflineSampler(
            prepared, backend=backend, tempo_map=tempo
        ).advance([*expected_actions], 0, rate)
        renderer = sample_instrument.OfflineSampler(
            prepared, backend=backend, tempo_map=tempo
        )
        before = renderer.advance([*first], 0, split)
        saved = sample_instrument.SamplerSnapshot.model_validate_json(
            renderer.snapshot().model_dump_json()
        )
        resumed = sample_instrument.OfflineSampler(
            fresh, backend=backend, tempo_map=tempo
        )
        resumed.restore(saved)
        middle = resumed.advance([*pending], split, 13000)
        after = resumed.advance([*last], 13000, rate)
        check_audio(
            tmp_path / f"resumed-trace-{backend}.wav",
            np.concatenate([before, middle, after]),
            expected,
        )

    live_input = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared, voices=4)},
        997,
    )
    actual = np.empty((rate, 2))
    for start in range(0, split, 997):
        end = min(start + 997, split)
        live_input.advance_into(
            {"sample": [a for a in first if start <= a.tick < end]},
            [],
            start,
            end,
            actual[start:end],
        )
    resumed_live = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(fresh, voices=4)},
        521,
    )
    resumed_live.restore(live_input.snapshot())
    for start in range(split, rate, 521):
        end = min(start + 521, rate)
        resumed_live.advance_into(
            {"sample": [a for a in pending + last if start <= a.tick < end]},
            [],
            start,
            end,
            actual[start:end],
        )
    check_audio(tmp_path / "resumed-trace-live.wav", actual, expected)


def sample_score(
    frames: int = 96000, native_rate: int = 48000
) -> instrument.SampleInstrumentScore:
    raw = score().model_dump(mode="json")
    raw["kind"] = "instrument"
    raw["timebases"].append(
        {"name": "native", "kind": "physical", "rate": {"numerator": native_rate}}
    )
    raw["assets"] = [
        {
            "name": "asset",
            "location": {"kind": "relative_file", "path": "sample.wav"},
            "encoding": "WAV/PCM_16",
            "content": {"byte_length": 0, "sha256": "0" * 64},
            "audio": {"timebase": "native", "channels": ["a", "b"], "frames": frames},
        }
    ]
    raw["body"] = {
        "slices": [{"name": "slice", "asset": "asset", "end_frame": frames}],
        "settings": {},
        "slots": [
            {
                "name": "sample",
                "slice": "slice",
                "mapping": {
                    "lowest_key": 0,
                    "highest_key": 127,
                    "reference_pitch_hz": 440,
                },
                "channels": [
                    {"input": "a", "output": "left", "gain": 1},
                    {"input": "a", "output": "right", "gain": 0.25},
                    {"input": "b", "output": "right", "gain": 1},
                ],
            }
        ],
    }
    return instrument.SampleInstrumentScore.model_validate(raw)


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("backend", ["numpy", "native", "live"])
def test_source_windows_capture_before_delay_and_bound_fractional_reads(
    direction: str, backend: Literal["numpy", "native", "live"], tmp_path: Path
) -> None:
    rate = 48000
    raw = sample_score(frames=rate, native_rate=rate // 2).model_dump(mode="json")
    raw["body"]["slices"][0].update(start_frame=64, end_frame=192)
    raw["body"]["settings"]["controls"] = {"window": {}}
    slot = raw["body"]["slots"][0]
    slot["mapping"]["pitch_tracking"] = False
    slot["playback"] = {
        "mode": "one_shot",
        "direction": direction,
        "start_delay_seconds": "1/9600 s",
    }
    slot["source_window"] = {
        "offset_frames": 4,
        "offset_depths": {"window": 5},
        "end_depths": {"window": -9},
    }
    document = instrument.SampleInstrumentScore.model_validate(raw)
    audio = np.zeros((rate, 2))
    audio[:, 0] = (np.arange(rate) % 257) / 512
    prepared = sample_instrument.prepare(document, {"asset": audio})
    events: list[PerformanceEvent] = [
        ControlChange(
            tick=0, ordinal=0, scope="part", part="main", control="window", value=0.5
        ),
        Trigger(tick=64, ordinal=0, part="main", trigger_id="first", key=60),
        ControlChange(
            tick=66, ordinal=0, scope="part", part="main", control="window", value=1
        ),
        Trigger(tick=512, ordinal=0, part="main", trigger_id="second", key=60),
    ]
    actions = sample_instrument.prepare_trace(prepared, events, seed=0).actions
    output = np.empty((rate, 2))
    live_state = None
    offline_state = None
    # Restore once while delayed, then again with the narrowed cursor in flight.
    for start, end in pairwise((0, 67, 101, rate)):
        selected = [a for a in actions if start <= a.tick < end]
        if backend == "live":
            engine = live.NativeLiveEngine(
                {"sample": sample_instrument.PersistentSampler(prepared, voices=2)},
                rate,
            )
            if live_state is not None:
                engine.restore(live_state)
            engine.advance_into({"sample": selected}, [], start, end, output[start:end])
            live_state = engine.snapshot()
        else:
            sampler = sample_instrument.OfflineSampler(prepared, backend)
            if offline_state is not None:
                sampler.restore(
                    sample_instrument.SamplerSnapshot.model_validate_json(offline_state)
                )
            output[start:end] = sampler.advance(selected, start, end)
            offline_state = sampler.snapshot().model_dump_json()

    expected = np.zeros((rate, 2))
    for at, offset, trim in [(69, 6, 4), (517, 9, 9)]:
        source = (
            audio[64 + trim : 192 - offset, 0][::-1]
            if direction == "backward"
            else audio[64 + offset : 192 - trim, 0]
        )
        levels = np.interp(
            np.arange(2 * len(source)) / 2, np.arange(len(source)), source
        )
        expected[at : at + len(levels), 0] = levels
        expected[at : at + len(levels), 1] = 0.25 * levels
    check_audio(tmp_path / f"source-window-{direction}-{backend}.wav", output, expected)


def test_continuous_source_window_keeps_the_authored_loop(tmp_path: Path) -> None:
    rate = 48000
    raw = sample_score(frames=512).model_dump(mode="json")
    raw["body"]["slices"][0]["loop"] = {
        "start_frame": 128,
        "end_frame": 256,
        "mode": "through_release",
    }
    raw["body"]["settings"]["controls"] = {"end": {}}
    raw["body"]["settings"]["envelope"] = {
        "segments": [{"duration": "0 s", "to": 1}],
        "release": [{"duration": "1/4 s", "to": 0}],
    }
    audio = np.column_stack((np.arange(512) / 512, np.zeros(512)))
    events: list[PerformanceEvent] = [
        onset(pitch=440).model_copy(update={"controls": {}}),
        ControlChange(
            tick=96, ordinal=0, scope="part", part="main", control="end", value=1
        ),
        Release(tick=36000, ordinal=0, part="main", trigger_id="note"),
    ]
    baseline = sample_instrument.prepare(
        instrument.SampleInstrumentScore.model_validate(raw), {"asset": audio}
    )
    expected = sample_instrument.OfflineSampler(baseline, "numpy").advance(
        sample_instrument.prepare_trace(baseline, events, seed=0).actions, 0, rate
    )
    raw["body"]["slots"][0]["source_window"] = {
        "loop_policy": "preserve_continuous",
        "end_depths": {"end": -64},
    }
    prepared = sample_instrument.prepare(
        instrument.SampleInstrumentScore.model_validate(raw), {"asset": audio}
    )
    actions = sample_instrument.prepare_trace(prepared, events, seed=0).actions
    starts = [a for a in actions if isinstance(a, trace.VoiceStart)]
    assert len(starts) == 1 and starts[0].window is None
    for backend in ("numpy", "native"):
        renderer = sample_instrument.OfflineSampler(prepared, backend)
        first = renderer.advance([a for a in actions if a.tick < 24000], 0, 24000)
        resumed = sample_instrument.OfflineSampler(prepared, backend)
        resumed.restore(renderer.snapshot())
        second = resumed.advance([a for a in actions if a.tick >= 24000], 24000, rate)
        check_audio(
            tmp_path / f"continuous-window-{backend}.wav",
            np.vstack((first, second)),
            expected,
        )
    active = sample_instrument.PersistentSampler(prepared)
    check_audio(
        tmp_path / "continuous-window-live.wav",
        active.advance(actions, 0, rate),
        expected,
    )


@pytest.mark.parametrize("terminal", [31, 191], ids=["before-onset", "inside-loop"])
def test_live_loop_exit_holds_the_terminal_sample_at_the_release_tick(
    tmp_path: Path,
    terminal: int,
) -> None:
    rate = 48000
    raw = sample_score(frames=512).model_dump(mode="json")
    raw["body"]["slices"][0]["loop"] = {
        "start_frame": 128,
        "end_frame": 256,
        "mode": "until_release",
    }
    raw["body"]["settings"]["controls"] = {"end": {}}
    raw["body"]["settings"]["envelope"] = {
        "segments": [{"duration": "0 s", "to": 1}],
        "release": [
            {
                "kind": "exponential_approach",
                "asymptote": 0,
                "time_constant": "1/20 s",
                "threshold": 0.001,
                "transition_to": 0,
                "transition_seconds": "0 s",
            }
        ],
    }
    raw["body"]["slots"][0]["source_window"] = {
        "loop_policy": "capture_containing_loop",
        "offset_frames": 64,
        "end_depths": {"end": terminal + 1 - 512},
        "loop_exit_release_time_constant_seconds": "1/1000 s",
    }
    audio = np.zeros((512, 2))
    audio[128:256, 1] = 0.125
    audio[terminal] = (0.25, 0)
    events: list[PerformanceEvent] = [
        onset(pitch=440).model_copy(update={"controls": {"end": 1}}),
        Release(tick=192, ordinal=0, part="main", trigger_id="note"),
    ]
    prepared = sample_instrument.prepare(
        instrument.SampleInstrumentScore.model_validate(raw), {"asset": audio}
    )
    actions = sample_instrument.prepare_trace(prepared, events, seed=0).actions
    active = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared)}, rate
    )
    output = np.empty((rate, 2))
    active.advance_into({"sample": actions}, [], 0, rate, output)
    expected = sample_instrument.OfflineSampler(prepared, "numpy").advance(
        actions, 0, rate
    )
    check_audio(tmp_path / "loop-exit-terminal.wav", output, expected)
    np.testing.assert_array_equal(output[64:120], np.tile([0, 0.125], (56, 1)))
    np.testing.assert_array_equal(output[192], [0.25, 0.0625])
    assert 0 < output[193, 0] < output[192, 0]
    raw["body"]["settings"]["envelope"]["release"] = [{"duration": "1/4 s", "to": 0}]
    with pytest.raises(
        EngineError, match="requires a fixed captured exponential release"
    ):
        sample_instrument.prepare(
            instrument.SampleInstrumentScore.model_validate(raw), {"asset": audio}
        )


@pytest.mark.parametrize(
    ("shape", "fallback"),
    [("triangle", 30), ("parabolic", 30), ("square", 0), ("square", (1 << 63) - 1)],
)
def test_beat_lfo_tracks_host_and_retains_each_stopped_phase_on_restore(
    backend: Literal["numpy", "native"], tmp_path: Path, shape: str, fallback: int
) -> None:
    rate = 48000
    active_end = 4800
    onsets = [(0, "first"), (300, "second"), (800, "playing")]
    delay = 60
    raw = sample_score(frames=rate).model_dump(mode="json")
    raw["body"]["slots"][0]["playback"]["start_delay_seconds"] = delay / rate
    raw["body"]["slots"][0].update(
        envelfos={
            "tremolo": {
                "kind": "lfo",
                "shape": shape,
                "clock": "beats",
                "position_driver": "transport",
                "reset": "transport",
                "rate": "1/2",
                "phase": "1/8",
                "stopped_rate_hz": fallback,
            }
        },
        bindings=[{"kind": "envelfo", "name": "tremolo", "reference": "tremolo"}],
        modulation={
            "sources": [
                {"name": "tremolo", "scope": "voice", "minimum": -1, "maximum": 1}
            ],
            "parameters": [
                {
                    "target": {"name": "processing", "parameter": "amplitude"},
                    "scope": "voice",
                    "unit": "ratio",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 1,
                }
            ],
            "routes": [
                {
                    "name": "tremolo",
                    "source": "tremolo",
                    "target": {"name": "processing", "parameter": "amplitude"},
                    "unit": "ratio",
                    "operation": "multiply",
                    "points": [{"input": -1, "amount": 0}, {"input": 1, "amount": 1}],
                }
            ],
        },
    )
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(
        document, {"asset": np.tile([0.125, 0.0625], (rate, 1))}
    )
    actions = trace.prepare(
        document.body,
        [
            onset(frame, name, pitch=440).model_copy(update={"controls": {}})
            for frame, name in onsets
        ],
        seed=0,
    ).actions
    stop = [
        VoiceRetirement(
            tick=active_end,
            ordinal=i,
            voice_id=v.voice_id,
            cause=RetirementCause.transport_stop,
            action="stop",
        )
        for i, v in enumerate(a for a in actions if isinstance(a, trace.VoiceStart))
    ]
    tempo = TempoMap(
        points=[
            TempoPoint(at_seconds=0, beat=Fraction(5, 4), bpm=1200, running=False),
            TempoPoint(at_seconds=Fraction(1, 80), beat=Fraction(5, 4), bpm=1200),
            TempoPoint(
                at_seconds=Fraction(1, 40), beat=Fraction(3, 2), bpm=1200, running=False
            ),
            TempoPoint(at_seconds=Fraction(3, 80), beat=8, bpm=1200, running=False),
            TempoPoint(at_seconds=Fraction(1, 20), beat=8, bpm=1200),
            TempoPoint(at_seconds=Fraction(1, 16), beat=Fraction(1, 4), bpm=900),
            TempoPoint(at_seconds=Fraction(3, 40), beat=Fraction(7, 16), bpm=1500),
        ]
    )
    with pytest.raises(EngineError, match="require a host tempo map"):
        sample_instrument.OfflineSampler(prepared, backend)
    with pytest.raises(EngineError, match="require a host tempo map"):
        sample_instrument.PersistentSampler(prepared)

    split = 2100
    renderer = sample_instrument.OfflineSampler(prepared, backend, tempo_map=tempo)
    first = renderer.advance(actions, 0, split)
    snapshot = sample_instrument.SamplerSnapshot.model_validate_json(
        renderer.snapshot().model_dump_json()
    )
    second = renderer.advance(stop, split, rate)
    restored = sample_instrument.OfflineSampler(prepared, backend, tempo_map=tempo)
    restored.restore(snapshot)
    np.testing.assert_array_equal(restored.advance(stop, split, rate), second)
    different = tempo.model_copy(update={"points": tempo.points[:1]})
    wrong_host = sample_instrument.OfflineSampler(
        prepared, backend, tempo_map=different
    )
    with pytest.raises(EngineError, match="Sampler snapshot tempo map does not match"):
        wrong_host.restore(snapshot)
    assert wrong_host.frame == 0

    frames = np.arange(active_end)
    # Integer phase numerators keep square transitions exact at the duty boundary.
    phase_scale = 4 * rate
    song_phase = np.select(
        [
            frames < active_end // 4,
            frames < 5 * active_end // 8,
            frames < 3 * active_end // 4,
        ],
        [
            5 * rate // 2 + 40 * (frames - active_end // 8),
            16 * rate + 40 * (frames - active_end // 2),
            rate // 2 + 30 * (frames - 5 * active_end // 8),
        ],
        7 * rate // 8 + 50 * (frames - 3 * active_end // 4),
    )
    playing = ((frames >= active_end // 8) & (frames < active_end // 4)) | (
        frames >= active_end // 2
    )
    stopped = np.minimum(frames, active_end // 8) + np.clip(
        frames - active_end // 4, 0, active_end // 4
    )
    gain = np.zeros(active_end)
    stopped_increment = 4 * (fallback % rate)
    for onset_frame, _ in onsets:
        frame = onset_frame + delay
        phase = (
            rate // 2
            + np.where(
                playing, song_phase, stopped_increment * (stopped - stopped[frame])
            )
        ) % phase_scale
        wave = (
            phase < phase_scale // 2
            if shape == "square"
            else 1 - 2 * abs(phase / phase_scale - 0.5)
        )
        if shape == "parabolic":
            centered = 2 * phase / phase_scale - 1
            wave = 0.5 - 2 * centered * (1 - abs(centered))
        gain += np.where(frames >= frame, wave, 0)
    expected = np.zeros((rate, 2))
    expected[:active_end] = gain[:, None] * np.array([0.125, 0.09375])
    check_audio(
        tmp_path / "stopped-rate-transport.wav",
        np.concatenate([first, second]),
        expected,
    )

    if backend == "native":
        engine = live.NativeLiveEngine(
            {"sample": sample_instrument.PersistentSampler(prepared, tempo_map=tempo)},
            rate,
        )
        audio = np.empty_like(expected)
        engine.advance_into({"sample": actions}, [], 0, split, audio[:split])
        live_snapshot = engine.snapshot()
        engine.advance_into({"sample": stop}, [], split, rate, audio[split:])
        check_audio(tmp_path / "live-stopped-rate-transport.wav", audio, expected)
        wrong_live_host = live.NativeLiveEngine(
            {
                "sample": sample_instrument.PersistentSampler(
                    prepared, tempo_map=different
                )
            },
            rate,
        )
        with pytest.raises(ValueError, match="different live sample source"):
            wrong_live_host.restore(live_snapshot)
        assert wrong_live_host.frame == 0
        engine.restore(live_snapshot)
        replay = np.empty_like(audio[split:])
        engine.advance_into({"sample": []}, [], split, split + 773, replay[:773])
        engine.advance_into({"sample": stop}, [], split + 773, rate, replay[773:])
        np.testing.assert_array_equal(replay, audio[split:])


@pytest.mark.parametrize("backend", ["numpy", "native"])
@pytest.mark.parametrize("has_file", [False, True])
def test_sampler_renders_delayed_sine_and_silent_choke(
    backend: Literal["numpy", "native"], has_file: bool, tmp_path: Path
) -> None:
    rate = 48000
    raw = sample_score(frames=rate, native_rate=rate // 2).model_dump(mode="json")
    file_slot = raw["body"]["slots"][0]
    file_slot.update(
        mapping={"lowest_key": 60, "highest_key": 60, "pitch_tracking": False},
        channels=[{"input": "a", "output": "left", "gain": 1}],
    )
    if not has_file:
        raw["assets"] = []
        raw["body"]["slices"] = []
        raw["body"]["slots"] = []
    raw["body"]["settings"]["playback"] = {"direction": "backward", "mode": "one_shot"}
    raw["body"]["slots"].extend(
        [
            {
                "name": "sine",
                "source": {"kind": "sine", "phase_cycles": 0.25},
                "mapping": {
                    "lowest_key": 69,
                    "highest_key": 69,
                    "reference_pitch_hz": 440,
                },
                "channels": [{"input": "mono", "output": "right", "gain": 0.25}],
                "choke_group": "tone",
                "playback": {"start_delay_seconds": "1/12000 s"},
                "processing": {"tuning_cents": 1200},
                "envelope": {
                    "initial": 1.0,
                    "segments": [{"duration": 0, "to": 1.0}],
                    "release": [{"duration": "1/4800 s", "to": 0.0}],
                },
            },
            {
                "name": "mute",
                "source": {"kind": "silence"},
                "mapping": {
                    "lowest_key": 62,
                    "highest_key": 62,
                    "pitch_tracking": False,
                },
                "channels": [{"input": "mono", "output": "right", "gain": 1}],
                "chokes": [{"group": "tone", "mode": "release"}],
            },
        ]
    )
    document = instrument.SampleInstrumentScore.model_validate(raw)
    decoded = np.tile([0.125, 0.0], (rate, 1))
    definition = sample_instrument.prepare(
        document, {"asset": decoded} if has_file else {}
    )
    events: list[PerformanceEvent] = [
        Trigger(tick=0, ordinal=0, part="main", trigger_id="file", key=60),
        Trigger(
            tick=100, ordinal=0, part="main", trigger_id="first", key=69, pitch_hz=550
        ),
        Trigger(tick=512, ordinal=0, part="main", trigger_id="mute", key=62),
        Release(tick=600, ordinal=0, part="main", trigger_id="mute"),
        Trigger(
            tick=700, ordinal=0, part="main", trigger_id="second", key=69, pitch_hz=330
        ),
        Release(tick=900, ordinal=0, part="main", trigger_id="second"),
    ]
    actions: list[TraceAction] = list(
        sample_instrument.prepare_trace(definition, events, seed=0).actions
    )
    split = 400
    later = [a for a in actions if a.tick >= split]
    renderer = sample_instrument.OfflineSampler(definition, backend)
    first = renderer.advance([a for a in actions if a.tick < split], 0, split)
    saved = sample_instrument.SamplerSnapshot.model_validate_json(
        renderer.snapshot().model_dump_json()
    )
    tail = renderer.advance(later, split, rate)
    restored = sample_instrument.OfflineSampler(definition, backend)
    restored.restore(saved)
    boundary = 801
    replay = np.concatenate(
        [
            restored.advance([a for a in later if a.tick < boundary], split, boundary),
            restored.advance([a for a in later if a.tick >= boundary], boundary, rate),
        ]
    )
    np.testing.assert_allclose(tail, replay, rtol=0, atol=2e-12)

    expected = np.zeros((rate, 2))
    if has_file:
        expected[:, 0] = 0.125
    for onset_frame, release_frame, pitch in [(104, 512, 1100), (704, 900, 660)]:
        frames = np.arange(onset_frame, release_frame + 10)
        level = np.minimum(1, (release_frame + 10 - frames) / 10)
        expected[frames, 1] = (
            0.25 * level * np.cos(2 * pi * (frames - onset_frame) * pitch / rate)
        )
    check_audio(
        tmp_path / "generated-and-file.wav", np.concatenate([first, replay]), expected
    )
    if backend == "native":
        persistent = sample_instrument.PersistentSampler(definition, voices=2)
        np.testing.assert_array_equal(
            persistent.advance([a for a in actions if a.tick < split], 0, split), first
        )
        output = np.empty_like(expected)
        # Restore once during the onset delay and again mid-oscillation.
        state = None
        for start, end in pairwise((0, 102, split, 801, rate)):
            engine = live.NativeLiveEngine(
                {"sample": sample_instrument.PersistentSampler(definition, voices=2)},
                rate,
            )
            if state is not None:
                engine.restore(state)
            engine.advance_into(
                {"sample": [a for a in actions if start <= a.tick < end]},
                [],
                start,
                end,
                output[start:end],
            )
            state = engine.snapshot()
            if end == split and has_file:
                changed = document.model_dump(mode="json")
                changed["body"]["slots"][1]["source"]["phase_cycles"] = 0.125
                other = live.NativeLiveEngine(
                    {
                        "sample": sample_instrument.PersistentSampler(
                            sample_instrument.prepare(
                                instrument.SampleInstrumentScore.model_validate(
                                    changed
                                ),
                                {"asset": decoded},
                            ),
                            voices=2,
                        ),
                    },
                    rate,
                )
                with pytest.raises(ValueError, match="different live sample source"):
                    other.restore(state)
                assert other.frame == 0
        np.testing.assert_allclose(
            output, np.concatenate([first, tail]), rtol=0, atol=2e-12
        )
        check_audio(tmp_path / "live-generated-and-file.wav", output, expected)


def test_generated_sine_shares_sample_voice_processing_with_file(
    backend: Literal["numpy", "native"], tmp_path: Path
) -> None:
    rate = 48000
    frequency = 375
    phase = 0.25
    envelope = Envelope.model_validate(
        {
            "segments": [{"duration": "1/128 s", "to": 1.0}],
            "release": [{"duration": "1/128 s", "to": 0.0}],
        }
    )
    resonant = ResonantFilter(
        name="low", response=FilterResponse.lowpass, cutoff_hz=1000, q=0.75
    )
    source = np.sin(2 * pi * (phase + np.arange(rate) * frequency / rate))[:, None]
    span = Slice(name="tone", asset="tone", end_frame=rate)
    prepared = sampler.PreparedSample(
        samples=source, native_rate=rate, sample_rate=rate, slice=span
    )
    settings = {
        "sample_rate": rate,
        "envelope": envelope,
        "gain": 0.5,
        "filter_order": FilterOrder.after_amplitude,
        "filters": [resonant],
        "equalizer": [BiquadCoefficients(b0=0.7, b1=0.2, b2=0.1, a1=-0.1, a2=0.025)],
        "routes": [[1.0, -0.5]],
    }
    file = sampler.SampleVoiceRenderer.start(
        sampler.PreparedSampleVoice.model_validate(settings | {"slice": span}),
        prepared,
        backend,
    )
    generated = sampler.GeneratedVoiceRenderer.start(
        sampler.PreparedGeneratedVoice.model_validate(
            settings
            | {
                "generator": SineSource(phase_cycles=phase),
                "reference_pitch_hz": frequency,
            }
        ),
        backend,
    )
    split = 4000
    gains = np.full(rate, 0.75)
    ratios = np.ones(rate)
    cutoff = np.column_stack([np.linspace(1000, 1800, rate), np.full(rate, 0.75)])[
        :, None, :
    ]
    head = generated.render(split, ratios[:split], gains[:split], cutoff[:split], None)
    expected_head = file.render(
        prepared, split, gains=gains[:split], filter_parameters=cutoff[:split]
    )
    generated = sampler.GeneratedVoiceRenderer.model_validate_json(
        generated.model_dump_json()
    )
    assert generated.release() and file.release()
    tail = generated.render(
        rate - split, ratios[split:], gains[split:], cutoff[split:], None
    )
    expected_tail = file.render(
        prepared, rate - split, gains=gains[split:], filter_parameters=cutoff[split:]
    )
    check_audio(
        tmp_path / "generated-filter.wav",
        np.concatenate([head, tail]),
        np.concatenate([expected_head, expected_tail]),
    )


@pytest.mark.parametrize("waveform", ["triangle", "square", "saw"])
@pytest.mark.parametrize("backend", ["numpy", "native", "live"])
@pytest.mark.parametrize("random_phase", [False, True], ids=["fixed", "seeded"])
def test_band_limited_sampler_follows_dynamic_pitch_and_restores_phase(
    backend: Literal["numpy", "native", "live"],
    waveform: str,
    random_phase: bool,
    tmp_path: Path,
) -> None:
    rate = 48000
    phase = 0.1875
    base = 4000
    tones = [75, 110, 1420, 3300, 13000, 20200, 28000, 6800]
    duration = 480
    release = len(tones) * duration
    tail = 64
    raw = sample_score().model_dump(mode="json")
    raw["assets"] = []
    raw["body"]["slices"] = []
    dynamic = dynamic_score().body
    voice = dynamic.voices[0]
    raw["body"]["settings"]["controls"] = {
        n: c.model_dump() for n, c in dynamic.controls.items()
    }
    modulation = voice.modulation.model_dump(mode="json")
    modulation["parameters"][0]["minimum"] = -1
    modulation["parameters"][1].update(minimum=-7500, maximum=4000)
    modulation["routes"][0]["points"][0]["amount"] = -1
    modulation["routes"][1]["points"] = [
        {"input": i / (len(tones) - 1), "amount": 1200 * np.log2(f / base)}
        for i, f in enumerate(tones)
    ]
    bindings = [b.model_dump(mode="json") for b in voice.bindings]
    bindings[0]["smoothing"] = "0"
    raw["body"]["slots"] = [
        {
            "name": "wave",
            "random_phase": random_phase,
            "source": {
                "kind": "band_limited",
                "waveform": waveform,
                "phase_cycles": 0 if random_phase else phase,
            },
            "mapping": {
                "lowest_key": 69,
                "highest_key": 69,
                "reference_pitch_hz": base,
            },
            "channels": [
                {"input": "mono", "output": "left", "gain": 0.25},
                {"input": "mono", "output": "right", "gain": -0.125},
            ],
            "bindings": bindings,
            "modulation": modulation,
            "envelope": {
                "initial": 1.0,
                "segments": [{"duration": 0, "to": 1.0}],
                "release": [{"duration": "1/750 s", "to": 0.0}],
            },
        }
    ]
    prepared = sample_instrument.prepare(
        instrument.SampleInstrumentScore.model_validate(raw), {}
    )
    events: list[PerformanceEvent] = [
        onset(pitch=base, gain=0),
        *[
            change(i * duration, i / (len(tones) - 1), control="bend")
            for i in range(1, len(tones))
        ],
        Release(tick=release, ordinal=0, part="main", trigger_id="note"),
    ]
    actions = sample_instrument.prepare_trace(prepared, events, seed=0).actions
    if random_phase:
        start = next(a for a in actions if isinstance(a, trace.VoiceStart))
        assert start.oscillator_phase_cycles is not None
        phase = start.oscillator_phase_cycles
        python = trace.prepare(prepared.document.body, events, seed=0)
        assert (
            phase
            == next(
                a for a in python.actions if isinstance(a, trace.VoiceStart)
            ).oscillator_phase_cycles
        )
    if backend == "live":
        engine = live.NativeLiveEngine(
            {"wave": sample_instrument.PersistentSampler(prepared, voices=1)}, rate
        )
        output = np.empty((rate, 2))
        engine.advance_into({"wave": actions}, [], 0, rate, output)
        replay = np.empty_like(output)
        state = None
        for start, end in pairwise((0, 3197, release + 17, rate)):
            engine = live.NativeLiveEngine(
                {"wave": sample_instrument.PersistentSampler(prepared, voices=1)}, rate
            )
            if state is not None:
                engine.restore(state)
            selected = [a for a in actions if start <= a.tick < end]
            engine.advance_into({"wave": selected}, [], start, end, replay[start:end])
            state = engine.snapshot()
    else:
        renderer = sample_instrument.OfflineSampler(prepared, backend)
        output = renderer.advance(actions, 0, rate)
        replay = np.empty_like(output)
        renderer = sample_instrument.OfflineSampler(prepared, backend)
        for start, end in pairwise((0, 3197, release + 17, rate)):
            selected = [a for a in actions if start <= a.tick < end]
            replay[start:end] = renderer.advance(selected, start, end)
            state_json = renderer.snapshot().model_dump_json()
            renderer = sample_instrument.OfflineSampler(prepared, backend)
            renderer.restore(
                sample_instrument.SamplerSnapshot.model_validate_json(state_json)
            )
    check_audio(tmp_path / f"band-limited-{waveform}-{backend}.wav", output, replay)

    frequencies = np.repeat(tones, [duration] * (len(tones) - 1) + [duration + tail])
    position = ((phase + np.r_[0, np.cumsum(frequencies[:-1])] / rate) % 1) * 2048
    before = np.floor(position)
    knots = (before[:, None] + np.arange(-1, 3)) % 2048
    t = position - before
    # Cardinal cubic weights applied to independently evaluated Fourier knots.
    cubic = np.column_stack(
        [
            -0.5 * t * (1 - t) ** 2,
            1 - 2.5 * t**2 + 1.5 * t**3,
            0.5 * t + 2 * t**2 - 1.5 * t**3,
            -0.5 * t**2 * (1 - t),
        ]
    )
    ideal = np.zeros(len(frequencies))
    for n in range(1, 257):
        if waveform == "triangle":
            coefficient = 0 if n % 2 == 0 else (-1) ** (n // 2) * 8 / (pi * n) ** 2
        elif waveform == "square":
            coefficient = 0 if n % 2 == 0 else 4 / (pi * n)
        else:
            coefficient = (-1) ** (n - 1) * 2 / (pi * n)
        entry = 1 << (n - 1).bit_length()
        weight = np.clip(4 * (rate / (2 * frequencies * entry) - 1), 0, 1)
        ideal += (
            coefficient
            * weight
            * np.sum(cubic * np.sin((2 * pi * n / 2048) * knots), axis=1)
        )
    ideal[release:] *= 1 - np.arange(tail) / tail
    expected = np.zeros_like(output)
    expected[: len(ideal)] = ideal[:, None] * [-0.25, 0.125]
    np.testing.assert_allclose(output, expected, rtol=0, atol=1e-9)
    # At high pitch, only the fundamental can remain. The next region is silent
    # above Nyquist. The ideal comparison also verifies phase on reentry.
    for span in (4, 5):
        high = output[span * duration : (span + 1) * duration, 0]
        bins = np.abs(np.fft.rfft(high)) / duration
        bins[tones[span] * duration // rate] = 0
        assert np.max(bins) < 1e-8
    assert not np.any(output[6 * duration : 7 * duration])


@pytest.mark.parametrize("distribution", ["uniform", "sum_of_four_uniforms"])
@pytest.mark.parametrize("stereo", [False, True], ids=["mono", "stereo"])
def test_generated_noise_replays_seeded_overlapping_voices(
    distribution: str, stereo: bool, tmp_path: Path
) -> None:
    rate = 48000
    raw = sample_score().model_dump(mode="json")
    raw["assets"] = []
    raw["body"]["slices"] = []
    channels = (
        [
            {"input": "left", "output": "left", "gain": 1},
            {"input": "right", "output": "right", "gain": 0.5},
        ]
        if stereo
        else [{"input": "mono", "output": "left", "gain": 1}]
    )
    raw["body"]["slots"] = [
        {
            "name": "wind",
            "source": {
                "kind": "noise",
                "distribution": distribution,
                "peak": 0.5,
                "stereo": stereo,
            },
            "mapping": {"lowest_key": 0, "highest_key": 127, "pitch_tracking": False},
            "channels": channels,
            "envelope": {
                "initial": 1,
                "segments": [{"duration": 0, "to": 1}],
                "release": [{"duration": 0, "to": 0}],
            },
        }
    ]
    prepared = sample_instrument.prepare(
        instrument.SampleInstrumentScore.model_validate(raw), {}
    )
    notes = [(64, 5500, 60), (1300, 7500, 84)]
    actions = sample_instrument.prepare_trace(
        prepared,
        [
            Trigger(tick=64, ordinal=0, part="main", trigger_id="low", key=60),
            Trigger(tick=1300, ordinal=0, part="main", trigger_id="high", key=84),
            Release(tick=5500, ordinal=0, part="main", trigger_id="low"),
            Release(tick=7500, ordinal=0, part="main", trigger_id="high"),
        ],
        seed=527,
    ).actions
    starts = [a for a in actions if isinstance(a, trace.VoiceStart)]
    assert starts[0].noise_key != starts[1].noise_key
    expected = np.zeros((rate, 2))
    draws = 1 if distribution == "uniform" else 4
    for (first, last, key), start in zip(notes, starts, strict=True):
        assert start.noise_key is not None and start.key == key
        key = start.noise_key
        for channel, route in enumerate(channels):
            expected[first:last, channel] += np.array(
                [
                    sum(white_sample(key, i * draws + j) for j in range(draws)) / draws
                    for i in range(
                        channel, (last - first) * len(channels), len(channels)
                    )
                ]
            ) * (0.5 * route["gain"])

    bounds = (0, 127, 2700, 5617, rate)
    for backend in ("numpy", "native"):
        renderer = sample_instrument.OfflineSampler(prepared, backend)
        rendered = []
        for first, last in pairwise(bounds):
            batch = [a for a in actions if first <= a.tick < last]
            rendered.append(renderer.advance(batch, first, last))
            state = renderer.snapshot().model_dump_json()
            renderer = sample_instrument.OfflineSampler(prepared, backend)
            renderer.restore(
                sample_instrument.SamplerSnapshot.model_validate_json(state)
            )
        check_audio(
            tmp_path / f"noise-{backend}.wav", np.concatenate(rendered), expected
        )

    engine = live.NativeLiveEngine(
        {"wind": sample_instrument.PersistentSampler(prepared, voices=2)}, rate
    )
    output = np.empty_like(expected)
    for first, last in pairwise(bounds):
        batch = [a for a in actions if first <= a.tick < last]
        snapshot = engine.snapshot()
        engine.advance_into({"wind": batch}, [], first, last, output[first:last])
        engine.restore(snapshot)
        repeated = np.empty_like(output[first:last])
        engine.advance_into({"wind": batch}, [], first, last, repeated)
        np.testing.assert_array_equal(repeated, output[first:last])
    check_audio(tmp_path / "noise-live.wav", output, expected)


@pytest.mark.parametrize("waveform", ["sine", "triangle", "square", "saw"])
def test_stereo_unison_matches_independent_oscillators_through_restore(
    waveform: str, tmp_path: Path
) -> None:
    rate = 48000
    raw = sample_score().model_dump(mode="json")
    raw["assets"] = []
    raw["body"]["slices"] = []
    members = [(0, 0, 1), (-100, 0.5, 0.5), (100, 1, 0)]
    slot = {
        "name": "unison",
        "source": {
            "kind": "unison",
            "waveform": waveform,
            "phase_cycles": 0,
            "voices": [
                {"detune_cents": detune, "left_gain": left, "right_gain": right}
                for detune, left, right in members
            ],
        },
        "random_phase": True,
        "mapping": {
            "lowest_key": 69,
            "highest_key": 69,
            "reference_pitch_hz": 440,
            "pitch_tracking": False,
        },
        "channels": [
            {"input": "left", "output": "left", "gain": 1},
            {"input": "right", "output": "right", "gain": 1},
        ],
        "envelope": {
            "initial": 1,
            "segments": [{"duration": 0, "to": 1}],
            "release": [{"duration": 0, "to": 0}],
        },
    }
    raw["body"]["slots"] = [slot]
    prepared = sample_instrument.prepare(
        instrument.SampleInstrumentScore.model_validate(raw), {}
    )
    events: list[PerformanceEvent] = [
        Trigger(tick=64, ordinal=0, part="main", trigger_id="note", key=69),
        Release(tick=8000, ordinal=0, part="main", trigger_id="note"),
    ]
    actions = sample_instrument.prepare_trace(prepared, events, seed=527).actions
    phase = next(
        a for a in actions if isinstance(a, trace.VoiceStart)
    ).oscillator_phase_cycles
    assert phase is not None
    expected = np.zeros((rate, 2))
    for detune, left, right in members:
        source = {"kind": "sine", "phase_cycles": phase}
        if waveform != "sine":
            source.update(kind="band_limited", waveform=waveform)
        raw["body"]["slots"] = [
            {
                **slot,
                "source": source,
                "random_phase": False,
                "mapping": {
                    **slot["mapping"],
                    "reference_pitch_hz": 440 * 2 ** (detune / 1200),
                },
                "channels": [
                    {"input": "mono", "output": "left", "gain": left},
                    {"input": "mono", "output": "right", "gain": right},
                ],
            }
        ]
        single = sample_instrument.prepare(
            instrument.SampleInstrumentScore.model_validate(raw), {}
        )
        single_actions = sample_instrument.prepare_trace(
            single, events, seed=527
        ).actions
        expected += sample_instrument.OfflineSampler(single, "numpy").advance(
            single_actions, 0, rate
        )

    bounds = (0, 127, 2700, 8197, rate)
    for backend in ("numpy", "native"):
        renderer = sample_instrument.OfflineSampler(prepared, backend)
        output = np.empty_like(expected)
        for first, last in pairwise(bounds):
            batch = [a for a in actions if first <= a.tick < last]
            output[first:last] = renderer.advance(batch, first, last)
            state = renderer.snapshot().model_dump_json()
            renderer = sample_instrument.OfflineSampler(prepared, backend)
            renderer.restore(
                sample_instrument.SamplerSnapshot.model_validate_json(state)
            )
        check_audio(tmp_path / f"unison-{waveform}-{backend}.wav", output, expected)

    engine = live.NativeLiveEngine(
        {"unison": sample_instrument.PersistentSampler(prepared, voices=1)}, rate
    )
    output = np.empty_like(expected)
    for first, last in pairwise(bounds):
        batch = [a for a in actions if first <= a.tick < last]
        snapshot = engine.snapshot()
        engine.advance_into({"unison": batch}, [], first, last, output[first:last])
        engine.restore(snapshot)
        repeated = np.empty_like(output[first:last])
        engine.advance_into({"unison": batch}, [], first, last, repeated)
        np.testing.assert_array_equal(repeated, output[first:last])
    check_audio(tmp_path / f"unison-{waveform}-live.wav", output, expected)


@pytest.mark.parametrize(
    ("waveform", "mode", "stereo", "controlled"),
    [
        ("sine", "ring", False, False),
        ("sine", "frequency", True, False),
        ("triangle", "frequency", False, False),
        ("sine", "ring", False, True),
        ("sine", "frequency", True, True),
    ],
)
def test_oscillator_pair_preserves_phases_through_restore(
    waveform: str, mode: str, stereo: bool, controlled: bool, tmp_path: Path
) -> None:
    rate = 48000
    phase = 0.1875
    base = 440 if waveform == "sine" else 20
    first, last = 64, 8000
    raw = sample_score().model_dump(mode="json")
    raw["assets"] = []
    raw["body"]["slices"] = []
    raw["body"]["slots"] = [
        {
            "name": "pair",
            "source": {
                "kind": "oscillator_pair",
                "waveform": waveform,
                "phase_cycles": phase,
                "mode": mode,
                "modulator_detune_cents": 1200,
                "depth": 1.25,
                "stereo": stereo,
            },
            "mapping": {
                "lowest_key": 69,
                "highest_key": 69,
                "reference_pitch_hz": base,
                "pitch_tracking": False,
            },
            "channels": [
                {"input": "left" if stereo else "mono", "output": "left", "gain": 1},
                {
                    "input": "right" if stereo else "mono",
                    "output": "right",
                    "gain": 0.5,
                },
            ],
            "envelope": {
                "initial": 1,
                "segments": [{"duration": 0, "to": 1}],
                "release": [{"duration": 0, "to": 0}],
            },
        }
    ]
    events: list[PerformanceEvent] = [
        Trigger(tick=first, ordinal=0, part="main", trigger_id="note", key=69),
        Release(tick=last, ordinal=0, part="main", trigger_id="note"),
    ]
    if controlled:
        controls = [
            ("detune", "detune_cents", "cents", "add", 0.0, 1200.0),
            ("depth-a", "depth_scale", "ratio", "multiply", 1.0, 0.5),
            ("depth-b", "depth_scale", "ratio", "multiply", 1.0, -0.5),
        ]
        raw["body"]["settings"]["controls"] = {c[0]: {} for c in controls}
        slot = raw["body"]["slots"][0]
        slot["bindings"] = [
            {"kind": "control", "name": c[0], "control": c[0], "smoothing": "1/200"}
            for c in controls
        ]
        slot["modulation"] = {
            "sources": [
                {"name": c[0], "scope": "part", "minimum": 0, "maximum": 1}
                for c in controls
            ],
            "parameters": [
                {
                    "target": {"name": "oscillator-pair", "parameter": field},
                    "unit": unit,
                    "scope": "voice",
                    "minimum": low,
                    "maximum": high,
                    "default": default,
                }
                for field, unit, low, high, default in (
                    ("detune_cents", "cents", 0, 1200, 0),
                    ("depth_scale", "ratio", -0.5, 1, 1),
                )
            ],
            "routes": [
                {
                    "name": name,
                    "source": name,
                    "target": {"name": "oscillator-pair", "parameter": field},
                    "unit": unit,
                    "operation": operation,
                    "points": [{"input": 0, "amount": a}, {"input": 1, "amount": b}],
                }
                for name, field, unit, operation, a, b in controls
            ],
        }
        events[1:1] = [
            change(tick, 1, control=name, scope="part")
            for tick, (name, *_) in zip((1800, 3100, 4200), controls, strict=True)
        ]
    prepared = sample_instrument.prepare(
        instrument.SampleInstrumentScore.model_validate(raw), {}
    )
    actions = sample_instrument.prepare_trace(prepared, events, seed=527).actions
    bounds = (0, 127, 1901, 2700, 4207, 8197, rate)
    engine = live.NativeLiveEngine(
        {"pair": sample_instrument.PersistentSampler(prepared, voices=1)}, rate
    )
    output = np.empty((rate, 2))
    for start, end in pairwise(bounds):
        batch = [a for a in actions if start <= a.tick < end]
        snapshot = engine.snapshot()
        engine.advance_into({"pair": batch}, [], start, end, output[start:end])
        engine.restore(snapshot)
        replay = np.empty_like(output[start:end])
        engine.advance_into({"pair": batch}, [], start, end, replay)
        np.testing.assert_array_equal(replay, output[start:end])

    frames = np.arange(last - first)
    if waveform == "sine":
        frequency = np.full(frames.shape, 2 * base / rate)
        depth = np.full(frames.shape, 1.25)
        if controlled:
            detune, depth_a, depth_b = [
                np.clip((frames + first - tick) / 240, 0, 1)
                for tick in (1800, 3100, 4200)
            ]
            frequency *= np.exp2(detune)
            depth *= (1 - 0.5 * depth_a) * (1 - 1.5 * depth_b)
        modulator = depth * np.sin(
            2 * pi * (phase + np.r_[0, np.cumsum(frequency[:-1])])
        )
        if mode == "ring":
            samples = modulator * np.sin(2 * pi * (phase + frames * (base / rate)))
        else:
            increment = base / rate * (1 + modulator[:-1])
            assert np.min(increment) < 0
            samples = np.sin(2 * pi * (phase + np.r_[0, np.cumsum(increment)]))
        expected = np.zeros_like(output)
        expected[first:last] = samples[:, None] * [1, 0.5]
    else:
        # All instantaneous frequencies are low enough for the full table.
        # Reconstruct the triangle at the interpolation knots from its Fourier series.
        knots = np.arange(2048) / 2048
        harmonics = np.arange(1, 256, 2)
        coefficients = (-1.0) ** (harmonics // 2) * 8 / (pi * harmonics) ** 2
        table = np.sin(2 * pi * knots[:, None] * harmonics) @ coefficients
        modulator = 1.25 * np.interp(
            phase + frames * (2 * base / rate), knots, table, period=1
        )
        increment = base / rate * (1 + modulator[:-1])
        assert np.min(increment) < 0
        samples = np.interp(
            phase + np.r_[0, np.cumsum(increment)], knots, table, period=1
        )
        np.testing.assert_allclose(output[first:last, 0], samples, atol=0.002, rtol=0)
        np.testing.assert_array_equal(output[:first], 0)
        np.testing.assert_array_equal(output[last:], 0)
        expected = output
    check_audio(tmp_path / "pair-live.wav", output, expected)

    for backend in ("numpy", "native"):
        renderer = sample_instrument.OfflineSampler(prepared, backend)
        rendered = np.empty_like(output)
        for start, end in pairwise(bounds):
            batch = [a for a in actions if start <= a.tick < end]
            rendered[start:end] = renderer.advance(batch, start, end)
            state = renderer.snapshot().model_dump_json()
            renderer = sample_instrument.OfflineSampler(prepared, backend)
            renderer.restore(
                sample_instrument.SamplerSnapshot.model_validate_json(state)
            )
        check_audio(tmp_path / f"pair-{backend}.wav", rendered, expected)


def test_static_sample_eq_follows_filter_and_amplitude_and_survives_restore(
    tmp_path: Path,
) -> None:
    rate = 48000
    raw = sample_score(frames=rate).model_dump(mode="json")
    slot = raw["body"]["slots"][0]
    slot["envelope"] = {
        "initial": 0.0,
        "segments": [{"duration": "0.01 s", "to": 1.0}],
        "release": [{"duration": 0, "to": 0.0}],
    }
    slot["processing"] = {
        "filter_order": "after_amplitude",
        "filters": [{"name": "low", "response": "lowpass", "cutoff_hz": 4000, "q": 1}],
        "equalizer": [
            {"name": "peak", "frequency_hz": 2500, "gain_db": 6, "resonance": 2}
        ],
    }
    document = instrument.SampleInstrumentScore.model_validate(raw)
    samples = 0.2 * np.sin(np.arange(rate) * 2 * pi * 2500 / rate)
    definition = sample_instrument.prepare(
        document, {"asset": np.column_stack([samples, np.zeros(rate)])}
    )
    actions = trace.prepare(
        document.body, [onset(pitch=440).model_copy(update={"controls": {}})], seed=0
    ).actions

    def direct_form(source: np.ndarray, b: list[float], a: list[float]) -> np.ndarray:
        output = np.empty_like(source)
        previous_input = older_input = previous_output = older_output = 0.0
        for i, current in enumerate(source):
            output[i] = (
                b[0] * current
                + b[1] * previous_input
                + b[2] * older_input
                - a[1] * previous_output
                - a[2] * older_output
            ) / a[0]
            older_input, previous_input = previous_input, current
            older_output, previous_output = previous_output, output[i]
        return output

    low, peak = 2 * pi * 4000 / rate, 2 * pi * 2500 / rate
    alpha_low, alpha_peak = sin(low) / 2, sin(peak) / 4
    gain = 10 ** (6 / 40)
    expected = direct_form(
        samples * np.minimum(1, np.arange(rate) / 480),
        [(1 - cos(low)) / 2, 1 - cos(low), (1 - cos(low)) / 2],
        [1 + alpha_low, -2 * cos(low), 1 - alpha_low],
    )
    expected = direct_form(
        expected,
        [1 + alpha_peak * gain, -2 * cos(peak), 1 - alpha_peak * gain],
        [1 + alpha_peak / gain, -2 * cos(peak), 1 - alpha_peak / gain],
    )
    stereo = np.column_stack([expected, expected / 4])
    split = 12001
    for backend in ("numpy", "native"):
        renderer = sample_instrument.OfflineSampler(definition, backend)
        first = renderer.advance(actions, 0, split)
        saved = renderer.snapshot()
        tail = renderer.advance([], split, rate)
        check_audio(
            tmp_path / f"sample-eq-{backend}.wav", np.concatenate([first, tail]), stereo
        )
        renderer.restore(saved)
        np.testing.assert_array_equal(renderer.advance([], split, rate), tail)
    engine = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(definition)}, rate
    )
    actual = np.empty_like(stereo)
    engine.advance_into({"sample": actions}, [], 0, split, actual[:split])
    saved_live = engine.snapshot()
    engine.advance_into({"sample": []}, [], split, rate, actual[split:])
    check_audio(tmp_path / "sample-eq-live.wav", actual, stereo)
    engine.restore(saved_live)
    replay = np.empty_like(actual[split:])
    engine.advance_into({"sample": []}, [], split, rate, replay)
    np.testing.assert_array_equal(replay, actual[split:])


@pytest.mark.parametrize("kind", ["sample", "synth"])
def test_native_trace_checks_performance_control_domains(kind: str) -> None:
    declarations = {"expression": {}}
    bad_trigger = onset(0, "note").model_copy(update={"controls": {"expression": -0.5}})
    unknown_control = change(0, 0.5, "missing")
    if kind == "sample":
        raw = sample_score(frames=32).body.model_dump(mode="json")
        raw["settings"]["controls"] = declarations
        samples = instrument.SampleInstrument.model_validate(raw)
        with pytest.raises(ValueError, match="Control expression.*polarity domain"):
            sample_instrument.prepare_trace(samples, [bad_trigger], seed=0)
        with pytest.raises(ValueError, match="Unknown control: missing"):
            sample_instrument.prepare_trace(samples, [unknown_control], seed=0)
    else:
        raw = score().body.model_dump(mode="json")
        raw["controls"] = declarations
        definition = SynthInstrument.model_validate(raw)
        with pytest.raises(ValueError, match="Control expression.*polarity domain"):
            synth.prepare_trace(definition, [bad_trigger], seed=0)
        with pytest.raises(ValueError, match="Unknown control: missing"):
            synth.prepare_trace(definition, [unknown_control], seed=0)


def test_native_sample_trace_latches_and_clears_keyswitches_per_part() -> None:
    raw = sample_score(frames=32).body.model_dump(mode="json")
    raw["settings"]["articulations"] = {
        "ids": ["soft", "hard"],
        "default": "soft",
        "keys": [
            {"key": 24, "articulation": "hard"},
            {"key": 25, "consume": False},
        ],
    }
    slot = raw["slots"][0]
    raw["slots"] = [
        slot | {"name": "soft", "articulations": ["soft"]},
        slot | {"name": "hard", "articulations": ["hard"]},
        slot | {"name": "all"},
    ]
    definition = instrument.SampleInstrument.model_validate(raw)
    events: list[PerformanceEvent] = [
        onset(i, f"note-{i}", part=part).model_copy(update={"controls": {}, "key": key})
        for i, (part, key) in enumerate(
            [("left", 24), ("left", 69), ("right", 69), ("left", 25), ("left", 69)]
        )
    ]
    prepared = sample_instrument.prepare_trace(definition, events, seed=0)
    assert prepared == trace.prepare(definition, events, seed=0)
    starts = [a for a in prepared.actions if isinstance(a, trace.VoiceStart)]
    assert [(a.tick, a.template) for a in starts] == [
        (1, "hard"),
        (1, "all"),
        (2, "soft"),
        (2, "all"),
        (3, "all"),
        (4, "all"),
    ]
    assert prepared.snapshots[-1].selection.articulations == {"left": None}


def test_native_sample_trace_matches_conditional_voice_starts_and_state() -> None:
    raw = sample_score(frames=4).model_dump(mode="json")
    raw["body"]["settings"]["controls"] = {"gain": {"default": 0.5}}
    slot = raw["body"]["slots"][0]
    slot["control_conditions"] = [{"control": "gain", "minimum_value": 0.5}]
    slot["sequence"] = {"length": 2, "position": 2}
    definition = instrument.SampleInstrumentScore.model_validate(raw).body
    events: list[PerformanceEvent] = [
        onset(0, "odd", gain=0.75),
        onset(1, "quiet", gain=0.25),
        onset(2, "third").model_copy(update={"controls": {}}),
        onset(3, "eligible").model_copy(update={"controls": {}}),
        Release(tick=4, ordinal=0, part="main", trigger_id="eligible"),
    ]
    prepared = sample_instrument.prepare_trace(definition, events, seed=7)
    assert prepared == trace.prepare(definition, events, seed=7)
    assert [
        a.trigger_id for a in prepared.actions if isinstance(a, trace.VoiceStart)
    ] == ["eligible"]


@pytest.mark.parametrize("mode", ["cycle", "random", "shuffle"])
def test_native_sample_trace_matches_take_choices_and_snapshots(mode: str) -> None:
    raw = sample_score(frames=4).model_dump(mode="json")
    raw["body"]["settings"]["selections"] = [{"name": "takes", "mode": mode}]
    raw["body"]["groups"] = [{"name": "alternates", "selection": "takes"}]
    slot = raw["body"]["slots"][0]
    slot.pop("selection", None)
    slot["group"] = "alternates"
    raw["body"]["slots"] = [
        *(slot | {"name": name} for name in ("third", "first", "second")),
        slot | {"name": "overlay", "selection": False},
    ]
    definition = instrument.SampleInstrumentScore.model_validate(raw).body
    events: list[PerformanceEvent] = [
        onset(i, f"note-{i}", part="left" if i % 2 else "right").model_copy(
            update={"controls": {}}
        )
        for i in range(10)
    ]
    prepared = sample_instrument.prepare_trace(definition, events, seed=2**64 - 1)
    reference = trace.prepare(definition, events, seed=2**64 - 1)
    assert prepared == reference
    assert len(prepared.snapshots[-1].selection.sequences) == 2
    starts = [a for a in prepared.actions if isinstance(a, trace.VoiceStart)]
    assert len(starts) == 20
    assert [a.template for a in starts[::2]] == ["overlay"] * 10


def test_native_sample_trace_matches_random_range_boundary_and_voice_variation() -> (
    None
):
    raw = sample_score(frames=32).model_dump(mode="json")
    boundary = 0.5724765121713156
    slot = raw["body"]["slots"][0]
    slot["variation"] = {
        "delay_seconds": 0.5,
        "offset_frames": 9,
        "pitch_cents": 12,
        "gain_db": 3,
    }
    raw["body"]["slots"] = [
        slot | {"name": "lower", "random_range": {"maximum": boundary}},
        slot | {"name": "upper", "random_range": {"minimum": boundary}},
    ]
    definition = instrument.SampleInstrumentScore.model_validate(raw).body
    events: list[PerformanceEvent] = [
        onset(48000, "note-a", part="piano").model_copy(
            update={"ordinal": 7, "controls": {}}
        )
    ]
    prepared = sample_instrument.prepare_trace(definition, events, seed=42)
    assert prepared == trace.prepare(definition, events, seed=42)
    starts = [a for a in prepared.actions if isinstance(a, trace.VoiceStart)]
    assert [a.template for a in starts] == ["upper"]
    assert starts[0].variation.delay_seconds > 0


@pytest.mark.parametrize("kind", ["sample", "synth"])
def test_native_trace_retires_oldest_then_retires_repeated_key(kind: str) -> None:
    policy = {"maximum_voices": 1, "same_key": "replace"}
    events: list[PerformanceEvent] = [
        onset(i, f"note-{i}").model_copy(update={"controls": {}, "key": key})
        for i, key in enumerate([69, 70, 70])
    ]
    if kind == "sample":
        raw = sample_score(frames=32).body.model_dump(mode="json")
        raw["settings"]["voice_policy"] = policy
        samples = instrument.SampleInstrument.model_validate(raw)
        prepared = sample_instrument.prepare_trace(samples, events, seed=0)
        assert prepared == trace.prepare(samples, events, seed=0)
    else:
        raw = score().body.model_dump(mode="json")
        raw["voice_policy"] = policy
        definition = SynthInstrument.model_validate(raw)
        prepared = synth.prepare_trace(definition, events, seed=0)
        assert prepared == synth_trace.prepare(definition, events, seed=0)
    assert [
        (a.voice_id, a.cause, a.action)
        for a in prepared.actions
        if isinstance(a, VoiceRetirement)
    ] == [
        ("voice-0", RetirementCause.voice_limit, "release"),
        ("voice-1", RetirementCause.same_key, "stop"),
    ]


def test_native_sample_trace_preserves_authored_choke_fade() -> None:
    raw = sample_score(frames=32).body.model_dump(mode="json")
    raw["slots"][0].update(
        choke_group="hit",
        chokes=[{"group": "hit", "mode": "fade", "fade_seconds": "125 ms"}],
    )
    definition = instrument.SampleInstrument.model_validate(raw)
    events: list[PerformanceEvent] = [
        onset(i, f"note-{i}").model_copy(update={"controls": {}}) for i in range(2)
    ]
    prepared = sample_instrument.prepare_trace(definition, events, seed=0)
    assert prepared == trace.prepare(definition, events, seed=0)
    actions = [a for a in prepared.actions if isinstance(a, VoiceRetirement)]
    assert [(a.tick, a.cause, a.action, a.fade_seconds) for a in actions] == [
        (1, RetirementCause.choke, "fade", 0.125)
    ]


@pytest.mark.parametrize("kind", ["sample", "synth"])
def test_native_trace_defers_releases_by_part_and_preserves_onset_order(
    kind: str,
) -> None:
    settings = {
        "controls": {"pedal": {"default": 0.5}},
        "sustain": {"control": "pedal"},
    }
    events: list[PerformanceEvent] = [
        onset(0, "first", part="left").model_copy(update={"controls": {}}),
        onset(1, "first", part="right").model_copy(update={"controls": {}}),
        onset(2, "last", part="left").model_copy(update={"controls": {}}),
        Release(tick=3, ordinal=0, part="left", trigger_id="last"),
        Release(tick=4, ordinal=0, part="right", trigger_id="first"),
        Release(tick=5, ordinal=0, part="left", trigger_id="first"),
        Release(tick=6, ordinal=0, part="left", trigger_id="first"),
        change(7, 0.4, "pedal", scope="part", part="left"),
        change(8, 0.4, "pedal", scope="part", part="right"),
    ]
    if kind == "sample":
        raw = sample_score(frames=32).body.model_dump(mode="json")
        raw["settings"].update(settings)
        samples = instrument.SampleInstrument.model_validate(raw)
        prepared = sample_instrument.prepare_trace(samples, events, seed=0)
        assert prepared == trace.prepare(samples, events, seed=0)
    else:
        raw = score().body.model_dump(mode="json")
        raw.update(settings)
        definition = SynthInstrument.model_validate(raw)
        prepared = synth.prepare_trace(definition, events, seed=0)
        assert prepared == synth_trace.prepare(definition, events, seed=0)
    assert [
        (a.tick, a.voice_id, a.cause)
        for a in prepared.actions
        if isinstance(a, VoiceRetirement)
    ] == [
        (7, "voice-0", RetirementCause.logical_release),
        (7, "voice-2", RetirementCause.logical_release),
        (8, "voice-1", RetirementCause.logical_release),
    ]


@pytest.mark.parametrize("location", ["instrument", "slot"])
@pytest.mark.parametrize("delay", [0, 601])
def test_sample_patch_signal_survives_partitioned_snapshot_restore(
    backend: Literal["numpy", "native"], tmp_path: Path, location: str, delay: int
) -> None:
    raw = sample_score().model_dump(mode="json")
    raw["body"]["slots"][0]["playback"]["start_delay_seconds"] = (
        f"{2 * delay - 1}/96000 s" if delay else 0
    )
    settings = (
        raw["body"]["settings"] if location == "instrument" else raw["body"]["slots"][0]
    )
    settings.update(
        envelfos={
            "fade": {
                "kind": "patch",
                "envelfos": {
                    "lfo": {
                        "kind": "lfo",
                        "shape": "triangle",
                        "rate": 20,
                        "phase": "1/4",
                        "center": 0.5,
                        "depth": 0.5,
                    },
                    "gate": {
                        "kind": "envelope",
                        "initial": 0,
                        "segments": [{"duration": "1/20 s", "to": 1}],
                    },
                    "product": {"kind": "product", "inputs": ["lfo", "gate"]},
                },
                "outputs": {"signal": "product"},
            }
        },
        bindings=[
            {"kind": "envelfo", "name": "fade", "reference": "fade", "output": "signal"}
        ],
        modulation={
            "sources": [
                {"name": "fade", "scope": "voice", "minimum": -1, "maximum": 1}
            ],
            "parameters": [
                {
                    "target": {"name": "processing", "parameter": "amplitude"},
                    "scope": "voice",
                    "unit": "ratio",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 1,
                }
            ],
            "routes": [
                {
                    "name": "fade",
                    "source": "fade",
                    "target": {"name": "processing", "parameter": "amplitude"},
                    "unit": "ratio",
                    "operation": "multiply",
                    "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 1}],
                }
            ],
        },
    )
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(
        document, {"asset": np.tile([0.125, 0.0625], (96000, 1))}
    )
    actions = trace.prepare(
        document.body, [onset(pitch=440).model_copy(update={"controls": {}})], seed=0
    ).actions
    stop = 10200
    voice = next(a for a in actions if isinstance(a, trace.VoiceStart))
    actions.append(
        VoiceRetirement(
            tick=stop,
            ordinal=0,
            voice_id=voice.voice_id,
            action="stop",
            cause=RetirementCause.transport_stop,
        )
    )
    renderer = sample_instrument.OfflineSampler(prepared, backend=backend)
    chunks = []
    for start, end in pairwise((0, 1, 1199, 2400, 4800, stop, 48000)):
        chunks.append(
            renderer.advance([a for a in actions if start <= a.tick < end], start, end)
        )
        snapshot = sample_instrument.SamplerSnapshot.model_validate_json(
            renderer.snapshot().model_dump_json()
        )
        renderer = sample_instrument.OfflineSampler(prepared, backend=backend)
        renderer.restore(snapshot)
    age = np.maximum(0, np.arange(stop) - delay) / 48000
    triangle = 1 - 2 * np.abs((20 * age + 0.25) % 1 - 0.5)
    gain = np.zeros(48000)
    gain[:stop] = triangle * np.minimum(1, age / 0.05)
    check_audio(
        tmp_path / "sample-patch.wav",
        np.concatenate(chunks),
        gain[:, None] * [0.125, 0.09375],
    )


@pytest.mark.parametrize("location", ["instrument", "slot"])
@pytest.mark.parametrize("kind", ["velocity", "key"])
@pytest.mark.parametrize("delay", [0, 60])
def test_event_bindings_keep_each_voice_value_through_controls_and_restore(
    backend: Literal["numpy", "native"],
    tmp_path: Path,
    location: str,
    kind: str,
    delay: int,
) -> None:
    scale = 127 if kind == "key" else 1
    raw = sample_score(frames=96000).model_dump(mode="json")
    raw["body"]["slots"][0]["playback"]["start_delay_seconds"] = delay / 48000
    raw["body"]["settings"]["controls"] = {kind: {"default": 0.8}}
    settings = (
        raw["body"]["settings"] if location == "instrument" else raw["body"]["slots"][0]
    )
    settings["modulation"] = {
        "sources": [
            {"name": "note-event", "scope": "voice", "minimum": 0, "maximum": scale}
        ],
        "parameters": [
            {
                "target": {"name": "processing", "parameter": "amplitude"},
                "scope": "voice",
                "unit": "ratio",
                "minimum": 0,
                "maximum": 1,
                "default": 1,
            }
        ],
        "routes": [
            {
                "name": "event-gain",
                "source": "note-event",
                "target": {"name": "processing", "parameter": "amplitude"},
                "unit": "ratio",
                "operation": "multiply",
                "points": [
                    {"input": v * scale / 127, "amount": (v / 127) ** 2}
                    for v in range(128)
                ],
            }
        ],
    }
    settings["bindings"] = [{"name": "note-event", "kind": kind}]
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(
        document,
        {
            "asset": np.tile([0.125, 0.0625], (96000, 1)),
        },
    )
    events: list[PerformanceEvent] = [
        onset(frame=f, trigger_id=n, pitch=440).model_copy(
            update={
                "velocity": v if kind == "velocity" else 1 - v,
                "key": round(v * 127) if kind == "key" else 69,
                "controls": {kind: 0.8},
            }
        )
        for f, n, v in [
            (0, "first", 64 / 127),
            (1200, "second", 1),
            (2400, "quiet", 1 / 127),
            (3600, "zero", 0),
        ]
    ]
    events.append(
        ControlChange(
            tick=600, ordinal=0, scope="part", part="main", control=kind, value=0
        )
    )
    releases = [
        Release(tick=f, ordinal=0, part="main", trigger_id=n)
        for f, n in [
            (1800, "first"),
            (3000, "second"),
            (4200, "quiet"),
            (4800, "zero"),
        ]
    ]
    actions = trace.prepare(document.body, [*events, *releases], seed=0).actions
    renderer = sample_instrument.OfflineSampler(prepared, backend=backend)
    chunks: list[np.ndarray] = []
    for start, end in pairwise(
        (0, 1, 600, 1200, 1201, 1800, 2400, 3000, 3600, 4200, 4800, 48000)
    ):
        chunks.append(
            renderer.advance([a for a in actions if start <= a.tick < end], start, end)
        )
        snapshot = sample_instrument.SamplerSnapshot.model_validate_json(
            renderer.snapshot().model_dump_json()
        )
        renderer = sample_instrument.OfflineSampler(prepared, backend=backend)
        renderer.restore(snapshot)
    gain = np.zeros(48000)
    gain[delay:1800] += (64 / 127) ** 2
    gain[1200 + delay : 3000] += 1
    gain[2400 + delay : 4200] += (1 / 127) ** 2
    expected = gain[:, None] * [0.125, 0.09375]
    check_audio(tmp_path / f"voice-{kind}.wav", np.concatenate(chunks), expected)
    if backend != "numpy":
        return
    source = sample_instrument.PersistentSampler(prepared, voices=2)
    engine = live.NativeLiveEngine({"sample": source}, 48000)
    actual = np.empty((48000, 2))
    split = 2501
    for start, end in pairwise((0, 1801, split, 3001, 48000)):
        engine.advance_into(
            {"sample": [a for a in actions if start <= a.tick < end]},
            [],
            start,
            end,
            actual[start:end],
        )
        if end == split:
            saved = engine.snapshot()
    check_audio(tmp_path / f"voice-{kind}-native-live.wav", actual, expected)
    engine.restore(saved)
    replay_end = 5800
    replay = np.empty((replay_end - split, 2))
    for start in range(split, replay_end, 997):
        end = min(start + 997, replay_end)
        engine.advance_into(
            {"sample": [a for a in actions if start <= a.tick < end]},
            [],
            start,
            end,
            replay[start - split : end - split],
        )
    np.testing.assert_array_equal(replay, actual[split:replay_end])


@pytest.mark.parametrize("release_seconds", [Fraction(0), Fraction(1, 4)])
def test_zero_duration_curves_jump_between_linear_phases(
    backend: Literal["numpy", "native"], tmp_path: Path, release_seconds: Fraction
) -> None:
    raw = sample_score(frames=48000).model_dump(mode="json")
    raw["body"]["settings"]["envelope"] = Envelope(
        initial=0.1,
        segments=[
            Segment(duration=0, to=0.25, curve=-5),
            Segment(duration=Fraction(1, 4), to=0.75),
            Segment(duration=0, to=0.5, curve=5),
            Segment(duration=Fraction(1, 4), to=1),
            Segment(duration=0, to=0.8, curve=-5),
        ],
        release=[
            Segment(duration=0, to=0.6, curve=5),
            Segment(duration=release_seconds, to=0.2),
            Segment(duration=0, to=0, curve=-5),
        ],
    ).model_dump(mode="json")
    document = instrument.SampleInstrumentScore.model_validate(raw)
    audio = np.tile([0.25, 0.125], (48000, 1))
    prepared = sample_instrument.prepare(document, {"asset": audio})
    actions = trace.prepare(
        document.body,
        [
            onset(pitch=440).model_copy(update={"controls": {}}),
            Release(tick=30000, ordinal=0, part="main", trigger_id="note"),
        ],
        seed=0,
    ).actions
    renderer = sample_instrument.OfflineSampler(prepared, backend=backend)
    boundaries = [
        0,
        1,
        11999,
        12000,
        12001,
        24000,
        24001,
        29999,
        30000,
        30001,
        41999,
        42000,
        48000,
    ]
    chunks = [
        renderer.advance([a for a in actions if s <= a.tick < e], s, e)
        for s, e in pairwise(boundaries)
    ]
    amplitude = np.zeros(48000)
    amplitude[:12000] = 0.25 + np.arange(12000) / 12000 * 0.5
    amplitude[12000:24000] = 0.5 + np.arange(12000) / 12000 * 0.5
    amplitude[24000:30000] = 0.8
    if release_seconds:
        amplitude[30000:42000] = 0.6 - np.arange(12000) / 12000 * 0.4
    expected = amplitude[:, None] * [0.25, 0.1875]
    check_audio(tmp_path / "zero-duration-curves.wav", np.concatenate(chunks), expected)
    assert renderer.snapshot().voices == []


@pytest.mark.parametrize("phase", ["segments", "release"])
@pytest.mark.parametrize("curve", [-1000, -5, 5, 1000])
def test_curved_amplitude_matches_portable_segments(
    phase: str, curve: float, backend: Literal["numpy", "native"], tmp_path: Path
) -> None:
    from ufor.envelope import curve_progress

    raw = sample_score(frames=48000).model_dump(mode="json")
    definition = Envelope(
        segments=[Segment(duration=Fraction(1, 4), to=1)],
        release=[Segment(duration=Fraction(1, 4), to=0)],
    ).model_dump(mode="json")
    definition[phase][0]["curve"] = curve
    raw["body"]["settings"]["envelope"] = definition
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(document, {"asset": np.ones((48000, 2))})
    actions = trace.prepare(
        document.body,
        [
            onset(pitch=440).model_copy(update={"controls": {}}),
            Release(tick=24000, ordinal=0, part="main", trigger_id="note"),
        ],
        seed=0,
    ).actions
    renderer = sample_instrument.OfflineSampler(prepared, backend)
    prefix = renderer.advance([a for a in actions if a.tick < 27001], 0, 27001)
    restored = sample_instrument.OfflineSampler(prepared, backend)
    restored.restore(renderer.snapshot())
    tail = renderer.advance([], 27001, 48000)
    np.testing.assert_array_equal(restored.advance([], 27001, 48000), tail)
    expected = np.ones(48000)
    expected[:12000] = [
        curve_progress(i / 12000, curve if phase == "segments" else 0)
        for i in range(12000)
    ]
    expected[24000:36000] = [
        1 - curve_progress(i / 12000, curve if phase == "release" else 0)
        for i in range(12000)
    ]
    expected[36000:] = 0
    check_audio(
        tmp_path / "curved-amplitude.wav",
        np.concatenate([prefix, tail]),
        np.column_stack([expected, expected * 1.25]),
    )


@pytest.mark.parametrize("block", [64, 997, 1024])
def test_sampler_consumes_sustain_controls_and_group_envelope_with_restores(
    backend: Literal["numpy", "native"], tmp_path: Path, block: int
) -> None:
    raw = sample_score(native_rate=24000).model_dump(mode="json")
    dynamic = dynamic_score().model_dump(mode="json")["body"]
    common = raw["body"]["settings"]
    common["controls"] = {**dynamic["controls"], "pedal": {"default": 0}}
    common["sustain"] = {"control": "pedal"}
    common["processing"] = {"volume_db": 6, "tuning_cents": 1200}
    raw["body"]["groups"] = [
        {
            "name": "group",
            "processing": {"volume_db": -6},
            "envelope": {
                "segments": [{"duration": "1/20 s", "to": 1}],
                "release": [{"duration": "1/4 s", "to": 0.25}],
            },
            "bindings": dynamic["voices"][0]["bindings"],
            "modulation": dynamic["voices"][0]["modulation"],
        }
    ]
    slot = raw["body"]["slots"][0]
    # Omission inherits the group's whole setting categories.
    for name in (
        "processing",
        "envelope",
        "envelfos",
        "bindings",
        "modulation",
    ):
        slot.pop(name, None)
    slot["group"] = "group"
    document = instrument.SampleInstrumentScore.model_validate(raw)
    ramp = np.arange(96000, dtype=np.float64) / 96000
    audio = np.column_stack([ramp, 1 - ramp])
    prepared = sample_instrument.prepare(document, {"asset": audio})
    events = [
        onset(pitch=220),
        change(120, 1),
        change(1000, 1, "pedal", scope="part"),
        change(12000, 1, "bend"),
        Release(tick=18000, ordinal=0, part="main", trigger_id="note"),
        change(24000, 0, "pedal", scope="part"),
        change(27000, 0.2),
    ]
    if backend == "native":
        prepared_trace = sample_instrument.prepare_trace(prepared, events, seed=0)
        assert prepared_trace == sample_instrument.prepare_trace(
            document.body, events, seed=0
        )
    else:
        prepared_trace = trace.prepare(document.body, events, seed=0)
    actions = prepared_trace.actions
    renderer = sample_instrument.OfflineSampler(prepared, backend=backend)
    boundaries = sorted(
        {
            0,
            48000,
            121,
            23999,
            24000,
            24001,
            27001,
            35999,
            36000,
            *range(0, 48000, block),
        }
    )
    chunks: list[np.ndarray] = []
    for start, end in pairwise(boundaries):
        chunks.append(
            renderer.advance([a for a in actions if start <= a.tick < end], start, end)
        )
        saved = renderer.snapshot()
        assert bool(saved.voices) == (end < 36000)
        if end in (121, 24000, 24001, 27001, 35999):
            encoded = saved.model_dump_json()
            restored = sample_instrument.OfflineSampler(prepared, backend=backend)
            restored.restore(
                sample_instrument.SamplerSnapshot.model_validate_json(encoded)
            )
            renderer.advance([], end, end + 1)
            assert restored.snapshot().model_dump_json() == encoded
            assert (
                restored.definition.samples["sample"].samples
                is prepared.samples["sample"].samples
            )
            renderer = restored
    frames = np.arange(48000)
    progress = np.minimum(frames, 12000) * 0.5 + np.maximum(frames - 12000, 0)
    envelope = np.minimum(frames / 2400, 1) * (
        1 - 0.75 * np.clip((frames - 24000) / 12000, 0, 1)
    )
    envelope[36000:] = 0
    gain = (
        0.5
        + 0.5 * np.clip((frames - 120) / 240, 0, 1)
        - 0.8 * np.clip((frames - 27000) / 240, 0, 1)
    )
    expected = (
        np.column_stack([progress / 96000, 1 - 0.75 * progress / 96000])
        * (envelope * gain)[:, None]
    )
    check_audio(
        tmp_path / "sample-sustain-controls.wav", np.concatenate(chunks), expected
    )


@pytest.mark.parametrize("mode", [LoopMode.until_release, LoopMode.through_release])
def test_sample_voice_shares_fractional_minimum_hold_with_loop_and_envelope(
    backend: Literal["numpy", "native"], tmp_path: Path, mode: LoopMode
) -> None:
    sample = sampler.PreparedSample(
        samples=np.arange(6, dtype=np.float64)[:, None] / 10,
        native_rate=48000,
        sample_rate=48000,
        slice=Slice(
            name="slice",
            asset="asset",
            end_frame=6,
            loop=Loop(start_frame=1, end_frame=4, mode=mode),
        ),
        playback=Playback(direction="mirror"),
    )
    definition = sampler.PreparedSampleVoice(
        sample_rate=48000,
        slice=sample.slice,
        routes=[[1, -0.5, 0]],
        pitch_ratio=2,
        minimum_hold_seconds=Fraction(3, 96000),
        envelope=Envelope(
            segments=[Segment(duration=Fraction(4, 48000), to=1)],
            release=[Segment(duration=Fraction(5, 96000), to=0.25)],
        ),
    )
    renderer = sampler.SampleVoiceRenderer.start(definition, sample, backend=backend)
    assert renderer.release()
    assert not renderer.release()
    chunks: list[np.ndarray] = []
    for start, end in pairwise([0, 1, 2, 3, 4, 48000]):
        renderer = sampler.SampleVoiceRenderer.model_validate_json(
            renderer.model_dump_json()
        )
        chunks.append(renderer.render(sample, end - start))
        assert renderer.complete == (
            end >= (3 if mode == LoopMode.until_release else 4)
        )
    expected = np.zeros((48000, 3))
    prefix = (
        [0, 0.05, 0.14, 0] if mode == LoopMode.until_release else [0, 0.05, 0.07, 0.06]
    )
    expected[:4, 0] = prefix
    expected[:4, 1] = -0.5 * np.array(prefix)
    check_audio(tmp_path / "sample-minimum-hold.wav", np.concatenate(chunks), expected)
    assert renderer.complete
    saved = renderer.source
    assert not np.any(renderer.render(sample, 48000))
    assert renderer.source == saved


@pytest.mark.parametrize("mode", ["while_held", "one_shot"])
def test_source_exhaustion_and_one_shot_release_retire_at_exact_frames(
    backend: Literal["numpy", "native"], tmp_path: Path, mode: str
) -> None:
    raw = sample_score(frames=4).model_dump(mode="json")
    raw["body"]["settings"]["playback"]["mode"] = mode
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(document, {"asset": np.ones((4, 2))})
    actions = trace.prepare(
        document.body,
        [
            onset(pitch=440).model_copy(update={"controls": {}}),
            Release(tick=2, ordinal=0, part="main", trigger_id="note"),
        ],
        seed=0,
    ).actions
    renderer = sample_instrument.OfflineSampler(prepared, backend=backend)
    chunks: list[np.ndarray] = []
    for start, end in pairwise([0, 1, 2, 3, 4, 48000]):
        chunks.append(
            renderer.advance([a for a in actions if start <= a.tick < end], start, end)
        )
        if end >= (3 if mode == "while_held" else 4):
            assert renderer.snapshot().voices == []
    expected = np.zeros((48000, 2))
    expected[: 2 if mode == "while_held" else 4] = [1, 1.25]
    check_audio(tmp_path / "source-exhaustion.wav", np.concatenate(chunks), expected)


def test_preparation_shares_audio_but_restore_rejects_different_decoded_content(
    backend: Literal["numpy", "native"],
) -> None:
    raw = sample_score(frames=4).model_dump(mode="json")
    raw["body"]["slots"].append({**raw["body"]["slots"][0], "name": "other"})
    document = instrument.SampleInstrumentScore.model_validate(raw)
    audio = np.ones((4, 2))
    prepared = sample_instrument.prepare(document, {"asset": audio})
    assert prepared.samples["sample"].samples is prepared.samples["other"].samples
    audio[:] = 0
    different = sample_instrument.prepare(document, {"asset": audio})
    snapshot = sample_instrument.OfflineSampler(prepared, backend=backend).snapshot()
    with pytest.raises(EngineError, match="decoded audio"):
        sample_instrument.OfflineSampler(different, backend=backend).restore(snapshot)


def test_prepared_replacement_and_transport_stop_apply_before_the_sample(
    backend: Literal["numpy", "native"],
    tmp_path: Path,
) -> None:
    raw = sample_score(frames=100).model_dump(mode="json")
    raw["body"]["settings"]["voice_policy"] = {
        "same_key": "replace",
        "maximum_voices": 8,
    }
    raw["body"]["settings"]["playback"]["mode"] = "one_shot"
    document = instrument.SampleInstrumentScore.model_validate(raw)
    audio = np.column_stack([np.arange(100) / 100, np.zeros(100)])
    prepared = sample_instrument.prepare(document, {"asset": audio})
    actions = trace.prepare(
        document.body,
        [
            onset(pitch=440).model_copy(update={"controls": {}}),
            onset(2, "other", pitch=880).model_copy(update={"controls": {}}),
        ],
        seed=0,
    ).actions
    last = next(a for a in reversed(actions) if isinstance(a, trace.VoiceStart))
    actions.append(
        VoiceRetirement(
            tick=5,
            ordinal=0,
            voice_id=last.voice_id,
            cause=RetirementCause.transport_stop,
            action="stop",
        )
    )
    renderer = sample_instrument.OfflineSampler(prepared, backend=backend)
    actual = renderer.advance(actions, 0, 48000)
    expected = np.zeros_like(actual)
    expected[:5, 0] = [0, 0.01, 0, 0.02, 0.04]
    expected[:, 1] = expected[:, 0] / 4
    check_audio(tmp_path / "sample-stop.wav", actual, expected)
    assert renderer.snapshot().voices == []


def test_resolved_variation_and_static_tuning_are_applied_once(
    backend: Literal["numpy", "native"], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = sample_score().model_dump(mode="json")
    raw["body"]["settings"]["processing"] = {"tuning_cents": 100, "volume_db": 3}
    slot = raw["body"]["slots"][0]
    slot["processing"] = {"tuning_cents": 200, "volume_db": -6}
    slot["variation"] = {"pitch_cents": 300, "gain_db": 3}
    slot["crossfades"] = [
        {"input": "key", "start": 45, "end": 93, "direction": "in"},
        {"input": "velocity", "start": 0, "end": 1, "direction": "out"},
    ]
    document = instrument.SampleInstrumentScore.model_validate(raw)
    ramp = np.arange(96000, dtype=np.float64) / 96000
    prepared = sample_instrument.prepare(
        document, {"asset": np.column_stack([ramp, 1 - ramp])}
    )
    actions = trace.prepare(
        document.body,
        [
            onset(pitch=220).model_copy(update={"controls": {}, "velocity": 0.5}),
            Release(tick=10000, ordinal=0, part="main", trigger_id="note"),
        ],
        seed=123,
    ).actions
    start = next(a for a in actions if isinstance(a, trace.VoiceStart))
    if backend == "native":

        def unexpected_reference_ratio(*args: object) -> float:
            pytest.fail("Native sampler used Python pitch mapping")

        monkeypatch.setattr(
            sample_instrument.playback, "pitch_ratio", unexpected_reference_ratio
        )
    actual = sample_instrument.OfflineSampler(prepared, backend=backend).advance(
        actions, 0, 48000
    )
    progress = (
        np.arange(10000) * 0.5 * 2 ** ((300 + start.variation.pitch_cents) / 1200)
    )
    expected = np.zeros_like(actual)
    expected[:10000] = np.column_stack(
        [progress / 96000, 1 - 0.75 * progress / 96000]
    ) * (0.25 * 10 ** ((-3 + start.variation.gain_db) / 20))
    check_audio(tmp_path / "sample-variation.wav", actual, expected)


def test_instrument_ramps_continue_in_silence_and_multiply_independent_trigger_gains(
    backend: Literal["numpy", "native"],
    tmp_path: Path,
) -> None:
    raw = sample_score().model_dump(mode="json")
    shared = dynamic_score(scope="instrument").body
    local = dynamic_score().body.voices[0]
    raw["body"]["settings"].update(
        {
            "controls": {n: c.model_dump() for n, c in shared.controls.items()},
            "bindings": [b.model_dump() for b in shared.voices[0].bindings],
            "modulation": shared.voices[0].modulation.model_dump(),
        }
    )
    raw["body"]["slots"][0].update(
        {
            "bindings": [b.model_dump() for b in local.bindings],
            "modulation": local.modulation.model_dump(),
        }
    )
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(document, {"asset": np.ones((96000, 2))})
    actions = trace.prepare(
        document.body,
        [
            change(0, 1, scope="instrument"),
            onset(120, "first", pitch=440, gain=0.25),
            onset(180, "second", pitch=440, gain=0.75),
            Release(tick=300, ordinal=0, part="main", trigger_id="first"),
            Release(tick=300, ordinal=1, part="main", trigger_id="second"),
        ],
        seed=0,
    ).actions
    actual = sample_instrument.OfflineSampler(prepared, backend=backend).advance(
        actions, 0, 48000
    )
    frames = np.arange(48000)
    gain = (0.5 + 0.5 * np.minimum(frames / 240, 1)) * np.where(
        frames < 120, 0, np.where(frames < 180, 0.25, np.where(frames < 300, 1, 0))
    )
    expected = np.column_stack([gain, 1.25 * gain])
    check_audio(tmp_path / "shared-and-trigger-controls.wav", actual, expected)
    independent = trace.prepare(
        document.body, [onset(gain=1, pitch=440)], seed=0
    ).actions
    isolated = sample_instrument.OfflineSampler(prepared, backend=backend).advance(
        independent, 0, 48000
    )
    check_audio(
        tmp_path / "independent-instance.wav",
        isolated,
        np.tile([0.5, 0.625], (48000, 1)),
    )


def test_persistent_sampler_matches_native_across_blocks_and_restore(
    tmp_path: Path,
) -> None:
    raw = sample_score().model_dump(mode="json")
    raw["body"]["settings"]["processing"] = {
        "tuning_cents": 120,
        "volume_db": -3,
    }
    document = instrument.SampleInstrumentScore.model_validate(raw)
    frames = np.arange(96000)
    audio = np.column_stack([np.sin(2 * np.pi * frames * 220 / 48000), np.zeros(96000)])
    prepared = sample_instrument.prepare(document, {"asset": audio})
    actions = sample_instrument.prepare_trace(
        document.body,
        [
            onset(pitch=440).model_copy(update={"controls": {}}),
            onset(17003, "second", pitch=330).model_copy(update={"controls": {}}),
        ],
        seed=0,
    ).actions
    expected = sample_instrument.OfflineSampler(prepared, "native").advance(
        actions, 0, 48000
    )
    engine = sample_instrument.PersistentSampler(prepared, voices=4)
    chunks = []
    boundaries = [0, 997, 17004, 24001, 48000]
    for start, end in pairwise(boundaries):
        chunks.append(
            engine.advance([a for a in actions if start <= a.tick < end], start, end)
        )
        if end == 24001:
            snapshot = engine.snapshot()
    actual = np.concatenate(chunks)
    restored = sample_instrument.PersistentSampler(prepared, voices=4)
    restored.restore(snapshot)
    replay = restored.advance([], 24001, 48000)

    check_audio(tmp_path / "persistent-sampler.wav", actual, expected)
    np.testing.assert_allclose(replay, actual[24001:], atol=0)

    native = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared, voices=4)},
        997,
    )
    native_audio = np.empty_like(expected)
    for start in range(0, 48000, 997):
        end = min(start + 997, 48000)
        native.advance_into(
            {"sample": [a for a in actions if start <= a.tick < end]},
            [],
            start,
            end,
            native_audio[start:end],
        )
        if end == 23928:
            native_snapshot = native.snapshot()
    restored_native = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared, voices=4)},
        997,
    )
    restored_native.restore(native_snapshot)
    native_replay = np.empty((48000 - 23928, 2))
    for start in range(23928, 48000, 997):
        end = min(start + 997, 48000)
        restored_native.advance_into(
            {"sample": []},
            [],
            start,
            end,
            native_replay[start - 23928 : end - 23928],
        )

    check_audio(tmp_path / "native-owner-sampler.wav", native_audio, expected)
    np.testing.assert_allclose(native_replay, native_audio[23928:], atol=0)


@pytest.mark.parametrize(
    "direction,prefix", [("backward", [3, 2, 1, 0]), ("mirror", [0, 1, 2, 3, 2, 1, 0])]
)
def test_unpitched_samples_inherit_direction_without_inventing_pitch(
    backend: Literal["numpy", "native"],
    tmp_path: Path,
    direction: str,
    prefix: list[float],
) -> None:
    raw = sample_score(frames=4).model_dump(mode="json")
    raw["body"]["settings"]["playback"]["direction"] = direction
    raw["body"]["slots"][0]["mapping"].update(
        {"pitch_tracking": False, "reference_pitch_hz": None}
    )
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(
        document,
        {"asset": np.column_stack([np.arange(4, dtype=np.float64), np.zeros(4)])},
    )
    actions = trace.prepare(
        document.body,
        [onset().model_copy(update={"controls": {}, "pitch_hz": None})],
        seed=0,
    ).actions
    renderer = sample_instrument.OfflineSampler(prepared, backend=backend)
    actual = renderer.advance(actions, 0, 48000)
    expected = np.zeros_like(actual)
    expected[: len(prefix), 0] = prefix
    expected[:, 1] = expected[:, 0] / 4
    check_audio(tmp_path / "unpitched-direction.wav", actual, expected)
    assert renderer.snapshot().voices == []


@pytest.mark.parametrize(
    ("audio", "error"),
    [
        ({}, "Decoded assets must match the referenced asset IDs"),
        ({"asset": np.ones((4,))}, "does not match its frame/channel layout"),
        ({"asset": np.ones((3, 2))}, "does not match its frame/channel layout"),
    ],
)
def test_preparation_validates_decoded_asset_inventory(
    audio: dict[str, np.ndarray], error: str
) -> None:
    with pytest.raises(sample_instrument.synth.EngineError, match=error):
        sample_instrument.prepare(sample_score(frames=4), audio)


def test_asset_inventory_budget_applies_to_sampler_preparation() -> None:
    document = sample_score(frames=4, native_rate=44100)
    audio = {"asset": np.ones((4, 2))}
    with pytest.raises(sample_instrument.synth.EngineError, match="inventory records"):
        sample_instrument.prepare(document, audio, max_records=4)
    prepared = sample_instrument.prepare(document, audio, max_records=5)
    assert prepared.sample_rate == 48000
    assert prepared.samples["sample"].native_rate == 44100


def test_preparation_rejects_invalid_filter_bounds_before_rendering() -> None:
    raw = sample_score(frames=4).model_dump(mode="json")
    raw["body"]["settings"]["processing"]["filters"] = [
        {"name": "low", "response": "lowpass", "cutoff_hz": 24000}
    ]
    document = instrument.SampleInstrumentScore.model_validate(raw)
    with pytest.raises(ValueError, match="Filter low: invalid cutoff"):
        sample_instrument.prepare(document, {"asset": np.ones((4, 2))})


@pytest.mark.parametrize("loop", ["none", "until_release", "finite"])
def test_exhausted_sample_does_not_evaluate_later_voice_parameters(
    backend: Literal["numpy", "native"],
    tmp_path: Path,
    loop: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = sample_score(frames=2).model_dump(mode="json")
    active = 4 if loop == "finite" else 2
    dynamic = dynamic_score(smoothing=str(Fraction(2 * active, 48000))).body
    raw["body"]["settings"]["controls"] = {
        n: c.model_dump() for n, c in dynamic.controls.items()
    }
    slot = raw["body"]["slots"][0]
    slot["modulation"] = dynamic.voices[0].modulation.model_dump(mode="json")
    slot["bindings"] = [b.model_dump(mode="json") for b in dynamic.voices[0].bindings]
    slot["modulation"]["parameters"][0]["maximum"] = 1.5 - 1 / (2 * active)
    slot["modulation"]["routes"][0]["operation"] = "add"
    if loop != "none":
        raw["body"]["slices"][0]["loop"] = {"start_frame": 0, "end_frame": 2}
    if loop == "finite":
        raw["body"]["slices"][0]["loop"]["repeat_count"] = 1
    if loop == "until_release":
        raw["body"]["settings"]["envelope"]["release"] = [
            {"duration": "1/2 s", "to": 0}
        ]
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(document, {"asset": np.ones((2, 2))})
    actions = trace.prepare(
        document.body,
        [
            onset(pitch=440, gain=0),
            change(0, 1),
            *(
                [Release(tick=2, ordinal=0, part="main", trigger_id="note")]
                if loop == "until_release"
                else []
            ),
        ],
        seed=0,
    ).actions
    expected = np.zeros((48000, 2))
    expected[:active] = (1 + np.arange(active) / (2 * active))[:, None] * [1, 1.25]
    if backend == "native":

        def unexpected_reference_bound(*args: object) -> float:
            pytest.fail("Native sampler looked up tuning bounds in Python")

        monkeypatch.setattr(
            sample_instrument, "_maximum_tuning", unexpected_reference_bound
        )
    renderer = sample_instrument.OfflineSampler(prepared, backend=backend)
    actual = renderer.advance(actions, 0, 48000)
    check_audio(tmp_path / "exhausted-control-ramp.wav", actual, expected)
    assert renderer.snapshot().voices == []
