from pathlib import Path
from time import perf_counter_ns
from typing import Literal

import numpy as np
import pytest
from test_filters import matrix_filter
from test_lfo_instrument import tempo_with_pause_and_seek
from test_render import decode
from test_synth import check_audio, score
from ufor.events import ControlChange, PerformanceEvent, Release, Trigger
from ufor.instrument_trace import TraceAction
from ufor.modular import ModularScore
from ufor.noise import white_sample
from ufor.samples.processing import ResonantFilter
from ufor.synth import SynthInstrumentScore
from ufor.synth_trace import VoiceStart

from enge import synth
from enge.live import NativeLiveEngine
from enge.midi import MidiPerformance
from enge.modular import StreamPlayer, render_stream
from enge.render import render_midi


def instrument(
    nodes: list[dict[str, object]], output: str, **settings: object
) -> SynthInstrumentScore:
    raw = score().model_dump(mode="json", exclude_none=True)
    voice = raw["body"]["voices"][0]
    del voice["oscillator"]
    del voice["synchronize_oscillator"]
    voice["modular"] = {"modules": nodes, "outputs": {"mono": output}}
    voice.update(settings)
    raw["body"]["controls"] = {"speed": {}, "pressure": {}, "pedal": {}}
    raw["body"]["sustain"] = {"control": "pedal"}
    raw["body"]["voice_policy"] = {"maximum_voices": 2, "overflow": "replace_oldest"}
    return SynthInstrumentScore.model_validate(raw)


def note(tick: int = 0, name: str = "a", hz: float = 440) -> Trigger:
    return Trigger(
        tick=tick, ordinal=0, part="main", trigger_id=name, key=69, pitch_hz=hz
    )


def render_voice(
    definition: SynthInstrumentScore,
    events: list[PerformanceEvent],
    boundary: int,
    expected_fault: str | None = None,
) -> np.ndarray:
    prepared = synth.prepare(definition)
    actions: list[TraceAction] = list(
        synth.prepare_trace(definition, events, seed=12).actions
    )
    reference = synth.OfflineSynth(prepared).advance(actions, 0, 48000)
    offline = synth.OfflineSynth(prepared, "native")
    live = NativeLiveEngine({"lead": synth.PersistentSynth(prepared, voices=2)}, 127)
    output = np.empty_like(reference)
    rendered = np.empty_like(reference)
    start = 0
    for stop, size in [(min(8, boundary), 1), (boundary, 127), (48000, 512)]:
        if stop == start:
            continue
        worst = 0
        if start == boundary:
            snapshot = live.snapshot()
            live.close()
            live = NativeLiveEngine(
                {"lead": synth.PersistentSynth(prepared, voices=2)}, 512
            )
            live.restore(snapshot)
            saved = offline.snapshot()
            offline = synth.OfflineSynth(prepared, "native")
            offline.restore(saved)
        while start < stop:
            end = min(start + size, stop)
            batch = [a for a in actions if start <= a.tick < end]
            before = perf_counter_ns()
            live.advance_into({"lead": batch}, [], start, end, output[start:end])
            if end - start == size:
                worst = max(worst, perf_counter_ns() - before)
            rendered[start:end] = offline.advance(batch, start, end)
            start = end
        if worst and size > 1:
            print(f"{size} frames, worst {worst / 1e6:.3f} ms of {size / 48:.3f} ms")
    assert live.modular_faults() == (
        {"lead": {0: expected_fault}} if expected_fault else {}
    )
    live.close()
    np.testing.assert_allclose(rendered, reference, atol=1e-10)
    np.testing.assert_allclose(output, reference, atol=1e-10)
    return reference


def test_sustained_notes_keep_independent_gates_and_pressure(tmp_path: Path) -> None:
    definition = instrument(
        [
            dict(name="gate", kind="note_gate"),
            dict(name="level", kind="affine", input="gate", unit="gain"),
            dict(name="pressure", kind="control", control="pressure", scope="trigger"),
            dict(name="out", kind="product", input="pressure", gain="level"),
        ],
        "out",
        envelope={
            "segments": [{"duration": 0, "to": 1}],
            "release": [{"duration": "250 ms", "to": 0}],
        },
    )
    audio = render_voice(
        definition,
        [
            note().model_copy(update={"controls": {"pressure": 0.25}}),
            ControlChange(
                tick=12, ordinal=1, control="pedal", scope="part", part="main", value=1
            ),
            Release(tick=500, ordinal=2, part="main", trigger_id="a"),
            note(600, "b", 220).model_copy(update={"controls": {"pressure": 0.5}}),
            ControlChange(
                tick=750,
                ordinal=3,
                control="pressure",
                scope="trigger",
                part="main",
                trigger_id="b",
                value=0.375,
            ),
            ControlChange(
                tick=1000,
                ordinal=4,
                control="pedal",
                scope="part",
                part="main",
                value=0,
            ),
        ],
        1300,
    )
    expected = np.zeros_like(audio)
    expected[:1000, 0] = 0.25
    expected[600:750, 0] += 0.5
    expected[750:, 0] += 0.375
    check_audio(tmp_path / "sustain.wav", audio, expected)


def test_runaway_feedback_mutes_only_the_failed_voice(tmp_path: Path) -> None:
    definition = instrument(
        [
            dict(name="seed", kind="control", control="pressure", scope="trigger"),
            dict(name="memory", kind="delay", input="mix"),
            dict(name="feedback", kind="product", input="memory", gain=1e200),
            dict(name="mix", kind="sum", a="seed", b="feedback"),
            dict(name="tap", kind="product", input="mix", gain=1e-201),
            dict(name="out", kind="sum", a="tap", b=0.25),
        ],
        "out",
    )
    events: list[PerformanceEvent] = [
        note().model_copy(update={"controls": {"pressure": 1.0}}),
        note(1, "b"),
    ]
    with pytest.warns(RuntimeWarning, match="feedback on frame 2"):
        audio = render_voice(definition, events, 3, "feedback")
    expected = np.zeros_like(audio)
    expected[:, 0] = 0.25
    expected[1, 0] = 0.6
    check_audio(tmp_path / "runaway.wav", audio, expected)


def test_invalid_voice_cannot_poison_a_chord(tmp_path: Path) -> None:
    definition = instrument(
        [
            dict(name="key", kind="note_pitch"),
            dict(name="wave", kind="saw", frequency_hz="key"),
        ],
        "wave",
    )
    with pytest.warns(RuntimeWarning, match="wave on frame 0") as warnings:
        audio = render_voice(definition, [note(hz=26000), note(7, "b")], 128, "wave")
    assert len(warnings) == 2
    expected = np.zeros_like(audio)
    expected[7:, 0] = 2 * ((440 * np.arange(47993)) % 48000) / 48000 - 1
    check_audio(tmp_path / "chord.wav", audio, expected)


def test_fixed_cutoff_matches_synth_and_rejects_another_patch(tmp_path: Path) -> None:
    definition = instrument(
        [
            dict(name="key", kind="note_pitch"),
            dict(name="wave", kind="saw", frequency_hz="key"),
            dict(name="tone", kind="lowpass", input="wave", cutoff_hz=2000),
        ],
        "tone",
    )
    raw = score().model_dump(mode="json")
    source = raw["body"]["voices"][0]
    source["oscillator"] = {"waveform": "triangle", "duty_cycle": 1}
    source["processing"] = {
        "filters": [
            dict(name="tone", response="lowpass", cutoff_hz=2000, q=float(np.sqrt(0.5)))
        ]
    }
    regular = SynthInstrumentScore.model_validate(raw)
    expected = synth.OfflineSynth(synth.prepare(regular)).advance(
        list(synth.prepare_trace(regular, [note()], 0).actions), 0, 48000
    )
    actual = render_voice(definition, [note()], 128)
    check_audio(tmp_path / "static.wav", actual, expected)
    player = NativeLiveEngine(
        {"lead": synth.PersistentSynth(synth.prepare(definition), voices=2)}, 127
    )
    altered = instrument([dict(name="tone", kind="sine", frequency_hz=440)], "tone")
    peer = NativeLiveEngine(
        {"lead": synth.PersistentSynth(synth.prepare(altered), voices=2)}, 127
    )
    with pytest.raises(ValueError):
        player.restore(peer.snapshot())
    assert player.frame == 0
    player.close()
    peer.close()


def test_saw_sweep_becomes_audio_rate_without_a_phase_reset(tmp_path: Path) -> None:
    definition = instrument(
        [
            dict(name="filter", kind="lowpass", input="tone", cutoff_hz="cut"),
            dict(name="key", kind="note_pitch"),
            dict(name="tone", kind="saw", frequency_hz="key"),
            dict(name="knob", kind="control", control="speed"),
            dict(
                name="rate", kind="affine", input="knob", scale=435, offset=5, unit="hz"
            ),
            dict(name="sweep", kind="sine", frequency_hz="rate"),
            dict(
                name="cut",
                kind="affine",
                input="sweep",
                scale=800,
                offset=2000,
                unit="hz",
            ),
        ],
        "filter",
    )
    change = ControlChange(
        tick=12001, ordinal=1, control="speed", scope="part", part="main", value=1
    )
    audio = render_voice(definition, [note(), change], 12002)
    frames = np.arange(48000)
    wave = 2 * ((440 * frames) % 48000) / 48000 - 1
    phase = 5 * frames + 435 * np.maximum(0, frames - 12001)
    cutoff = 2000 + 800 * np.sin(2 * np.pi * phase / 48000)
    params = np.column_stack([cutoff, np.full(48000, np.sqrt(0.5))])
    expected = matrix_filter(
        [ResonantFilter(name="tone", response="lowpass", cutoff_hz=2000)],
        np.column_stack([wave, np.zeros(48000)]),
        params[:, None, :],
    )
    check_audio(tmp_path / "sweep.wav", audio, expected)


def test_midi_note_ends_while_stream_return_continues(tmp_path: Path) -> None:
    definition = instrument(
        [
            dict(name="key", kind="note_pitch"),
            dict(name="tone", kind="sine", frequency_hz="key"),
        ],
        "tone",
    )
    performance = MidiPerformance(
        sample_rate=48000,
        frames=48000,
        tempo_map=tempo_with_pause_and_seek(),
        parts={
            "main": [
                note(),
                Release(tick=24000, ordinal=1, part="main", trigger_id="a"),
            ]
        },
    )
    path = tmp_path / "note.flac"
    render_midi(
        performance,
        {"main": (definition, {})},
        path,
        block_size=127,
        backend="native",
        tail_frames=0,
    )
    audio = decode(path)
    patch = stream_score(
        [
            dict(name="dry", kind="audio_input", port="in"),
            dict(name="carrier", kind="sine", frequency_hz=5),
            dict(name="mix", kind="sum", a="dry", b="carrier"),
        ],
        {"out": "mix"},
        inputs=["in"],
    )
    player = StreamPlayer(patch, 48000)
    for start in range(0, 48000, 512):
        end = min(start + 512, 48000)
        player.advance_into(
            {"in": audio[start:end, 0]}, start, end, {"out": audio[start:end, 1]}
        )
    phase = 2 * np.pi * np.arange(48000) / 48000
    expected = np.zeros_like(audio)
    expected[:24000, 0] = np.sin(440 * phase[:24000])
    expected[:, 1] = expected[:, 0] + np.sin(5 * phase)
    check_audio(tmp_path / "return.wav", audio, expected, atol=1.2e-7)


def test_feedback_restores_previous_sample_and_clears_on_reuse(tmp_path: Path) -> None:
    definition = instrument(
        [
            dict(name="start", kind="note_on"),
            dict(name="impulse", kind="affine", input="start"),
            dict(name="memory", kind="delay", input="mix"),
            dict(name="return", kind="product", input="memory", gain=0.5),
            dict(name="mix", kind="sum", a="impulse", b="return"),
        ],
        "mix",
    )
    audio = render_voice(
        definition,
        [
            note(),
            Release(tick=8, ordinal=1, part="main", trigger_id="a"),
            note(16, "b"),
        ],
        1,
    )
    expected = np.zeros_like(audio)
    expected[:8, 0] = 0.5 ** np.arange(8)
    expected[16:, 0] = 0.5 ** np.arange(48000 - 16)
    check_audio(tmp_path / "feedback.wav", audio, expected)


def test_stealing_resets_the_oldest_patch_and_keeps_the_other_note(
    tmp_path: Path,
) -> None:
    definition = instrument(
        [
            dict(name="key", kind="note_pitch"),
            dict(name="wave", kind="saw", frequency_hz="key"),
        ],
        "wave",
    )
    audio = render_voice(
        definition, [note(), note(111, "b", 220), note(1000, "c", 330)], 998
    )
    expected = np.zeros_like(audio)
    for start, stop, hz in [(0, 1000, 440), (111, 48000, 220), (1000, 48000, 330)]:
        expected[start:stop, 0] += (
            2 * ((hz * np.arange(stop - start)) % 48000) / 48000 - 1
        )
    check_audio(tmp_path / "steal.wav", audio, expected)


def test_clocked_noise_drives_quantized_pitch_with_a_shared_gate(
    tmp_path: Path,
) -> None:
    definition = instrument(
        [
            dict(name="sample", kind="noise"),
            dict(name="motion", kind="generator", binding="wave"),
            dict(name="clock", kind="saw", frequency_hz=8),
            dict(name="edge", kind="threshold", input="clock", lower=-0.9999, upper=0),
            dict(name="low", kind="not", gate="edge"),
            dict(name="held", kind="note_gate"),
            dict(name="start", kind="note_on"),
            dict(name="beat", kind="and", a="low", b="held"),
            dict(name="strike", kind="or", a="beat", b="start"),
            dict(name="wide", kind="pulse", gate="strike", frames=480),
            dict(name="hold", kind="latch", input="sample", gate="strike"),
            dict(name="glide", kind="slew", input="hold", rise=10, fall=20),
            dict(name="steps", kind="quantize", input="glide", step=0.125),
            dict(
                name="interval", kind="affine", unit="cents", scale=800, input="steps"
            ),
            dict(name="key", kind="note_pitch"),
            dict(name="tuned", kind="pitch", base_hz="key", cents="interval"),
            dict(name="tone", kind="sine", frequency_hz="tuned"),
            dict(name="level", kind="affine", unit="gain", input="wide"),
            dict(name="amp", kind="product", input="tone", gain="level"),
            dict(name="mix", kind="sum", a="amp", b="motion"),
        ],
        "mix",
        envelfos={"motion": {"kind": "lfo", "rate": 1}},
        modulation={
            "sources": [{"name": "wave", "scope": "voice", "minimum": -1, "maximum": 1}]
        },
        bindings=[{"name": "wave", "kind": "envelfo", "reference": "motion"}],
    )
    audio = render_voice(definition, [note()], 6001)
    actions = synth.prepare_trace(definition, [note()], seed=12).actions
    key = next(a.envelfo_key for a in actions if isinstance(a, VoiceStart))
    frames = np.arange(48000)
    held = white_sample(key, 0)
    glide = np.empty(48000)
    glide[0] = held
    for i in range(1, 48000):
        if i % 6000 == 1:
            held = white_sample(key, i)
        glide[i] = np.clip(held, glide[i - 1] - 20 / 48000, glide[i - 1] + 10 / 48000)
    pitch = 440 * 2 ** (np.floor(glide * 8 + 0.5) / 12)
    phase = np.concatenate(([0.0], np.cumsum(pitch[:-1], dtype=np.longdouble))) / 48000
    expected = np.zeros_like(audio)
    expected[:, 0] = np.sin(2 * np.pi * frames / 48000) + (
        frames % 6000 < 480
    ) * np.sin(2 * np.pi * phase)
    check_audio(tmp_path / "rhythm.wav", audio, expected, atol=2e-8)


def stream_score(
    modules: list[dict[str, object]], outputs: dict[str, str], **settings: object
) -> ModularScore:
    return ModularScore.model_validate(
        dict(
            name="ring",
            title="Ring modulation",
            body=dict(modules=modules, outputs=outputs, end_frame=48000, **settings),
        )
    )


def test_stream_modulates_external_audio_and_restores_across_block_sizes(
    backend: Literal["numpy", "native"], tmp_path: Path
) -> None:
    score = stream_score(
        [
            dict(name="mic_in", kind="audio_input", port="mic"),
            dict(name="rate", kind="control", control="speed"),
            dict(
                name="hz", kind="affine", input="rate", unit="hz", offset=5, scale=435
            ),
            dict(name="carrier", kind="sine", frequency_hz="hz"),
            dict(name="level", kind="affine", unit="gain", input="carrier"),
            dict(name="ring", kind="product", input="mic_in", gain="level"),
            dict(name="mix", kind="sum", a="mic_in", b="ring"),
        ],
        {"wet": "ring", "combined": "mix"},
        inputs=["mic"],
        controls={"speed": {}},
    )
    frames = np.arange(48000)
    mic = np.cos(np.pi * frames / 40) * 0.25
    speed = (frames >= 12001).astype(float)
    phase = 5 * frames + 435 * np.maximum(0, frames - 12001)
    wet = mic * np.sin(2 * np.pi * phase / 48000)
    expected = np.column_stack([wet, mic + wet])
    whole = render_stream(
        score,
        48000,
        {"mic": mic},
        controls={"speed": speed},
        backend=backend,
        block_size=48000,
    )
    check_audio(
        tmp_path / "ring.wav",
        np.column_stack([whole["wet"], whole["combined"]]),
        expected,
    )
    player = StreamPlayer(score, 48000, 127, backend=backend)
    actual = np.empty_like(expected)
    start = 0
    for boundary, size in [(16, 1), (12002, 127), (48000, 512)]:
        if start:
            snapshot = player.snapshot()
            player.stop()
            player = StreamPlayer(score, 48000, size, backend=backend)
            player.restore(snapshot)
        worst = 0
        while start < boundary:
            end = min(start + size, boundary)
            before = perf_counter_ns()
            player.advance_into(
                {"mic": mic[start:end]},
                start,
                end,
                {"wet": actual[start:end, 0], "combined": actual[start:end, 1]},
                controls={"speed": speed[start:end]},
            )
            if end - start == size:
                worst = max(worst, perf_counter_ns() - before)
            start = end
        if backend == "native" and size > 1:
            print(
                f"{size} frames, stream max {worst / 1e6:.3f} ms of {size / 48:.3f} ms"
            )
    assert player.stopped
    np.testing.assert_array_equal(
        actual, np.column_stack([whole["wet"], whole["combined"]])
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_coupled_delays_read_the_previous_frame_together(
    reverse: bool, backend: Literal["numpy", "native"], tmp_path: Path
) -> None:
    nodes: list[dict[str, object]] = [
        dict(name="a", kind="delay", input="mix"),
        dict(name="b", kind="delay", input="a"),
        dict(name="impulse", kind="audio_input", port="mic"),
        dict(name="echo", kind="product", input="b", gain=0.5),
        dict(name="mix", kind="sum", a="impulse", b="echo"),
    ]
    if reverse:
        nodes.reverse()
    score = stream_score(nodes, {"mix": "mix", "tap": "a"}, inputs=["mic"])
    impulse = np.zeros(48000)
    impulse[0] = 1
    mixed = render_stream(
        score,
        48000,
        {"mic": impulse},
        backend=backend,
        block_size=1 if reverse and backend == "native" else 127,
    )
    expected = np.zeros((48000, 2))
    expected[::2, 0] = expected[1::2, 1] = 0.5 ** np.arange(24000)
    check_audio(
        tmp_path / "coupled.wav",
        np.column_stack([mixed["mix"], mixed["tap"]]),
        expected,
    )


def test_free_clock_restores_pending_capture_and_does_not_need_notes(
    backend: Literal["numpy", "native"], tmp_path: Path
) -> None:
    score = stream_score(
        [
            dict(name="clock", kind="clock", period_frames=1001, subdivisions=3),
            dict(name="gate", kind="pulse", gate="clock", frames=16),
            dict(name="pulse_out", kind="affine", input="gate"),
            dict(name="wave", kind="saw", frequency_hz=1),
            dict(name="held", kind="latch", input="wave", gate="clock"),
        ],
        {"pulse": "pulse_out", "held": "held"},
    )
    player = StreamPlayer(score, 48000, 1, backend=backend)
    audio = np.empty((48000, 2))
    player.advance_into({}, 0, 1, {"pulse": audio[:1, 0], "held": audio[:1, 1]})
    snapshot = player.snapshot()
    player.stop()
    with pytest.raises(ValueError, match="interval"):
        player.advance_into({}, 1, 2, {})
    player = StreamPlayer(score, 48000, 512, backend=backend)
    with pytest.raises(ValueError, match="sample rate"):
        player.restore(StreamPlayer(score, 44100, backend=backend).snapshot())
    player.restore(snapshot)
    for start in range(1, 48000, 512):
        end = min(start + 512, 48000)
        player.advance_into(
            {}, start, end, {"pulse": audio[start:end, 0], "held": audio[start:end, 1]}
        )
    expected = np.zeros_like(audio)
    expected[:, 1] = -1
    for edge in np.arange(144) * 1001 // 3:
        expected[edge : edge + 16, 0] = 1
        expected[edge + 1 :, 1] = 2 * (edge + 1) / 48000 - 1
    check_audio(tmp_path / "clock.wav", audio, expected)


def test_bad_dynamic_frequency_silences_and_identifies_module(
    backend: Literal["numpy", "native"], tmp_path: Path
) -> None:
    score = stream_score(
        [
            dict(name="input", kind="audio_input", port="pitch"),
            dict(name="hz", kind="affine", unit="hz", input="input"),
            dict(name="wave", kind="sine", frequency_hz="hz"),
        ],
        {"out": "wave"},
        inputs=["pitch"],
    )
    hz = np.full(48000, 440.0)
    hz[253] = 24000
    player = StreamPlayer(score, 48000, 48000, backend=backend)
    audio = np.empty((48000, 1))
    player.advance_into({"pitch": hz}, 0, 48000, {"out": audio[:, 0]})
    assert player.fault == "wave"
    expected = np.zeros_like(audio)
    expected[:253, 0] = np.sin(2 * np.pi * 440 * np.arange(253) / 48000)
    check_audio(tmp_path / "fault.wav", audio, expected)
