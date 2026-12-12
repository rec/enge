from pathlib import Path

import numpy as np
import pytest
from test_modular import note, render_voice
from test_synth import check_audio
from ufor import synth_trace
from ufor.events import ControlChange, PerformanceEvent, Release, Trigger
from ufor.modular import ModularScore
from ufor.samples.processing import ModalMode
from ufor.synth import SynthInstrumentScore

from enge import instruments, live, modal, noise, synth
from enge.modular import render_stream


def test_vector_preserves_phase_across_all_corners(tmp_path: Path) -> None:
    score = instruments.vector()
    events: list[PerformanceEvent] = [note()]
    time = np.arange(48000) / 48000
    expected = np.zeros_like(time)
    path = [(0, 0), (1, 0), (0, 1), (1, 1), (0.5, 0), (0.5, 0.5), (0, 0)]
    for i, (x, y) in enumerate(path):
        start = 5213 * (i + 1)
        for k, v in (("x", x), ("y", y)):
            events.append(
                ControlChange(
                    tick=start,
                    ordinal=len(events),
                    control=k,
                    scope="part",
                    part="main",
                    value=v,
                )
            )
    for i, (x, y) in enumerate([(0.5, 0.5), *path]):
        section = slice(i * 5213, None)
        expected[section] = sum(
            g * np.sin(2 * np.pi * 440 * k * time[section])
            for k, g in enumerate(
                ((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y), 1
            )
        )
    output = render_voice(score, events, 18003)
    check_audio(tmp_path / "vector.wav", output, np.column_stack([expected, expected]))


def test_measured_strike_is_playable_without_recording(tmp_path: Path) -> None:
    time = np.arange(48000) / 48000
    strike = sum(
        g * np.sin(2 * np.pi * f * time) * 0.001 ** (time / d)
        for f, g, d in ((220, 0.6, 1.8), (610, 0.3, 1.2))
    )
    modes = modal.fit_modes(strike)
    definition = instruments.struck(modes)
    score = SynthInstrumentScore.model_validate_json(definition.model_dump_json())
    events: list[PerformanceEvent] = [
        Trigger(tick=0, ordinal=0, part="main", trigger_id="a", key=81),
        Release(tick=48, ordinal=1, part="main", trigger_id="a"),
    ]
    actions = list(synth_trace.prepare(score.body, events, seed=13).actions)
    prepared = noise.prepare(score)
    expected = noise.OfflineNoise(prepared).advance(actions, 0, 48000)
    fitted = modal.fit_modes(expected[48:, 0])
    assert len(fitted) == 2
    for m, f, d in zip(
        sorted(fitted, key=lambda m: m.frequency_hz),
        [440, 1220],
        [1.8, 1.2],
        strict=True,
    ):
        assert m.frequency_hz == pytest.approx(f, abs=0.1)
        assert m.decay_seconds == pytest.approx(d, rel=0.01)
    check_audio(
        tmp_path / "strike.wav",
        noise.OfflineNoise(prepared, "native").advance(actions, 0, 48000),
        expected,
    )
    player = live.NativeLiveEngine(
        {"body": noise.PersistentNoise(prepared, voices=2)}, 512
    )
    output = np.empty_like(expected)
    for start in range(0, 48000, 491):
        end = min(start + 491, 48000)
        player.advance_into(
            {"body": actions if start == 0 else []}, [], start, end, output[start:end]
        )
    player.close()
    check_audio(tmp_path / "strike-live.wav", output, expected)
    with pytest.raises(ValueError, match="No decaying"):
        instruments.struck(modal.fit_modes(np.zeros_like(time)))


def test_phase_distortion_has_a_sine_at_zero_depth(tmp_path: Path) -> None:
    score = instruments.phase_distortion()
    change = ControlChange(
        tick=12000, ordinal=1, control="depth", value=0, scope="part", part="main"
    )
    output = render_voice(score, [note(), change], 12001)
    phase = (440 * np.arange(48000) % 48000) / 48000
    warped = np.interp(phase, [0, 0.23, 1], [0, 0.5, 1])
    warped[12000:] = phase[12000:]
    check_audio(
        tmp_path / "phase.wav",
        output,
        np.column_stack([np.sin(2 * np.pi * warped)] * 2),
    )


@pytest.mark.parametrize("free", [True, False])
def test_breakpoint_timing_and_replay(tmp_path: Path, free: bool) -> None:
    score = instruments.stochastic(free=free, gaussian=free, points=8 if free else 2)
    output = render_voice(score, [note(hz=240)], 13641)
    assert np.isfinite(output).all()
    assert np.max(np.abs(output)) <= 1.0000001
    assert not np.array_equal(output[:200], output[200:400])
    if free:
        assert np.any(output[::200, 0] > -0.9)
    else:
        np.testing.assert_allclose(output[::200, 0], -1, atol=1e-10)
    one = render_voice(score, [note(hz=240)], 19999)
    check_audio(tmp_path / "breakpoints.wav", output, one)


def test_stochastic_notes_keep_separate_clocks(tmp_path: Path) -> None:
    score = instruments.stochastic(points=4, free=True)
    events: list[PerformanceEvent] = [note(hz=240), note(1800, "second", 360)]
    actions = list(synth.prepare_trace(score, events, seed=12).actions)
    prepared = synth.prepare(score)
    chord = render_voice(score, events, 7131)
    expected = np.zeros_like(chord)
    for action in actions:
        expected += synth.OfflineSynth(prepared, "native").advance([action], 0, 48000)
    check_audio(tmp_path / "independent.wav", chord, expected)


def test_fixed_breakpoints_repeat_a_triangle(tmp_path: Path) -> None:
    score = instruments.patch(
        "triangle",
        "Triangle",
        [dict(name="cycle", kind="stochastic", frequency_hz=240)],
        "cycle",
    )
    audio = render_voice(score, [note()], 173)
    triangle = 1 - 4 * np.abs(np.arange(48000) % 200 / 200 - 0.5)
    check_audio(tmp_path / "fixed.wav", audio, np.column_stack([triangle] * 2))


def test_embedded_vector_sources_keep_their_cursors(tmp_path: Path) -> None:
    cycles = [[0.0, 1.0, 0.0, -1.0], [1.0, 0.0, -1.0, 0.0]]
    samples = np.sin(np.arange(3000) * np.pi / 50).tolist()
    score = instruments.vector(cycles, samples, 480)
    copy = SynthInstrumentScore.model_validate_json(score.model_dump_json())
    events: list[PerformanceEvent] = [
        note(hz=480),
        ControlChange(
            tick=1000, ordinal=1, control="x", value=0, scope="part", part="main"
        ),
        ControlChange(
            tick=12000, ordinal=2, control="y", value=1, scope="part", part="main"
        ),
    ]
    result = render_voice(copy, events, 3209)
    assert np.max(np.abs(result[24000:])) > 0.1
    check_audio(tmp_path / "embedded.wav", result, render_voice(score, events, 12501))


def test_bend_moves_one_ringing_mode_without_a_second_attack(tmp_path: Path) -> None:
    score = instruments.struck(
        [ModalMode(frequency_hz=220, gain=0.25, decay_seconds=5)]
    )
    events: list[PerformanceEvent] = [
        Trigger(tick=0, ordinal=0, part="main", trigger_id="a", key=69),
        Trigger(tick=0, ordinal=1, part="main", trigger_id="b", key=81),
        ControlChange(
            tick=24000,
            ordinal=2,
            part="main",
            scope="trigger",
            trigger_id="a",
            control="bend",
            value=1,
        ),
    ]
    actions = list(synth_trace.prepare(score.body, events, seed=13).actions)
    prepared = noise.prepare(score)
    expected = noise.OfflineNoise(prepared).advance(actions, 0, 48000)
    before, after = (
        np.abs(np.fft.rfft(x * np.hanning(len(x)), 48000))
        for x in np.split(expected[:, 0], 2)
    )
    assert before[220] > 100 * before[247]
    assert after[247] > 100 * after[220]
    assert after[440] / before[440] == pytest.approx(0.001**0.1, rel=0.01)
    check_audio(
        tmp_path / "bend.wav",
        noise.OfflineNoise(prepared, "native").advance(actions, 0, 48000),
        expected,
    )


def test_audio_rate_phase_modulation_and_invalid_breakpoint(tmp_path: Path) -> None:
    definition = ModularScore.model_validate(
        {
            "name": "sweep",
            "title": "Phase sweep",
            "body": {
                "inputs": ["point"],
                "end_frame": 48000,
                "modules": [
                    dict(name="point", kind="audio_input", port="point"),
                    dict(
                        name="osc",
                        kind="phase_distortion",
                        frequency_hz=440,
                        breakpoint="point",
                        resonance=2.5,
                    ),
                ],
                "outputs": {"out": "osc"},
            },
        }
    )
    time = np.arange(48000)
    point = 0.5 + 0.4 * np.sin(2 * np.pi * 330 * time / 48000)
    phase = 440 * time % 48000 / 48000
    angle = np.pi * np.where(
        phase < point, phase / point, 1 + (phase - point) / (1 - point)
    )
    expected = (np.sin(2 * angle) + np.sin(3 * angle)) / 2
    for backend in ("numpy", "native"):
        actual = render_stream(definition, 48000, {"point": point}, backend=backend)[
            "out"
        ]
        check_audio(
            tmp_path / f"sweep-{backend}.wav", actual[:, None], expected[:, None]
        )
        with pytest.raises(ValueError, match="osc"):
            render_stream(
                definition, 48000, {"point": np.zeros(48000)}, backend=backend
            )


@pytest.mark.parametrize("point", [0.05, 0.23, 0.95])
def test_high_note_phase_distortion_against_band_limited_cycle(
    tmp_path: Path, point: float
) -> None:
    # Choose a whole number of samples per cycle so folded harmonics
    # remain distinct from leakage at the edge of an analysis window.
    reference_phase = np.arange(65536) / 65536
    distorted = np.sin(
        2 * np.pi * np.interp(reference_phase, [0, point, 1], [0, 0.5, 1])
    )
    spectrum = np.fft.rfft(distorted, norm="forward")
    for hz in (240, 4800):
        size = 48000 // hz
        ideal = np.fft.irfft(spectrum[: size // 2], n=size, norm="forward")
        expected = np.tile(ideal, hz)
        score = instruments.patch(
            "phase",
            "Phase",
            [
                dict(
                    name="osc",
                    kind="phase_distortion",
                    frequency_hz=hz,
                    breakpoint=point,
                )
            ],
            "osc",
        )
        actual = render_voice(score, [note(hz=hz)], 317)
        error = np.linalg.norm(actual[:, 0] - expected) / np.linalg.norm(expected)
        print(f"{hz} Hz, breakpoint {point}, alias level {20 * np.log10(error):.2f} dB")
        assert error < (0.01 if hz == 240 else 0.5)
        phase = np.arange(48000) % size / size
        waveform = np.sin(2 * np.pi * np.interp(phase, [0, point, 1], [0, 0.5, 1]))
        check_audio(
            tmp_path / f"alias-{hz}.wav", actual, np.column_stack([waveform] * 2)
        )
