from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_modular import instrument, note, render_voice, stream_score
from test_rubberband import write_wav
from test_synth import check_audio
from ufor.events import ControlChange, Release
from ufor.modular import ModularScore
from ufor.synth import SynthInstrumentScore

from enge.modular import render_stream
from enge.spectral_voice import analyze, scanned_instrument, spectral_instrument


def test_frozen_half_bin_keeps_pitch_level_and_overlap(tmp_path: Path) -> None:
    # Multiplication by the sine window puts this tone in exactly two bins.
    hz = 20.5 * 48000 / 1024
    phase = 2 * np.pi * hz / 48000
    source = 0.25 * np.sin(phase * np.arange(1280))
    score = SynthInstrumentScore.model_validate_json(
        spectral_instrument(source, hz).model_dump_json()
    )
    audio = render_voice(score, [note(hz=hz)], 12517)
    window = np.sin(np.pi * np.arange(1024) / 1024)
    attack = np.zeros(48000)
    for i in range(0, 48000, 256):
        attack[i : i + 1024] += window[: min(1024, 48000 - i)] ** 2 / 2
    tone = 0.25 * np.sin(phase * (256 + np.arange(48000)))
    check_audio(tmp_path / "held.wav", audio, np.column_stack([tone * attack] * 2))
    octave = render_voice(score, [note(hz=2 * hz)], 311)
    write_wav(tmp_path / "octave.wav", octave)
    peaks = np.abs(np.fft.rfft(octave[1024 : 1024 + 40960, 0]))
    assert peaks.argmax() == 41 * 40
    assert peaks.max() > 1000


def test_move_then_morph_to_silence_and_release(tmp_path: Path) -> None:
    time = np.arange(1280) * (2 * np.pi / 1024)
    source = np.concatenate([0.25 * np.sin(8.5 * time), 0.25 * np.sin(16.5 * time)])
    score = spectral_instrument(source, 440, morph=np.zeros_like(source))
    audio = render_voice(
        score,
        [
            note(),
            ControlChange(
                tick=10001,
                ordinal=1,
                control="position",
                scope="part",
                part="main",
                value=1,
            ),
            ControlChange(
                tick=20002,
                ordinal=2,
                control="morph",
                scope="part",
                part="main",
                value=1,
            ),
            ControlChange(
                tick=30003,
                ordinal=3,
                control="morph",
                scope="part",
                part="main",
                value=0,
            ),
            Release(tick=39000, ordinal=4, part="main", trigger_id="a"),
        ],
        40359,
    )
    write_wav(tmp_path / "morph.wav", audio)
    assert np.abs(np.fft.rfft(audio[1024:9216, 0])).argmax() == 68
    assert np.abs(np.fft.rfft(audio[11500:19692, 0])).argmax() == 132
    assert not audio[22000:30003].any()
    assert audio[40000:43000].any()
    assert not audio[43800:].any()


def test_analysis_requires_adjacent_windows() -> None:
    with pytest.raises(ValueError, match="two overlapping"):
        analyze(np.zeros(1279))


def test_frozen_phase_repeats_the_last_window_of_a_longer_recording(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    recording = np.sin(np.arange(2048) * 2 * np.pi * 15.5 / 1024)
    score = stream_score(
        [
            dict(
                name="hold",
                kind="spectral",
                source_rate=48000,
                reference_hz=220,
                frequency_hz=220,
                frames=analyze(np.zeros(1280)),
                morph_frames=analyze(recording),
                morph=1,
                position=1,
                phase_speed=0,
            )
        ],
        {"out": "hold"},
    )
    audio = render_stream(score, 48000, {}, backend=backend, block_size=411)["out"]
    window = np.sin(np.pi * np.arange(1024) / 1024)
    expected = np.zeros(48000)
    grain = recording[-1024:] * window**2 / 2
    for i in range(0, 48000, 256):
        expected[i : i + 1024] += grain[: 48000 - i]
    check_audio(tmp_path / "static.wav", audio[:, None], expected[:, None])


@pytest.mark.parametrize("hz", [120, 240])
def test_stationary_scan_follows_the_custom_path(tmp_path: Path, hz: int) -> None:
    score = instrument(
        [
            {
                "name": "ring",
                "kind": "scanned",
                "frequency_hz": hz,
                "shape": [1, -1, 0],
                "path": [2, 0, 2, 1],
                "tension": 0,
            }
        ],
        "ring",
    )
    audio = render_voice(score, [note()], 29123)
    expected = np.zeros_like(audio)
    expected[:, 0] = np.interp(
        np.arange(48000) * hz % 48000 / 12000, np.arange(5), [0, 1, 0, -1, 0]
    )
    check_audio(tmp_path / "triangle.wav", audio, expected)


def test_ring_keeps_its_own_clock_and_damps(tmp_path: Path) -> None:
    score = scanned_instrument()
    slow = render_voice(score, [note(hz=200)], 5279)
    fast = render_voice(score, [note(hz=400)], 5320)
    # Both scans pass the first mass on every model tick.
    np.testing.assert_array_equal(slow[::240], fast[::240])
    for name, audio in (("slow", slow), ("fast", fast)):
        write_wav(tmp_path / f"{name}.wav", audio)
        assert np.max(np.abs(audio[:240])) == 0.75
        assert np.max(np.abs(audio[-240:])) < 0.05


def test_strike_at_extreme_mass_and_tension_changes(tmp_path: Path) -> None:
    score = ModularScore.model_validate(
        {
            "name": "ring",
            "title": "Strike a stationary ring",
            "body": {
                "inputs": ["hit", "mass", "tension"],
                "end_frame": 48000,
                "modules": [
                    *(
                        dict(name=n, kind="audio_input", port=n)
                        for n in ("hit", "mass", "tension")
                    ),
                    dict(
                        name="ring",
                        kind="scanned",
                        frequency_hz=250,
                        shape=[0.0] * 16,
                        mass="mass",
                        tension="tension",
                        input="hit",
                        damping=0,
                    ),
                ],
                "outputs": {"audio": "ring"},
            },
        }
    )
    alternate = np.arange(48000) // 240 % 2
    strike = np.zeros(48000)
    strike[31] = 1
    inputs = {
        "hit": strike,
        "mass": 4 - 3.75 * alternate,
        "tension": alternate.astype(float),
    }
    audio = render_stream(score, 48000, inputs, backend="native", block_size=373)[
        "audio"
    ]
    expected = render_stream(score, 48000, inputs, backend="numpy")["audio"]
    check_audio(tmp_path / "strike.wav", audio[:, None], expected[:, None])
    assert not audio[:240].any()
    assert 0.1 < np.max(np.abs(audio)) <= 1
    inputs["mass"][301] = 0
    with pytest.raises(ValueError, match="ring"):
        render_stream(score, 48000, inputs)
