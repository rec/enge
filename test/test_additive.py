from pathlib import Path

import numpy as np
from test_filters import matrix_filter
from test_modular import note, render_voice
from test_synth import check_audio
from ufor.envelfo import Envelope
from ufor.events import ControlChange
from ufor.samples.processing import ResonantFilter

from enge import additive
from enge.additive import Tone
from enge.partials import Partial


def change(tick: int, control: str, value: float) -> ControlChange:
    return ControlChange(
        tick=tick, ordinal=tick, control=control, scope="part", part="main", value=value
    )


def test_drawbars_follow_the_played_note(tmp_path: Path) -> None:
    audio = render_voice(additive.drawbars(), [note(), change(12345, "two", 0)], 18711)
    angle = 2 * np.pi * 440 * np.arange(48000) / 48000
    tone = 0.5 * np.sin(angle) + 0.125 * np.sin(4 * angle)
    tone[:12345] += 0.25 * np.sin(2 * angle[:12345])
    check_audio(tmp_path / "drawbars.wav", audio, np.column_stack([tone] * 2))


def test_profile_keeps_the_analysis_phase_at_the_selected_frame(tmp_path: Path) -> None:
    partial = Partial(
        frequency_hz=330, positions=[0, 4800], magnitudes=[0.1, 0.5], phases=[0.0, 1.0]
    )
    score = additive.instrument(additive.profile([partial], 220, 2400))
    audio = render_voice(score, [note()], 413)
    tone = 0.3 * np.cos(2 * np.pi * 330 * (2400 + 2 * np.arange(48000)) / 48000 + 0.5)
    check_audio(tmp_path / "profile.wav", audio, np.column_stack([tone] * 2))


def test_morph_keeps_silent_partial_running_and_bends_without_reset(
    tmp_path: Path,
) -> None:
    score = additive.instrument(
        {
            1: Tone(ratio=1, gain=0.25, end_gain=0),
            2: Tone(ratio=2, gain=0, end_gain=0.5, end_ratio=2.1),
        }
    )
    audio = render_voice(
        score,
        [
            note(),
            change(11753, "morph", 1),
            change(25863, "even", 0),
            change(35001, "morph", 0),
        ],
        17379,
    )
    frame = np.arange(48000)
    angle = 2 * np.pi * 440 / 48000
    tone = 0.25 * np.sin(angle * frame)
    tone[11753:25863] = 0.5 * np.sin(
        angle * (11753 * 2 + 2.1 * (frame[11753:25863] - 11753))
    )
    tone[25863:35001] = 0
    check_audio(tmp_path / "morph.wav", audio, np.column_stack([tone] * 2))


def test_partial_envelopes_set_level_and_pitch(tmp_path: Path) -> None:
    level = Envelope.model_validate({"segments": [{"to": 0.5, "duration": 0}]})
    pitch = Envelope.model_validate({"segments": [{"to": 1, "duration": 0}]})
    score = additive.instrument(
        {1: Tone(ratio=1, gain=0.5, amplitude=level, pitch=pitch)}
    )
    audio = render_voice(score, [note()], 491)
    tone = 0.25 * np.sin(2 * np.pi * 440 * 2 ** (1 / 12) * np.arange(48000) / 48000)
    check_audio(tmp_path / "envelope.wav", audio, np.column_stack([tone] * 2))


def test_upper_partials_taper_out_before_nyquist(tmp_path: Path) -> None:
    score = additive.instrument(
        {1: Tone(ratio=19, gain=0.5), 2: Tone(ratio=21, gain=1)}
    )
    audio = render_voice(score, [note(hz=1200)], 516)
    tone = 0.25 * np.sin(2 * np.pi * 22800 * np.arange(48000) / 48000)
    check_audio(tmp_path / "taper.wav", audio, np.column_stack([tone] * 2))


def test_vowel_moves_resonances_while_harmonics_stay_in_tune(tmp_path: Path) -> None:
    audio = render_voice(
        additive.vowel(),
        [note(hz=200), change(16000, "vowel", 0.5), change(32000, "vowel", 1)],
        20118,
    )
    angle = 2 * np.pi * 200 * np.arange(48000) / 48000
    source = sum(
        (0.3 / i * np.sin(i * angle) for i in range(1, 17)), np.zeros_like(angle)
    )
    tone = np.zeros((48000, 1))
    for peaks, width, gain in [
        ([800, 300, 350], 90, 1),
        ([1200, 2300, 800], 120, 0.7),
        ([2500, 3000, 2400], 180, 0.45),
    ]:
        hz = np.repeat(peaks, 16000)
        params = np.column_stack([hz, hz / width])
        tone += gain * matrix_filter(
            [
                ResonantFilter(
                    name="peak",
                    response="bandpass",
                    cutoff_hz=peaks[0],
                    q=peaks[0] / width,
                )
            ],
            source[:, None],
            params[:, None, :],
        )
    check_audio(tmp_path / "vowel.wav", audio, np.column_stack([tone] * 2))
