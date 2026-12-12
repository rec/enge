from pathlib import Path

import numpy as np
import pytest
from test_rubberband import dominant_frequency, write_wav
from test_synth import check_audio

from enge import noise, partials


def test_separate_and_retune_one_partial_without_losing_residual(
    tmp_path: Path,
) -> None:
    time = np.arange(48000) / 48000
    whine = 0.45 * np.cos(2 * np.pi * 315.7 * time + 0.7)
    bell = 0.2 * np.exp(-3 * time) * np.sin(2 * np.pi * 890 * time)
    background = 0.01 * noise.noise_samples(42, 0, len(time))[:, 0]
    original = whine + bell + background
    tracks, residual = partials.analyze(original)
    assert [t.frequency_hz for t in tracks] == pytest.approx([315.7, 890], abs=0.1)
    restored = partials.resynthesize(tracks, residual)
    check_audio(
        tmp_path / "restored.wav", restored[:, None], original[:, None], atol=1e-14
    )
    isolated = tracks[0].render(len(original))
    assert np.std(isolated - whine) < 0.001
    assert np.std(residual - background) < 0.004
    edited = partials.resynthesize(tracks, residual, pitches={0: 2})
    assert abs(dominant_frequency(edited) - 631.4) < 2
    write_wav(tmp_path / "retuned.wav", np.column_stack([isolated, edited, residual]))


def test_stretch_decay_without_shifting_its_pitch(
    tmp_path: Path, rubberband: object
) -> None:
    time = np.arange(48000) / 48000
    note = np.exp(-3 * time) * np.sin(2 * np.pi * 440 * time)
    tracks, residual = partials.analyze(note)
    stretched = partials.resynthesize(tracks, residual, ratio=1.5)
    assert len(stretched) == 72000
    assert dominant_frequency(stretched) == pytest.approx(440, abs=2)
    assert np.max(np.abs(stretched[36000:37000])) == pytest.approx(
        np.exp(-1.5), abs=0.01
    )
    write_wav(tmp_path / "decay.wav", stretched[:, None])
