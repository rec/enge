from pathlib import Path

import numpy as np
import pytest
from test_synth import check_audio

from enge import wavetable


def test_vowel_scan_preserves_level_and_aligns_different_periods(
    tmp_path: Path,
) -> None:
    first = 2 * np.pi * np.arange(200) / 200
    last = 2 * np.pi * np.arange(160) / 160 + 1.37
    sound = np.concatenate(
        [
            0.6 * np.sin(first) + 0.1 * np.sin(3 * first),
            0.35 * np.sin(last) + 0.3 * np.sin(3 * last),
        ]
    )
    cycles = wavetable.extract_cycles(sound, [0, 200], [240, 300])
    middle = np.mean(cycles, axis=0)
    phase = 2 * np.pi * (np.arange(48000) % 200) / 200
    expected = 0.475 * np.sin(phase) + 0.2 * np.sin(3 * phase)
    check_audio(
        tmp_path / "vowel.wav",
        wavetable.preview(middle)[:, None],
        expected[:, None],
        atol=1e-8,
    )
    with pytest.raises(ValueError, match="complete"):
        wavetable.extract_cycles(sound, [202], [300])


def test_seam_preview_omits_harmonics_at_and_above_nyquist(tmp_path: Path) -> None:
    phase = 2 * np.pi * np.arange(101) / 101
    cycle = (
        0.3 + 0.4 * np.sin(phase) + 0.1 * np.cos(8 * phase) + 0.2 * np.sin(9 * phase)
    )
    actual = wavetable.preview(cycle, period_frames=16)
    expected = 0.4 * np.sin(2 * np.pi * (np.arange(48000) % 16) / 16)
    check_audio(tmp_path / "seam.wav", actual[:, None], expected[:, None])
