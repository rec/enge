from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_synth import check_audio

from enge.hum import remove_hum


@pytest.mark.parametrize("mains", [50, 60])
def test_drifting_buzz_rejects_a_crossing_bass_note(
    tmp_path: Path, mains: Literal[50, 60]
) -> None:
    t = np.arange(144000) / 48000
    phase = 2 * np.pi * ((mains - 0.3) * t + 0.1 * t**2)
    hum = np.column_stack(
        [
            0.06 * np.cos(phase) + 0.025 * np.sin(2 * phase),
            -0.035 * np.sin(phase) + 0.016 * np.cos(3 * phase + 0.4),
        ]
    )
    bass = np.sin(2 * np.pi * (mains * t + 8 * (t - 1.6) ** 2))
    bass *= np.sin(np.pi * np.clip(t - 1.1, 0, 1)) ** 2
    clean = bass[:, None] * [0.35, -0.2]
    source = clean + hum
    source.setflags(write=False)
    restored = remove_hum(source, 12000, 40800, mains_hz=mains)
    error = restored - clean
    for window in (slice(0, 48000), slice(54000, 100000), slice(110000, None)):
        assert np.all(
            np.std(error[window], axis=0) < np.std(hum[window], axis=0) * 0.08
        )
    check_audio(tmp_path / f"bass-{mains}.wav", restored, clean, atol=0.01)


def test_hum_estimate_is_held_then_released_in_silence(tmp_path: Path) -> None:
    t = np.arange(144000) / 48000
    hum = 0.04 * np.cos(2 * np.pi * 60.2 * t)
    hum[96000:] = 0
    source = hum[:, None]
    restored = remove_hum(source, 24000, 60000, mains_hz=60, harmonics=1)
    np.testing.assert_array_equal(restored[96000:], 0)
    check_audio(
        tmp_path / "steady.wav", restored[:72000], np.zeros((72000, 1)), atol=0.0002
    )
    with pytest.raises(ValueError, match="No stable"):
        remove_hum(source, 100000, 140000, mains_hz=60)


def test_fundamental_relocks_after_a_louder_bass_note(tmp_path: Path) -> None:
    t = np.arange(144000) / 48000
    hum = 0.03 * np.cos(2 * np.pi * (50 * t + 0.08 * t**2))
    music = np.zeros_like(hum)
    music[48000:84000] = 0.4 * np.sin(2 * np.pi * 51 * t[48000:84000])
    result = remove_hum((music + hum)[:, None], 0, 36000, mains_hz=50, harmonics=1)
    assert np.std(result[50000:82000, 0] - music[50000:82000]) < 0.012
    check_audio(
        tmp_path / "relock.wav", result[-48000:], music[-48000:, None], atol=0.001
    )
