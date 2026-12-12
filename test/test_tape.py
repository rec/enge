from pathlib import Path

import numpy as np
import pytest
from test_synth import check_audio

from enge.alignment import estimate_alignment
from enge.tape import SpeedCurve, measure_speed


def test_pilot_recovers_wow_and_flutter_on_both_channels(tmp_path: Path) -> None:
    t = np.arange(96000) / 48000
    warped = t.copy()
    speed = np.ones_like(t)
    for hz, depth in ((2, 0.006), (25, 0.002)):
        omega = 2 * np.pi * hz
        warped += depth * np.sin(omega * t) / omega
        speed += depth * np.cos(omega * t)
    pilot = np.cos(2 * np.pi * 3000 * warped)
    curve = measure_speed(pilot, 3000)
    midpoints = np.asarray(curve.source_frames[:-1]) + np.diff(curve.source_frames) // 2
    np.testing.assert_allclose(curve.speed_ratios, speed[midpoints], atol=0.0001)
    frequencies = np.array([440, 1450])
    transfer = 0.25 * np.sin(2 * np.pi * warped[:, None] * frequencies)
    transfer.setflags(write=False)
    restored = SpeedCurve.model_validate_json(curve.model_dump_json()).correct(transfer)
    clean = 0.25 * np.sin(2 * np.pi * t[:, None] * frequencies)
    assert restored.shape == clean.shape
    check_audio(tmp_path / "pilot.wav", restored[64:-64], clean[64:-64], atol=0.002)
    pilot[30000:32000] = 0
    with pytest.raises(ValueError, match="interrupted"):
        measure_speed(pilot, 3000)


def test_azimuth_preview_preserves_stereo_level_and_polarity(tmp_path: Path) -> None:
    left = np.random.default_rng(42).normal(0, 0.1, 48100)
    right = -0.5 * np.roll(left, 4)
    match = estimate_alignment(left, right)
    aligned = match.align(right, timing_only=True)
    assert np.std((left + aligned)[:-4]) < np.std(left + right)
    check_audio(tmp_path / "azimuth.wav", aligned[:-4, None], -0.5 * left[:-4, None])
