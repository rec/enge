from pathlib import Path

import numpy as np
from test_synth import check_audio

from enge.restoration import Span, find_losses, repair_losses


def test_rebuild_clipped_peaks_and_review_missing_audio(tmp_path: Path) -> None:
    frames = np.arange(48000)
    clean = np.column_stack(
        [
            0.1 * np.cos(2 * np.pi * frames / 100),
            np.random.default_rng(42).normal(0, 0.1, len(frames)),
        ]
    )
    for center, sign in ((5000, 1), (10000, -1)):
        clean[center - 16 : center + 17, 0] = sign * (
            1.2 - 0.004 * np.arange(-16, 17) ** 2
        )
    damaged = np.clip(clean, -1, 1)
    damaged[20000:20008, 0] = 0
    damaged[32000:35000, 1] = 0
    damaged.setflags(write=False)
    losses = find_losses(damaged)
    assert losses.clipping == [
        Span(channel=0, start=c - 7, stop=c + 8) for c in (5000, 10000)
    ]
    gap = Span(channel=1, start=32000, stop=35000)
    assert losses.dropouts == [Span(channel=0, start=20000, stop=20008), gap]
    without_gap = clean.copy()
    without_gap[gap.start : gap.stop, 1] = 0
    for donor in (None, np.roll(clean, 1, axis=0), without_gap):
        repaired, review = repair_losses(damaged, losses, aligned=donor)
        assert review == [gap]
        np.testing.assert_allclose(repaired, without_gap, atol=1e-10)
    repaired, review = repair_losses(damaged, losses, aligned=clean)
    assert not review
    check_audio(tmp_path / "restored.wav", repaired, clean)


def test_long_flat_peak_requires_an_unclipped_alternate(tmp_path: Path) -> None:
    clean = np.random.default_rng(42).normal(0, 0.1, (48000, 1))
    clean[12000:12101, 0] = 0.9 + np.hanning(101) * 0.1
    damaged = np.minimum(clean, 0.8)
    losses = find_losses(damaged, minimum_peak=0.75)
    assert losses.clipping == [Span(channel=0, start=12000, stop=12101)]
    _, review = repair_losses(damaged, losses, aligned=np.minimum(clean, 0.85))
    assert review == losses.clipping
    repaired, review = repair_losses(damaged, losses, aligned=clean)
    assert not review
    check_audio(tmp_path / "long-peak.wav", repaired, clean)
