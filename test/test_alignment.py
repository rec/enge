from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_synth import check_audio

from enge.alignment import ClockMap, estimate_alignment, track_alignment
from enge.restoration import Span, recover_mono


@pytest.mark.parametrize("groove", ["sum", "difference"])
def test_recover_mono_from_alternating_wall_damage(
    tmp_path: Path, groove: Literal["sum", "difference"]
) -> None:
    clean = np.random.default_rng(42).normal(0, 0.1, 48000)
    other = np.roll(clean, 11) * (0.4 if groove == "sum" else -0.4)
    audio = np.column_stack([clean, other])
    audio[21000:21600, 0] = 0.8
    audio[31000:32000, 1] = -0.7
    audio.setflags(write=False)
    alignment = estimate_alignment(audio[:, 0], audio[:, 1])
    assert alignment.delay_frames == 11
    assert alignment.gain == pytest.approx(2.5)
    damage = [
        Span(channel=0, start=21000, stop=21600),
        Span(channel=1, start=31000, stop=32000),
    ]
    recovered = recover_mono(
        audio, alignment, confirmed_mono=True, groove=groove, damage=damage
    )
    check_audio(tmp_path / f"{groove}.wav", recovered, clean[:, None])
    with pytest.raises(ValueError, match="Confirm"):
        recover_mono(audio, alignment, confirmed_mono=False, groove=groove)
    with pytest.raises(ValueError, match="polarity"):
        recover_mono(
            audio,
            alignment,
            confirmed_mono=True,
            groove="sum" if groove == "difference" else "difference",
        )


def test_fractional_advance_and_ambiguous_audio(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    spectrum = np.fft.rfft(rng.normal(0, 0.1, 48128))
    spectrum[12000:] = 0
    clean = np.fft.irfft(spectrum)
    other = np.fft.irfft(
        spectrum * np.exp(2j * np.pi * np.fft.rfftfreq(len(clean)) * 4.375)
    )
    match = estimate_alignment(clean, other)
    assert match.delay_frames == pytest.approx(-4.375, abs=0.002)
    result = match.align(other)
    assert np.std(result[64:-64] - clean[64:-64]) < 0.001 * np.std(clean)
    check_audio(
        tmp_path / "fractional.wav",
        result[64:-64, None],
        clean[64:-64, None],
        atol=0.0002,
    )
    repeated = np.tile(clean[:40], 1200)
    for pair in (
        (clean, np.zeros_like(clean)),
        (repeated, repeated),
        (clean, rng.normal(size=len(clean))),
    ):
        with pytest.raises(ValueError, match="unambiguous"):
            estimate_alignment(*pair)


def test_clock_drift_and_discontinuity(tmp_path: Path) -> None:
    frequencies = np.random.default_rng(42).uniform(0.01, 1.4, 48)

    def signal(frames: np.ndarray) -> np.ndarray:
        return np.sin(frames[:, None] * frequencies).sum(axis=1) * 0.02

    frames = np.arange(54000)
    clean = signal(frames)
    other = -0.5 * signal((frames - 5) / 1.00004)
    other[:4096] = 0
    track = track_alignment(clean, other, intervals=[(0, 16384), (20000, 50000)])
    assert track.windows[0].match is None
    assert track.windows[4].start == 20000
    match = track.windows[1].match
    assert match and match.delay_seconds == pytest.approx(5.246 / 48000, abs=1e-6)
    mapping = ClockMap.model_validate_json(track.fit().model_dump_json())
    assert mapping.offset == pytest.approx(5, abs=0.01)
    assert mapping.rate_ratio == pytest.approx(1.00004, abs=5e-7)
    assert mapping.scale == pytest.approx(-2, abs=0.01)
    aligned = mapping.align(other)
    assert np.std((clean - aligned)[4200:-64]) < 0.001
    check_audio(
        tmp_path / "clock.wav",
        aligned[4200:-64, None],
        clean[4200:-64, None],
        atol=0.005,
    )
    other[25000:] = np.roll(other[25000:], 8)
    with pytest.raises(ValueError, match="steady drift"):
        track_alignment(clean, other).fit()
