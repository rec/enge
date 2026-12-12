from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_synth import check_audio

from enge.alignment import estimate_alignment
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
