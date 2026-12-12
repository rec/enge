"""Measure delay between recordings without changing either source."""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class Alignment(BaseModel, frozen=True):
    """Positive delay means the second signal arrives later than the reference."""

    delay_frames: float
    gain: float = Field(gt=0)
    inverted: bool

    model_config = ConfigDict(allow_inf_nan=False)

    def align(self, samples: np.ndarray, *, timing_only: bool = False) -> np.ndarray:
        """Align a mono copy. Use timing_only to retain stereo level and polarity."""
        if samples.ndim != 1 or not np.isfinite(samples).all():
            raise ValueError("Expected finite mono samples")
        offset = round(self.delay_frames)
        fraction = self.delay_frames - offset
        scale = -self.gain if self.inverted else self.gain
        if timing_only:
            scale = 1.0
        result = np.zeros(len(samples))
        if abs(offset) >= len(samples):
            return result
        if fraction:
            taps = np.arange(-32, 33) + fraction
            kernel = np.sinc(taps) * np.blackman(len(taps))
            samples = np.convolve(samples, kernel / kernel.sum())[32:-32]
        start = max(0, -offset)
        stop = min(len(samples), len(samples) - offset)
        result[start:stop] = samples[start + offset : stop + offset] * scale
        return result


def estimate_alignment(
    reference: np.ndarray, other: np.ndarray, *, maximum_delay_frames: int = 96
) -> Alignment:
    """Estimate a constant offset from independent windows of shared material.

    Pass corresponding mono selections. Reject ambiguous peaks, silence and
    inconsistent delay or polarity across the selection.
    """
    if reference.ndim != 1 or reference.shape != other.shape:
        raise ValueError("Expected two mono selections of equal length")
    if maximum_delay_frames < 1:
        raise ValueError("Expected a positive delay search range")
    minimum = max(1024, 4 * maximum_delay_frames)
    size = max(8192, minimum)
    if len(reference) < minimum:
        raise ValueError(f"Select at least {minimum} frames of shared material")
    matches = []
    for start in range(0, len(reference) - minimum + 1, size):
        x = np.asarray(reference[start : start + size], dtype=float)
        y = np.asarray(other[start : start + size], dtype=float)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Expected finite audio")
        match = _measure(x, y, maximum_delay_frames)
        if match is not None:
            matches.append(match)
    if not matches:
        raise ValueError("No unambiguous match in the selected material")
    delay = float(np.median([m.delay_frames for m in matches]))
    stable = [m for m in matches if abs(m.delay_frames - delay) < 0.25]
    if len(stable) * 2 <= len(matches) or len({m.inverted for m in stable}) != 1:
        raise ValueError("Inconsistent delay or polarity across the selection")
    return Alignment(
        delay_frames=delay,
        gain=float(np.median([m.gain for m in stable])),
        inverted=stable[0].inverted,
    )


def _measure(x: np.ndarray, y: np.ndarray, limit: int) -> Alignment | None:
    y = y - y.mean()
    center = x[limit:-limit]
    center = center - center.mean()
    energy = center @ center
    if energy == 0:
        return None
    # Each candidate compares the same portion of the reference.
    size = 1 << (len(y) - 1).bit_length()
    spectrum = np.fft.rfft(y, size) * np.fft.rfft(center, size).conj()
    dot = np.fft.irfft(spectrum, size)[: 2 * limit + 1]
    sums = np.cumsum(np.pad(y * y, (1, 0)))
    powers = sums[len(center) :] - sums[: -len(center)]
    levels = np.cumsum(np.pad(y, (1, 0)))
    powers -= (levels[len(center) :] - levels[: -len(center)]) ** 2 / len(center)
    score = np.zeros_like(dot)
    valid = powers > np.finfo(float).eps * sums[-1]
    score[valid] = np.abs(dot[valid]) / np.sqrt(energy * powers[valid])
    best = int(score.argmax())
    if score[best] < 0.6:
        return None
    maxima = np.flatnonzero(
        (score >= np.r_[-1, score[:-1]]) & (score > np.r_[score[1:], -1])
    )
    if np.any((np.abs(maxima - best) > 1) & (score[maxima] > 0.9 * score[best])):
        return None
    matched = y[best : best + len(center)]
    matched = matched - matched.mean()
    inverted = dot[best] < 0
    # With the integer lag removed the remaining phase slope fits in one turn.
    window = np.hanning(len(center))
    cross = np.fft.rfft(matched * window) * np.fft.rfft(center * window).conj()
    if inverted:
        cross = -cross
    omega = 2 * np.pi * np.fft.rfftfreq(len(center))
    weights = omega * np.abs(cross)
    denominator = weights @ omega
    if denominator == 0:
        return None
    fraction = -(weights @ np.angle(cross)) / denominator
    if abs(fraction) > 0.55 or abs(best - limit + fraction) > limit + 1e-8:
        return None
    if abs(fraction) < 1e-8:
        fraction = 0.0
    return Alignment(
        delay_frames=best - limit + fraction,
        gain=float(np.linalg.norm(center) / np.linalg.norm(matched)),
        inverted=bool(inverted),
    )
