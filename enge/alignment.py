"""Measure delay between recordings without changing either source."""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .tape import resample_transfer


class Alignment(BaseModel, frozen=True):
    """Positive delay means the second signal arrives later than the reference."""

    delay_frames: float
    gain: float = Field(gt=0)
    inverted: bool

    model_config = ConfigDict(allow_inf_nan=False)

    @property
    def delay_seconds(self) -> float:
        """Time offset at 48 kHz."""
        return self.delay_frames / 48000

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


class DelayWindow(BaseModel, frozen=True):
    """A missing match marks ambiguous or silent audio."""

    start: int
    stop: int
    match: Alignment | None


class ClockMap(BaseModel, frozen=True):
    """Other frame = offset + reference frame times rate ratio."""

    offset: float
    rate_ratio: float = Field(gt=0)
    scale: float
    reference_frames: int = Field(gt=0)
    other_frames: int = Field(gt=0)

    model_config = ConfigDict(allow_inf_nan=False)

    def align(self, other: np.ndarray, *, timing_only: bool = False) -> np.ndarray:
        """Read a matched copy on the reference timeline, zero-padding the source."""
        if other.shape != (self.other_frames,) or not np.isfinite(other).all():
            raise ValueError("Provide the complete other mono recording")
        targets = np.array([0, self.reference_frames])
        positions = self.offset + targets * self.rate_ratio
        result = resample_transfer(other[:, None], targets, positions)[:, 0]
        if not timing_only:
            result *= self.scale
        return result


class DelayTrack(BaseModel, frozen=True):
    reference_frames: int
    other_frames: int
    windows: list[DelayWindow]

    def fit(self) -> ClockMap:
        """Require three or more matches consistent to a quarter frame."""
        matches = [w for w in self.windows if w.match is not None]
        values = [w.match for w in matches if w.match is not None]
        if len(values) < 3 or len({m.inverted for m in values}) != 1:
            raise ValueError("Need three matches with consistent polarity")
        times = np.array([(w.start + w.stop - 1) / 2 for w in matches])
        delays = np.array([m.delay_frames for m in values])
        slope, offset = np.polyfit(times, delays, 1)
        if np.max(np.abs(delays - offset - slope * times)) > 0.25:
            raise ValueError("Delay changes do not fit steady drift")
        gain = float(np.median([m.gain for m in values]))
        return ClockMap(
            offset=offset,
            rate_ratio=1 + slope,
            scale=-gain if values[0].inverted else gain,
            reference_frames=self.reference_frames,
            other_frames=self.other_frames,
        )


def track_alignment(
    reference: np.ndarray,
    other: np.ndarray,
    *,
    intervals: list[tuple[int, int]] | None = None,
    maximum_delay_frames: int = 96,
) -> DelayTrack:
    """Measure successive windows within ordered, non-overlapping trusted intervals."""
    if reference.ndim != 1 or other.ndim != 1 or maximum_delay_frames < 1:
        raise ValueError("Provide mono recordings and a positive delay range")
    stop = min(len(reference), len(other))
    minimum = max(1024, 4 * maximum_delay_frames)
    size = max(4096, minimum)
    windows = []
    previous = 0
    for first, last in [(0, stop)] if intervals is None else intervals:
        if not previous <= first < last <= stop or last - first < minimum:
            raise ValueError(f"Select ordered intervals of at least {minimum} frames")
        previous = last
        for start in range(first, last - minimum + 1, size):
            end = min(start + size, last)
            match = _window(
                reference[start:end], other[start:end], maximum_delay_frames
            )
            windows.append(DelayWindow(start=start, stop=end, match=match))
    return DelayTrack(
        reference_frames=len(reference), other_frames=len(other), windows=windows
    )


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
        match = _window(
            reference[start : start + size],
            other[start : start + size],
            maximum_delay_frames,
        )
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


def _window(x: np.ndarray, y: np.ndarray, limit: int) -> Alignment | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite audio")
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
