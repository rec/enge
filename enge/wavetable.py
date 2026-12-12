"""Prepare single cycles from recorded audio for phase-coherent scanning."""

from collections.abc import Sequence

import numpy as np

from . import _native


def prepare(cycles: Sequence[np.ndarray]) -> _native.Wavetable:
    """Build octave tables for authored cycles without realigning their phases."""
    data = np.stack(cycles)
    points = 2048
    spectrum = np.fft.rfft(data, norm="forward")
    # Splitting a real Nyquist bin into positive and negative frequencies
    # preserves its level when a short cycle is interpolated.
    if data.shape[1] % 2 == 0:
        spectrum[:, -1] *= 0.5
    highest = min(data.shape[1] // 2, points // 2 - 1)
    levels = 1 + (highest - 1).bit_length()
    tables = np.empty((len(cycles), levels, points))
    for level in range(levels):
        limit = min(1 << level, points // 2 - 1)
        tables[:, level] = np.fft.irfft(
            spectrum[:, : limit + 1], n=points, norm="forward"
        )
    return _native.Wavetable(tables)


def extract_cycles(
    recording: np.ndarray,
    starts: Sequence[int],
    pitch_hz: Sequence[float],
    sample_rate: int = 48000,
) -> np.ndarray:
    """Sample one local period at each chosen frame of a mono note.

    Give one pitch estimate per frame. Fractional periods use interpolation
    in the recording so the last point never duplicates the next cycle's start.
    """
    if recording.ndim != 1 or sample_rate <= 0:
        raise ValueError("Expected mono recording and positive sample rate")
    cycles = []
    for start, hz in zip(starts, pitch_hz, strict=True):
        if not 0 < hz <= sample_rate / 3 or not 0 <= start < len(recording):
            raise ValueError("Invalid pitch or cycle start")
        period = sample_rate / hz
        if period > len(recording) - start:
            raise ValueError("Recording ends before the cycle is complete")
        positions = np.linspace(0, period, int(period), endpoint=False)
        source = recording[start : start + int(np.ceil(period))]
        cycles.append(np.interp(positions, np.arange(len(source)), source))
    return align_cycles(cycles)


def align_cycles(cycles: Sequence[np.ndarray], points: int = 2048) -> np.ndarray:
    """Resample mono cycles to a common length and align consecutive waveforms.

    Preserve relative levels. Exclude DC and the ambiguous even-length
    Nyquist bin. Rows are ordered by scan position.
    """
    if len(cycles) == 0 or points < 3:
        raise ValueError("Expected cycles and at least three output points")
    result = np.empty((len(cycles), points))
    bins = np.arange((points - 1) // 2 + 1)
    previous = None
    for i, cycle in enumerate(cycles):
        spectrum = _harmonics(cycle, points)
        if previous is not None:
            correlation = np.fft.irfft(previous * spectrum.conj(), n=points)
            peak = int(np.argmax(correlation))
            left = correlation[peak - 1]
            right = correlation[(peak + 1) % points]
            curvature = 2 * correlation[peak] - left - right
            shift = peak + (0.5 * (right - left) / curvature if curvature > 0 else 0)
            spectrum *= np.exp(-2j * np.pi * bins * shift / points)
        result[i] = np.fft.irfft(spectrum, n=points, norm="forward")
        if np.any(spectrum):
            previous = spectrum
    return result


def preview(
    cycle: np.ndarray, period_frames: int = 200, frames: int = 48000
) -> np.ndarray:
    """Audition the loop seam at sample_rate / period_frames Hz without aliasing."""
    if period_frames < 3 or frames < 1:
        raise ValueError(
            "Expected a positive duration and at least three frames per period"
        )
    spectrum = _harmonics(cycle, period_frames)
    period = np.fft.irfft(spectrum, n=period_frames, norm="forward")
    return np.resize(period, frames)


def _harmonics(cycle: np.ndarray, points: int) -> np.ndarray:
    if cycle.ndim != 1 or len(cycle) < 3 or not np.isfinite(cycle).all():
        raise ValueError("Expected at least three finite mono samples per cycle")
    spectrum = np.zeros((points - 1) // 2 + 1, dtype=np.complex128)
    count = min((len(cycle) - 1) // 2 + 1, len(spectrum))
    spectrum[1:count] = np.fft.rfft(cycle, norm="forward")[1:count]
    return spectrum
