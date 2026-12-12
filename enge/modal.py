"""Measure well-separated resonances in a mono recording of a single strike."""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class FittedMode(BaseModel, frozen=True):
    """Peak amplitude extrapolated to frame zero and time to decay by 60 dB."""

    frequency_hz: float = Field(gt=0)
    gain: float = Field(gt=0)
    decay_seconds: float = Field(gt=0)

    model_config = ConfigDict(allow_inf_nan=False)


def fit_modes(
    strike: np.ndarray, sample_rate: int = 48000, maximum_modes: int = 8
) -> list[FittedMode]:
    """Fit the strongest decaying modes, starting at the attack without pre-roll.

    Use at least 150 ms. Modes closer than three analysis bins may merge.
    Silence and sustained tones need not yield any modes.
    """
    signal = np.asarray(strike, dtype=np.float64)
    if sample_rate <= 0 or maximum_modes < 1:
        raise ValueError("Expected positive sample rate and mode count")
    if signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError("Expected a finite mono strike")
    size = min(sample_rate // 10, len(signal) // 3)
    if size < max(16, 0.05 * sample_rate):
        raise ValueError("Strike too short for modal analysis")
    hop = size // 2
    windows = np.lib.stride_tricks.sliding_window_view(signal, size)[::hop]
    # Suppress sidelobes of strong resonances below the peak selection floor.
    taper = np.blackman(size)
    spectrum = np.abs(np.fft.rfft(windows[0] * taper, n=4 * size))
    peaks = (
        np.flatnonzero(
            (spectrum[1:-1] > spectrum[:-2])
            & (spectrum[1:-1] >= spectrum[2:])
            & (spectrum[1:-1] > spectrum.max() * 0.01)
        )
        + 1
    )
    time = np.arange(size) / sample_rate
    modes = []
    for index in peaks[np.argsort(-spectrum[peaks])]:
        if index < 12 or index > 2 * size - 12:
            continue
        left, center, right = np.log(spectrum[index - 1 : index + 2])
        offset = 0.5 * (left - right) / (left - 2 * center + right)
        frequency = (index + offset) * sample_rate / (4 * size)
        if any(abs(m.frequency_hz - frequency) < 3 * sample_rate / size for m in modes):
            continue
        # Equal windows shift the amplitude intercept but preserve the decay slope.
        kernel = taper * np.exp(-2j * np.pi * frequency * time)
        amplitudes = np.hypot(windows @ kernel.real, windows @ kernel.imag)
        stop = np.flatnonzero(amplitudes <= amplitudes[0] * 0.01)
        usable = int(stop[0]) if stop.size else len(windows)
        if usable < 3:
            continue
        starts = np.arange(usable) * hop / sample_rate
        levels = np.log(amplitudes[:usable])
        slope, intercept = np.polyfit(starts, levels, 1)
        if slope * starts[-1] > -0.1 or np.std(levels - slope * starts) > 0.25:
            continue
        gain = 2 * np.exp(intercept) / np.dot(taper, np.exp(slope * time))
        modes.append(
            FittedMode(
                frequency_hz=frequency, gain=gain, decay_seconds=-np.log(1000) / slope
            )
        )
        if len(modes) == maximum_modes:
            break
    return modes
