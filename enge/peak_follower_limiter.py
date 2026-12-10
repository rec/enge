"""Independent-channel peak smoothing at twice the render rate."""

from math import exp, fma

import numpy as np
from ufor.audio_effects import FILTER_TAIL_THRESHOLD

from .rectifier import downsample, upsample


def coefficients(rate: int) -> tuple[np.float32, np.float32, np.float32]:
    period = np.float32(1 / (2 * rate))
    return (
        np.float32(exp(float(period * np.float32(-2)))),
        np.float32(exp(float(period * np.float32(-1250)))),
        np.float32(exp(float(period * np.float32(-2500)))),
    )


def process(
    states: list[list[float]],
    source: np.ndarray,
    poles: tuple[np.float32, np.float32, np.float32],
    ended: bool,
) -> tuple[np.ndarray, bool]:
    wet = np.empty_like(source)
    one = np.float32(1)
    for channel, memory in enumerate(states):
        even, odd = memory[24:26]
        memory[24:26] = upsample(float(source[channel]), memory)
        peak, envelope, gain = (np.float32(v) for v in memory[27:])
        limited = []
        for value in (even, odd):
            sample = np.float32(value)
            magnitude = abs(sample)
            peak = max(magnitude, _smooth(peak, magnitude, poles[0]))
            envelope = _smooth(envelope, peak, poles[1])
            gain = _smooth(gain, one / max(one, envelope), poles[2])
            limited.append(float(sample * gain))
        limited_even, limited_odd = limited
        wet[channel], memory[26] = (
            memory[26],
            downsample(limited_even, limited_odd, memory, 12),
        )
        memory[27:] = [float(peak), float(envelope), float(gain)]
    drained = (
        ended
        and all(abs(v) < FILTER_TAIL_THRESHOLD for row in states for v in row[:27])
        and np.all(np.abs(wet) < FILTER_TAIL_THRESHOLD)
    )
    return wet, bool(drained)


def _smooth(previous: np.float32, target: np.float32, pole: np.float32) -> np.float32:
    return np.float32(
        fma(float(target), float(np.float32(1) - pole), float(previous * pole))
    )


STATE_WIDTH = 30
