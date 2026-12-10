"""A shared stereo return from chromatically tuned quadrature resonators."""

from math import fma, sqrt

import numpy as np
from ufor.audio_effects import FILTER_TAIL_THRESHOLD


def process(
    states: list[list[float]],
    source: np.ndarray,
    settings: np.ndarray,
    wet: float,
    ended: bool,
) -> tuple[np.ndarray, bool]:
    if not states:
        return source, ended
    left, right = (np.float32(v) for v in source)
    excitation = _fused(right, _HALF_POWER, left * _HALF_POWER)
    total = np.float32(0)
    for coefficients, memory in zip(settings, states, strict=True):
        sine, cosine, band_gain, scale, first, second, feedback = coefficients
        real, imaginary, previous, earlier = (np.float32(v) for v in memory)
        next_real = feedback * _fused(cosine, real, sine * imaginary)
        band_sum = _fused(second, earlier, first * previous)
        band = _fused(-scale, band_sum, excitation)
        rotated = _fused(cosine, imaginary, -(sine * real))
        next_imaginary = _fused(band_gain, band, _fused(-band_gain, earlier, rotated))
        memory[:] = [
            float(next_real),
            float(next_imaginary),
            float(band),
            float(previous),
        ]
        total += np.float32(0.001) * next_real
    returned = float(total * np.float32(wet))
    drained = ended and all(abs(v) < FILTER_TAIL_THRESHOLD for m in states for v in m)
    return source + returned, drained


def _fused(first: np.float32, second: np.float32, addend: np.float32) -> np.float32:
    return np.float32(fma(float(first), float(second), float(addend)))


_HALF_POWER = np.float32(sqrt(0.5))
STATE_WIDTH = 4
