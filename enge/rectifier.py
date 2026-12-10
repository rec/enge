"""Two-times oversampled signed/full-wave blend with all-pass resampling."""

import numpy as np
from ufor.audio_effects import DECAYING_STATE_FLOOR, FILTER_TAIL_THRESHOLD


def process(
    states: list[list[float]], source: np.ndarray, amount: float, ended: bool
) -> tuple[np.ndarray, bool]:
    wet = np.empty_like(source)
    for channel, memory in enumerate(states):
        even, odd = upsample(float(source[channel]), memory)
        even = (1 - amount) * even + amount * abs(even)
        odd = (1 - amount) * odd + amount * abs(odd)
        decimated = downsample(even, odd, memory, 12)
        # The two resampling stages each contribute one frame of pipeline delay.
        wet[channel], memory[24], memory[25] = memory[24], memory[25], decimated
    drained = (
        ended
        and all(abs(v) < FILTER_TAIL_THRESHOLD for row in states for v in row)
        and np.all(np.abs(wet) < FILTER_TAIL_THRESHOLD)
    )
    return wet, bool(drained)


def upsample(sample: float, memory: list[float]) -> tuple[float, float]:
    return _cascade(sample, memory, 0, _EVEN), _cascade(sample, memory, 6, _ODD)


def downsample(even: float, odd: float, memory: list[float], start: int) -> float:
    return 0.5 * (
        _cascade(even, memory, start, _ODD) + _cascade(odd, memory, start + 6, _EVEN)
    )


def _cascade(
    sample: float, memory: list[float], start: int, coefficients: tuple[float, ...]
) -> float:
    for index, coefficient in enumerate(coefficients, start):
        output = coefficient * sample + memory[index]
        state = sample - coefficient * output
        memory[index] = 0.0 if abs(state) < DECAYING_STATE_FLOOR else state
        sample = output
    return sample


_EVEN = (
    0.036681502163648017,
    0.27463175937945411,
    0.56109869787919475,
    0.76974183386322659,
    0.89226081800387891,
    0.96209454837808395,
)
_ODD = (
    0.13654762463195772,
    0.42313861743656667,
    0.67754004997416162,
    0.83988962484963803,
    0.9315419599631839,
    0.98781637073289708,
)
STATE_WIDTH = 2 * (len(_EVEN) + len(_ODD)) + 2
