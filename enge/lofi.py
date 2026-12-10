"""LoFi quantization and clocked holds with two independent downsamplers."""

import numpy as np
from ufor.audio_effects import FILTER_TAIL_THRESHOLD, Lofi

from .rectifier import downsample


def settings(processor: Lofi, rate: int) -> tuple[np.float32, np.float32]:
    steps = np.float32(0)
    depth = np.float32(processor.bit_reduction)
    if depth:
        steps = (np.float32(1) + (np.float32(100) - depth)) * np.float32(0.75)
    return steps, np.float32(processor.phase_increment(rate))


def process(
    states: list[list[float]],
    source: np.ndarray,
    steps: np.float32,
    advance: np.float32,
    ended: bool,
) -> tuple[np.ndarray, bool]:
    if not steps and not advance:
        return source, ended
    wet = source.copy()
    inverse = np.float32(1) / steps if steps else np.float32(0)
    for channel, memory in enumerate(states):
        sample = np.float32(source[channel])
        if steps:
            level = np.trunc(np.float32(0.5) + np.abs(sample * steps))
            quantized = np.copysign(level, sample) * inverse
            sample = np.float32(_hold(quantized, memory, 0))
        if advance:
            phase = np.float32(memory[28]) + advance
            held = sample if phase > 1 else np.float32(memory[26])
            memory[28] = float(phase - np.trunc(phase))
            sample = np.float32(_hold(held, memory, 14))
        wet[channel] = sample
    drained = (
        ended
        and all(abs(v) < FILTER_TAIL_THRESHOLD for row in states for v in row[:28])
        and np.all(np.abs(wet) < FILTER_TAIL_THRESHOLD)
    )
    return wet, bool(drained)


def _hold(sample: np.float32, state: list[float], start: int) -> float:
    previous = np.float32(state[start + 12])
    midpoint = (sample + previous) * np.float32(0.5)
    value = downsample(float(midpoint), float(sample), state, start)
    output = state[start + 13]
    state[start + 12] = float(sample)
    state[start + 13] = value
    return output


STATE_WIDTH = 29
