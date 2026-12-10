"""Gate with an oversampled detector and gain."""

from math import exp

import numpy as np
from ufor.audio_effects import FILTER_TAIL_THRESHOLD, OversampledGate

from .peak_follower_limiter import smooth
from .rectifier import downsample, upsample


def settings(
    processor: OversampledGate, rate: int
) -> tuple[np.float32, np.float32, np.float32, np.float32, int]:
    frequency = np.float32(2 * rate)
    period = np.float32(1) / frequency
    attack = np.float32(processor.attack_seconds)
    release = np.float32(processor.release_seconds)
    threshold = np.float32(
        10 ** float(np.float32(0.05) * np.float32(processor.threshold_db))
    )
    hold = int(frequency * np.float32(processor.hold_seconds))
    if not 0 <= hold < 2**31:
        raise ValueError("Oversampled gate hold is outside the detector frame range")
    return (
        threshold,
        smoothing_pole(attack, period),
        smoothing_pole(release, period),
        smoothing_pole(min(attack, release), period),
        hold,
    )


def process(
    states: list[list[float]],
    source: np.ndarray,
    config: tuple[np.float32, np.float32, np.float32, np.float32, int],
    ended: bool,
    held_right: np.float32 | None = None,
) -> tuple[np.ndarray, bool]:
    threshold, attack, release, detector, hold = config
    wet = np.empty_like(source)
    gains = [np.float32(0), np.float32(0)]
    for channel, memory in enumerate(states):
        even, odd = memory[24:26]
        memory[24:26] = upsample(float(source[channel]), memory)
        envelope, gain = np.float32(memory[27]), np.float32(memory[28])
        opened, remaining = bool(memory[29]), int(memory[30])
        gated = []
        for index, value in enumerate((even, odd)):
            sample = np.float32(value)
            if held_right is not None and channel == 1:
                gated.append(float(sample * gains[index]))
                continue
            magnitude = abs(sample) if held_right is None else abs(sample) + held_right
            envelope = smooth(envelope, magnitude, detector)
            above_threshold = envelope > threshold
            remaining = max(
                hold if opened and not above_threshold else 0, remaining - 1
            )
            opened = bool(above_threshold)
            target = np.float32(opened or remaining > 0)
            gain = smooth(gain, target, release if gain > target else attack)
            gains[index] = gain
            gated.append(float(sample * gain))
        gated_even, gated_odd = gated
        wet[channel], memory[26] = (
            memory[26],
            downsample(gated_even, gated_odd, memory, 12),
        )
        memory[27:] = [float(envelope), float(gain), float(opened), float(remaining)]
    drained = (
        ended
        and all(abs(v) < FILTER_TAIL_THRESHOLD for row in states for v in row[:27])
        and np.all(np.abs(wet) < FILTER_TAIL_THRESHOLD)
    )
    return wet, bool(drained)


def smoothing_pole(seconds: np.float32, period: np.float32) -> np.float32:
    if seconds < np.finfo(np.float32).eps:
        return np.float32(0)
    return np.float32(exp(float(-period / seconds)))


STATE_WIDTH = 31
