"""Peak compression in the oversampled signal path."""

from math import fma, log10

import numpy as np
from ufor.audio_effects import FILTER_TAIL_THRESHOLD, OversampledCompressor

from .oversampled_gate import smoothing_pole
from .rectifier import downsample, upsample


def settings(
    processor: OversampledCompressor, rate: int
) -> tuple[np.float32, np.float32, np.float32, np.float32, np.float32, np.float32]:
    period = np.float32(1 / (2 * rate))
    attack = np.float32(processor.attack_seconds)
    reduction = np.float32(1) / np.float32(processor.ratio) - np.float32(1)
    gain_pole = smoothing_pole(attack * np.float32(0.5), period)
    return (
        np.float32(processor.threshold_db),
        _amplitude(np.float32(processor.input_gain_db)),
        np.float32(fma(-float(gain_pole), float(reduction), float(reduction))),
        smoothing_pole(attack, period),
        smoothing_pole(np.float32(processor.release_seconds), period),
        gain_pole,
    )


def process(
    states: list[list[float]],
    source: np.ndarray,
    config: tuple[
        np.float32, np.float32, np.float32, np.float32, np.float32, np.float32
    ],
    ended: bool,
    held_right: np.float32 | None = None,
) -> tuple[np.ndarray, bool]:
    threshold, input_gain, reduction, attack, release, gain_pole = config
    wet = np.empty_like(source)
    gains = [np.float32(0), np.float32(0)]
    for channel, memory in enumerate(states):
        even, odd = memory[24:26]
        memory[24:26] = upsample(float(source[channel]), memory)
        envelope, gain_db = np.float32(memory[27]), np.float32(memory[28])
        compressed = []
        for index, value in enumerate((even, odd)):
            driven = np.float32(value) * input_gain
            if held_right is not None and channel == 1:
                compressed.append(float(driven * gains[index]))
                continue
            magnitude = abs(driven) if held_right is None else abs(driven) + held_right
            pole = release if envelope > magnitude else attack
            envelope = np.float32(
                fma(float(pole), float(envelope - magnitude), float(magnitude))
            )
            excess = (
                max(
                    np.float32(
                        fma(
                            20,
                            float(np.float32(log10(float(envelope)))),
                            -float(threshold),
                        )
                    ),
                    np.float32(0),
                )
                if envelope > 0
                else np.float32(0)
            )
            gain_db = np.float32(
                fma(float(reduction), float(excess), float(gain_db * gain_pole))
            )
            gains[index] = _amplitude(gain_db)
            compressed.append(float(driven * gains[index]))
        early, late = compressed
        wet[channel], memory[26] = memory[26], downsample(early, late, memory, 12)
        memory[27:] = [float(envelope), float(gain_db)]
    drained = (
        ended
        and all(abs(v) < FILTER_TAIL_THRESHOLD for row in states for v in row[:27])
        and np.all(np.abs(wet) < FILTER_TAIL_THRESHOLD)
    )
    return wet, bool(drained)


def _amplitude(db: np.float32) -> np.float32:
    return np.float32(10 ** float(db * np.float32(0.05)))


STATE_WIDTH = 29
