"""NumPy reference for fixed-profile spectral noise reduction."""

import numpy as np
from ufor.audio_effects import (
    SPECTRAL_FREEZE_HOP_FRAMES,
    SPECTRAL_FREEZE_WINDOW_FRAMES,
)

from . import spectral_transform


def process(
    state: spectral_transform.SpectralTransformState,
    source: np.ndarray,
    frame: int,
    noise_magnitude: float,
    minimum_gain: float,
    ended: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    dry, wet = spectral_transform.push_frame(state, source, frame, ended)
    next_frame = frame + 1
    has_input = spectral_transform.overlaps_input(state.end_frame, next_frame, size)
    if next_frame % SPECTRAL_FREEZE_HOP_FRAMES == 0 and has_input:
        spectrum = spectral_transform.analyze(state.history, next_frame)
        if noise_magnitude and minimum_gain != 1:
            magnitude = np.abs(spectrum) / spectral_transform.WINDOW_SUM
            limit = np.maximum(magnitude, noise_magnitude)
            gain = np.maximum(minimum_gain, 1 - noise_magnitude / limit)
            spectrum *= gain
        spectral_transform.overlap_add(state, spectrum, next_frame)
    return dry, wet, not has_input and frame >= state.tail_until
