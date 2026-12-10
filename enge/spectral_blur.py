"""NumPy reference for bounded spectral magnitude averaging."""

import numpy as np
from ufor.audio_effects import (
    SPECTRAL_BLUR_PHASE_FLOOR_RATIO,
    SPECTRAL_FREEZE_HOP_FRAMES,
    SPECTRAL_FREEZE_WINDOW_FRAMES,
)

from . import spectral_transform


class SpectralBlurState(spectral_transform.SpectralTransformState):
    magnitudes: list[list[list[float]]]


def initial_state(channels: int, time_hops: int) -> SpectralBlurState:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    return SpectralBlurState(
        history=[[0.0] * channels for _ in range(size)],
        overlap=[[0.0] * channels for _ in range(size)],
        magnitudes=[
            [[0.0] * channels for _ in range(size // 2 + 1)] for _ in range(time_hops)
        ],
    )


def validate_state(
    state: SpectralBlurState, channels: int, frame: int, time_hops: int
) -> None:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    frames = [state.history, state.overlap]
    if (
        len(state.magnitudes) != time_hops
        or any(len(m) != size for m in frames)
        or any(len(m) != size // 2 + 1 for m in state.magnitudes)
        or any(len(r) != channels for m in (*frames, *state.magnitudes) for r in m)
        or (state.end_frame is not None and not 0 <= state.end_frame < frame)
        or not 0 <= state.tail_until <= frame + size
        or any(v < 0 for m in state.magnitudes for r in m for v in r)
    ):
        raise ValueError("Invalid spectral blur snapshot")


def process(
    state: SpectralBlurState,
    source: np.ndarray,
    frame: int,
    radius: int,
    ended: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    hop = SPECTRAL_FREEZE_HOP_FRAMES
    dry, wet = spectral_transform.push_frame(state, source, frame, ended)
    next_frame = frame + 1
    time_hops = len(state.magnitudes)
    has_history = spectral_transform.overlaps_input(
        state.end_frame, next_frame, size + (time_hops - 1) * hop
    )
    if has_history and next_frame % hop == 0:
        spectrum = (
            spectral_transform.analyze(state.history, next_frame)
            if spectral_transform.overlaps_input(state.end_frame, next_frame, size)
            else np.zeros((size // 2 + 1, len(source)), dtype=np.complex128)
        )
        observed = np.abs(spectrum)
        state.magnitudes[(next_frame // hop - 1) % time_hops] = observed.tolist()
        if time_hops > 1 or radius:
            magnitude = np.mean(state.magnitudes, axis=0)
            if radius:
                kernel = np.ones(2 * radius + 1)
                counts = np.convolve(np.ones(len(magnitude)), kernel, mode="same")
                summed = np.array(
                    [np.convolve(row, kernel, mode="same") for row in magnitude.T]
                )
                magnitude = summed.T / counts[:, None]
            nominal = (2 * np.pi * (_BINS * (next_frame % size) % size) / size)[:, None]
            floor = observed.max(axis=0) * SPECTRAL_BLUR_PHASE_FLOOR_RATIO
            phase = np.where(observed > floor, np.angle(spectrum), nominal)
            spectrum = magnitude * np.exp(1j * phase)
            spectrum[[0, -1]] = spectrum[[0, -1]].real
        spectral_transform.overlap_add(state, spectrum, next_frame)
    return dry, wet, ended and not has_history and frame >= state.tail_until


_BINS = np.arange(SPECTRAL_FREEZE_WINDOW_FRAMES // 2 + 1)
