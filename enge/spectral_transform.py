"""Causal overlap-add framing shared by the NumPy spectral effects."""

import numpy as np
from pydantic import BaseModel, ConfigDict
from ufor.audio_effects import SPECTRAL_FREEZE_WINDOW_FRAMES


class SpectralTransformState(BaseModel):
    history: list[list[float]]
    overlap: list[list[float]]
    end_frame: int | None = None
    tail_until: int = 0

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def initial_state(channels: int) -> SpectralTransformState:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    return SpectralTransformState(
        history=[[0.0] * channels for _ in range(size)],
        overlap=[[0.0] * channels for _ in range(size)],
    )


def validate_state(state: SpectralTransformState, channels: int, frame: int) -> None:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    if (
        any(
            len(m) != size or any(len(r) != channels for r in m)
            for m in (state.history, state.overlap)
        )
        or (state.end_frame is not None and not 0 <= state.end_frame < frame)
        or not 0 <= state.tail_until <= frame + size
    ):
        raise ValueError("Invalid spectral transform snapshot")


def push_frame(
    state: SpectralTransformState,
    source: np.ndarray,
    frame: int,
    ended: bool,
) -> tuple[np.ndarray, np.ndarray]:
    index = frame % SPECTRAL_FREEZE_WINDOW_FRAMES
    dry = np.asarray(state.history[index])
    wet = np.asarray(state.overlap[index])
    state.history[index] = source.tolist()
    state.overlap[index] = [0.0] * len(source)
    if ended and state.end_frame is None:
        state.end_frame = frame
    return dry, wet


def overlaps_input(end_frame: int | None, next_frame: int, window: int) -> bool:
    return end_frame is None or end_frame > max(0, next_frame - window)


def analyze(history: list[list[float]], next_frame: int) -> np.ndarray:
    begin = next_frame % SPECTRAL_FREEZE_WINDOW_FRAMES
    ordered = np.asarray(history[begin:] + history[:begin])
    return np.fft.rfft(ordered * _WINDOW[:, None], axis=0)


def overlap_add(
    state: SpectralTransformState, spectrum: np.ndarray, next_frame: int
) -> None:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    computed = np.fft.irfft(spectrum, n=size, axis=0) * (_WINDOW[:, None] / 2)
    for offset, sample in enumerate(computed):
        index = (next_frame + offset) % size
        state.overlap[index] = (state.overlap[index] + sample).tolist()
    state.tail_until = next_frame + size


_WINDOW = np.sin(
    np.pi * np.arange(SPECTRAL_FREEZE_WINDOW_FRAMES) / SPECTRAL_FREEZE_WINDOW_FRAMES
)
WINDOW_SUM = float(np.sum(_WINDOW))
