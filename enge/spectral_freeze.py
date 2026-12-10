"""NumPy reference for causal, fixed-hop spectral freeze."""

import numpy as np
from pydantic import BaseModel, ConfigDict
from ufor.audio_effects import SPECTRAL_FREEZE_HOP_FRAMES, SPECTRAL_FREEZE_WINDOW_FRAMES


class SpectralFreezeState(BaseModel):
    history: list[list[float]]
    overlap: list[list[float]]
    previous_phase: list[list[float]]
    previous_magnitude: list[list[float]]
    held_phase: list[list[float]]
    held_magnitude: list[list[float]]
    phase_step: list[list[float]]
    frozen: bool = False
    end_frame: int | None = None
    tail_until: int = 0

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def initial_state(channels: int) -> SpectralFreezeState:
    frames = SPECTRAL_FREEZE_WINDOW_FRAMES
    bins = frames // 2 + 1
    return SpectralFreezeState(
        history=[[0.0] * channels for _ in range(frames)],
        overlap=[[0.0] * channels for _ in range(frames)],
        previous_phase=[[0.0] * channels for _ in range(bins)],
        previous_magnitude=[[0.0] * channels for _ in range(bins)],
        held_phase=[[0.0] * channels for _ in range(bins)],
        held_magnitude=[[0.0] * channels for _ in range(bins)],
        phase_step=[[0.0] * channels for _ in range(bins)],
    )


def validate_state(state: SpectralFreezeState, channels: int, frame: int) -> None:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    frames = [state.history, state.overlap]
    bins = [
        state.previous_phase,
        state.previous_magnitude,
        state.held_phase,
        state.held_magnitude,
        state.phase_step,
    ]
    if (
        any(len(matrix) != size for matrix in frames)
        or any(len(matrix) != size // 2 + 1 for matrix in bins)
        or any(len(r) != channels for matrix in (*frames, *bins) for r in matrix)
        or (state.end_frame is not None and not 0 <= state.end_frame < frame)
        or not 0 <= state.tail_until <= frame + size
        or any(
            v < 0
            for matrix in (state.previous_magnitude, state.held_magnitude)
            for r in matrix
            for v in r
        )
    ):
        raise ValueError("Invalid spectral freeze snapshot")


def process(
    state: SpectralFreezeState,
    source: np.ndarray,
    frame: int,
    freeze: bool,
    ended: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    index = frame % size
    dry = np.asarray(state.history[index])
    wet = np.asarray(state.overlap[index])
    state.history[index] = source.tolist()
    state.overlap[index] = [0.0] * len(source)
    if ended and state.end_frame is None:
        state.end_frame = frame
    next_frame = frame + 1
    has_input = state.end_frame is None or state.end_frame > max(0, next_frame - size)
    if next_frame % SPECTRAL_FREEZE_HOP_FRAMES == 0:
        _synthesize(state, next_frame, has_input, freeze)
    return (
        dry,
        wet,
        ended and not has_input and not state.frozen and frame >= state.tail_until,
    )


def _synthesize(
    state: SpectralFreezeState, next_frame: int, has_input: bool, freeze: bool
) -> None:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    begin = next_frame % size
    previous_frozen = state.frozen
    state.frozen = freeze and (has_input or previous_frozen)
    if not has_input and not state.frozen:
        return
    spectrum = None
    if has_input:
        history = np.asarray(state.history[begin:] + state.history[:begin])
        spectrum = np.fft.rfft(history * _WINDOW[:, None], axis=0)
        phase = np.angle(spectrum)
        magnitude = np.abs(spectrum)
        if state.frozen and not previous_frozen:
            step = phase - np.asarray(state.previous_phase)
            step = np.where(np.asarray(state.previous_magnitude) > 0, step, _BIN_STEP)
            state.phase_step = step.tolist()
            state.held_phase = phase.tolist()
            state.held_magnitude = magnitude.tolist()
        state.previous_phase = phase.tolist()
        state.previous_magnitude = magnitude.tolist()
    if previous_frozen and state.frozen:
        phase = (np.asarray(state.held_phase) + np.asarray(state.phase_step)) % (
            2 * np.pi
        )
        state.held_phase = phase.tolist()
        spectrum = np.asarray(state.held_magnitude) * np.exp(1j * phase)
        spectrum[[0, -1]] = spectrum[[0, -1]].real
    assert spectrum is not None
    computed = np.fft.irfft(spectrum, n=size, axis=0) * (_WINDOW[:, None] / 2)
    for offset, sample in enumerate(computed):
        index = (begin + offset) % size
        state.overlap[index] = (state.overlap[index] + sample).tolist()
    state.tail_until = next_frame + size


_WINDOW = np.sin(
    np.pi * np.arange(SPECTRAL_FREEZE_WINDOW_FRAMES) / SPECTRAL_FREEZE_WINDOW_FRAMES
)
_BIN_STEP = (
    2
    * np.pi
    * SPECTRAL_FREEZE_HOP_FRAMES
    * np.arange(SPECTRAL_FREEZE_WINDOW_FRAMES // 2 + 1)[:, None]
    / SPECTRAL_FREEZE_WINDOW_FRAMES
)
