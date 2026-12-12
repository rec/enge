"""NumPy reference for causal, fixed-hop spectral freeze."""

import numpy as np
from ufor.audio_effects import SPECTRAL_FREEZE_HOP_FRAMES, SPECTRAL_FREEZE_WINDOW_FRAMES

from . import spectral_transform


class SpectralFreezeState(spectral_transform.SpectralTransformState):
    previous_phase: list[list[float]]
    previous_magnitude: list[list[float]]
    held_phase: list[list[float]]
    held_magnitude: list[list[float]]
    phase_step: list[list[float]]
    frozen: bool = False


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
    ratio: float,
) -> tuple[np.ndarray, np.ndarray, bool]:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    dry, wet = spectral_transform.push_frame(state, source, frame, ended)
    next_frame = frame + 1
    has_input = spectral_transform.overlaps_input(state.end_frame, next_frame, size)
    if next_frame % SPECTRAL_FREEZE_HOP_FRAMES == 0:
        _synthesize(state, next_frame, has_input, freeze, ratio)
    return (
        dry,
        wet,
        ended and not has_input and not state.frozen and frame >= state.tail_until,
    )


def _synthesize(
    state: SpectralFreezeState,
    next_frame: int,
    has_input: bool,
    freeze: bool,
    ratio: float,
) -> None:
    previous_frozen = state.frozen
    state.frozen = freeze and (has_input or previous_frozen)
    if not has_input and not state.frozen:
        return
    spectrum = None
    if has_input:
        spectrum = spectral_transform.analyze(state.history, next_frame)
        phase = np.angle(spectrum)
        magnitude = np.abs(spectrum)
        if state.frozen and not previous_frozen:
            step = phase - np.asarray(state.previous_phase)
            step = np.where(np.asarray(state.previous_magnitude) > 0, step, _BIN_STEP)
            if ratio != 1:
                # Unwrap around each bin's expected hop before scaling frequency.
                turns = np.rint((_BIN_STEP - step) / (2 * np.pi))
                step = (step + turns * (2 * np.pi)) * ratio
            state.phase_step = step.tolist()
            held = phase.copy()
            if ratio == 2:
                held[1:] *= 2
            state.held_phase = held.tolist()
            state.held_magnitude = np.where(
                np.abs(step) > np.pi * SPECTRAL_FREEZE_HOP_FRAMES, 0, magnitude
            ).tolist()
        state.previous_phase = phase.tolist()
        state.previous_magnitude = magnitude.tolist()
    if state.frozen and (previous_frozen or ratio != 1):
        phase = np.asarray(state.held_phase)
        if previous_frozen:
            phase = (phase + np.asarray(state.phase_step)) % (2 * np.pi)
            state.held_phase = phase.tolist()
        magnitude = np.asarray(state.held_magnitude)
        if ratio != 1:
            bins = phase.shape[0]
            indices = np.arange(bins)
            targets = np.rint(indices * ratio).astype(int)
            valid = targets < bins
            if ratio != 2:
                phase += np.pi * ((targets - indices) % 2)[:, None]
            spectrum = np.zeros(phase.shape, dtype=np.complex128)
            np.add.at(
                spectrum, targets[valid], magnitude[valid] * np.exp(1j * phase[valid])
            )
        else:
            spectrum = magnitude * np.exp(1j * phase)
        spectrum[[0, -1]] = spectrum[[0, -1]].real
    assert spectrum is not None
    spectral_transform.overlap_add(state, spectrum, next_frame)


_BIN_STEP = (
    2
    * np.pi
    * SPECTRAL_FREEZE_HOP_FRAMES
    * np.arange(SPECTRAL_FREEZE_WINDOW_FRAMES // 2 + 1)[:, None]
    / SPECTRAL_FREEZE_WINDOW_FRAMES
)
