"""NumPy reference for phase-preserving two-input spectral morphing."""

import numpy as np
from ufor.audio_effects import (
    SPECTRAL_FREEZE_HOP_FRAMES,
    SPECTRAL_FREEZE_WINDOW_FRAMES,
    SPECTRAL_MORPH_PHASE_FLOOR,
)

from . import spectral_transform


class SpectralMorphState(spectral_transform.SpectralTransformState):
    modulator: list[list[float]]
    modulator_end_frame: int | None = None


def initial_state(channels: int) -> SpectralMorphState:
    frames = SPECTRAL_FREEZE_WINDOW_FRAMES
    return SpectralMorphState(
        history=[[0.0] * channels for _ in range(frames)],
        overlap=[[0.0] * channels for _ in range(frames)],
        modulator=[[0.0] * channels for _ in range(frames)],
    )


def validate_state(state: SpectralMorphState, channels: int, frame: int) -> None:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    if (
        any(
            len(m) != size or any(len(r) != channels for r in m)
            for m in (state.history, state.overlap, state.modulator)
        )
        or any(
            e is not None and not 0 <= e < frame
            for e in (state.end_frame, state.modulator_end_frame)
        )
        or not 0 <= state.tail_until <= frame + size
    ):
        raise ValueError("Invalid spectral morph snapshot")


def process(
    state: SpectralMorphState,
    carrier: np.ndarray,
    modulator: np.ndarray,
    frame: int,
    morph: float,
    carrier_ended: bool,
    modulator_ended: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    dry, wet = spectral_transform.push_frame(state, carrier, frame, carrier_ended)
    state.modulator[frame % size] = modulator.tolist()
    if modulator_ended and state.modulator_end_frame is None:
        state.modulator_end_frame = frame
    next_frame = frame + 1
    has_input = any(
        spectral_transform.overlaps_input(e, next_frame, size)
        for e in (state.end_frame, state.modulator_end_frame)
    )
    if next_frame % SPECTRAL_FREEZE_HOP_FRAMES == 0 and has_input:
        spectrum = spectral_transform.analyze(state.history, next_frame)
        if morph != 0:
            modulator_spectrum = spectral_transform.analyze(state.modulator, next_frame)
            a, b = np.abs(spectrum), np.abs(modulator_spectrum)
            use_carrier = (a > SPECTRAL_MORPH_PHASE_FLOOR) | (b == 0)
            phase = np.where(use_carrier, spectrum, modulator_spectrum)
            amplitude = np.where(use_carrier, a, b)
            amplitude[amplitude == 0] = 1
            direction = phase.real / amplitude + 1j * (phase.imag / amplitude)
            spectrum = ((1 - morph) * a + morph * b) * direction
        spectral_transform.overlap_add(state, spectrum, next_frame)
    return dry, wet, not has_input and frame >= state.tail_until
