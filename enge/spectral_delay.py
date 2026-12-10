"""NumPy reference for bounded spectral-band feedback delays."""

import numpy as np
from pydantic import Field
from ufor.audio_effects import (
    SPECTRAL_DELAY_MAGNITUDE_FLOOR,
    SPECTRAL_FREEZE_HOP_FRAMES,
    SPECTRAL_FREEZE_WINDOW_FRAMES,
    SpectralDelayBand,
)

from . import spectral_transform


class SpectralDelayState(spectral_transform.SpectralTransformState):
    delayed: list[list[list[list[list[float]]]]]
    active_bins: int = Field(default=0, ge=0)


def initial_state(channels: int, bands: list[SpectralDelayBand]) -> SpectralDelayState:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    delayed = []
    start = 0
    for band in bands:
        delayed.append(
            [
                [
                    [[0.0, 0.0] for _ in range(channels)]
                    for _ in range(band.upper_bin - start)
                ]
                for _ in range(band.delay_hops)
            ]
        )
        start = band.upper_bin
    return SpectralDelayState(
        history=[[0.0] * channels for _ in range(size)],
        overlap=[[0.0] * channels for _ in range(size)],
        delayed=delayed,
    )


def validate_state(
    state: SpectralDelayState, channels: int, frame: int, bands: list[SpectralDelayBand]
) -> None:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    if (
        len(state.delayed) != len(bands)
        or any(
            len(m) != size or any(len(r) != channels for r in m)
            for m in (state.history, state.overlap)
        )
        or (state.end_frame is not None and not 0 <= state.end_frame < frame)
        or not 0 <= state.tail_until <= frame + size
    ):
        raise ValueError("Invalid spectral delay snapshot")
    start = 0
    active = 0
    for memory, band in zip(state.delayed, bands, strict=True):
        if len(memory) != band.delay_hops or any(
            len(m) != band.upper_bin - start
            or any(len(row) != channels or any(len(c) != 2 for c in row) for row in m)
            for m in memory
        ):
            raise ValueError("Invalid spectral delay history")
        for m in memory:
            for row in m:
                for r, i in row:
                    if r or i:
                        if abs(complex(r, i)) < SPECTRAL_DELAY_MAGNITUDE_FLOOR:
                            raise ValueError("Invalid spectral delay coefficient")
                        active += 1
        start = band.upper_bin
    if active != state.active_bins:
        raise ValueError("Invalid spectral delay active-bin count")


def process(
    state: SpectralDelayState,
    source: np.ndarray,
    frame: int,
    bands: list[SpectralDelayBand],
    ended: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    size = SPECTRAL_FREEZE_WINDOW_FRAMES
    hop = SPECTRAL_FREEZE_HOP_FRAMES
    dry, wet = spectral_transform.push_frame(state, source, frame, ended)
    next_frame = frame + 1
    has_input = spectral_transform.overlaps_input(state.end_frame, next_frame, size)
    if next_frame % hop == 0 and (has_input or state.active_bins):
        spectrum = (
            spectral_transform.analyze(state.history, next_frame)
            if has_input
            else np.zeros((size // 2 + 1, len(source)), dtype=np.complex128)
        )
        start = 0
        for definition, memory in zip(bands, state.delayed, strict=True):
            stop = definition.upper_bin
            if definition.delay_hops:
                slot = (next_frame // hop - 1) % definition.delay_hops
                pair = np.asarray(memory[slot])
                previous = pair[..., 0] + 1j * pair[..., 1]
                stored = spectrum[start:stop] + definition.feedback * previous
                if not np.all(np.isfinite(stored)):
                    raise ValueError("Non-finite spectral delay feedback")
                stored[np.abs(stored) < SPECTRAL_DELAY_MAGNITUDE_FLOOR] = 0
                state.active_bins += int(
                    np.count_nonzero(stored) - np.count_nonzero(previous)
                )
                memory[slot] = np.stack((stored.real, stored.imag), axis=-1).tolist()
                spectrum[start:stop] = previous
            start = stop
        spectral_transform.overlap_add(state, spectrum, next_frame)
    drained = (
        ended and not has_input and not state.active_bins and frame >= state.tail_until
    )
    return dry, wet, drained
