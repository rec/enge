"""Trapezoidal voice filters with explicit, serializable integrator state."""

from __future__ import annotations

from functools import lru_cache
from json import dumps
from math import pi, tan
from typing import TYPE_CHECKING, Literal

import numpy as np
from ufor.base import Model
from ufor.samples.processing import (
    BiquadCoefficients,
    FilterBoundary,
    FilterResponse,
    ResonantFilter,
)

if TYPE_CHECKING:
    from . import _native


class FilterState(Model, frozen=True):
    """One stage's two state values for each source channel."""

    integrators: list[list[float]]


def initial_states(
    definitions: list[ResonantFilter], channels: int, equalizer_count: int = 0
) -> list[FilterState]:
    return [
        FilterState(integrators=[[0, 0] for _ in range(channels)])
        for _ in range(sum(f.stages for f in definitions) + equalizer_count)
    ]


def parameters(
    definitions: list[ResonantFilter],
    rate: int,
    frames: int,
    values: np.ndarray | None = None,
    start: int = 0,
    *,
    backend: Literal["numpy", "native"] = "numpy",
) -> np.ndarray:
    """Resolve (frames, filters, cutoff/Q), applying only authored boundaries."""
    if rate <= 0:
        raise ValueError("Filter sample rate must be positive")
    if backend == "native":
        if frames < 0 or (
            values is not None and values.shape != (frames, len(definitions), 2)
        ):
            raise ValueError("Filter parameters must have shape (frames, filters, 2)")
        return prepared_parameters(tuple(definitions), rate).resolve(
            frames,
            np.asarray(values, dtype=np.float64) if values is not None else None,
            start,
        )
    if values is None:
        values = np.tile(
            np.array([[f.cutoff_hz, f.q] for f in definitions]).reshape(-1, 2),
            (frames, 1, 1),
        )
    if values.shape != (frames, len(definitions), 2):
        raise ValueError("Filter parameters must have shape (frames, filters, 2)")
    values = np.array(values, dtype=np.float64, copy=True)
    for j, definition in enumerate(definitions):
        try:
            minimum, upper = definition.cutoff_bounds(rate)
        except ValueError as error:
            raise ValueError(
                f"Filter {definition.name}: invalid cutoff bounds"
            ) from error
        cutoff, q = values[:, j, 0], values[:, j, 1]
        invalid = ~np.isfinite(cutoff) | ~np.isfinite(q) | (q <= 0)
        outside = (cutoff < minimum) | (cutoff > upper)
        if definition.boundary == FilterBoundary.error:
            invalid |= outside
        if np.any(invalid):
            frame = start + int(np.flatnonzero(invalid)[0])
            raise ValueError(
                f"Filter {definition.name}: invalid cutoff/Q at frame {frame}"
            )
        np.clip(cutoff, minimum, upper, out=cutoff)
    return values


@lru_cache
def prepared_parameters(
    definitions: tuple[ResonantFilter, ...], rate: int
) -> _native.PreparedFilterParameters:
    from . import _native

    return _native.PreparedFilterParameters(
        dumps([d.model_dump(mode="json") for d in definitions]), rate
    )


def native_inputs(
    definitions: list[ResonantFilter],
    states: list[FilterState],
    values: np.ndarray,
    rate: int,
    equalizer: list[BiquadCoefficients] | None = None,
    equalizer_coefficients: np.ndarray | None = None,
    *,
    backend: Literal["numpy", "native"] = "native",
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Expand the ordered stage cascade; Rust computes its own coefficients."""
    if backend == "native":
        stages, responses = prepared_parameters(tuple(definitions), rate).stage_layout()
    else:
        stages = [i for i, f in enumerate(definitions) for _ in range(f.stages)]
        responses = [
            list(FilterResponse).index(definitions[i].response) for i in stages
        ]
    channels = len(states[0].integrators) if states else 0
    memory = np.array([s.integrators for s in states], dtype=np.float64).reshape(
        len(states), channels, 2
    )
    if equalizer:
        packed = np.zeros((len(values), len(stages) + len(equalizer), 5))
        packed[:, : len(stages), :2] = values[:, stages, :]
        packed[:, len(stages) :, :] = (
            [[c.b0, c.b1, c.b2, c.a1, c.a2] for c in equalizer]
            if equalizer_coefficients is None
            else equalizer_coefficients
        )
        return responses + [4] * len(equalizer), memory, packed
    return responses, memory, np.ascontiguousarray(values[:, stages, :])


def restored_states(memory: np.ndarray) -> list[FilterState]:
    return [FilterState(integrators=s.tolist()) for s in memory]


type StateVariableCoefficients = tuple[float, float, float, float, float, float]


def state_variable_coefficients(
    cutoff: float, q: float, rate: int
) -> StateVariableCoefficients:
    """Prepare a trapezoidal stage for one frame across all channels."""
    g = tan(pi * cutoff / rate)
    if q < 1:
        d = q * (1 + g * g) + g
        a1 = q / d
    else:
        d = 1.0
        a1 = 1 / (1 + g * (g + 1 / q))
    a2 = g * a1
    return q, a1, a2, g * a2, d, g / d


def state_variable_step(
    sample: float, s1: float, s2: float, coefficients: StateVariableCoefficients
) -> tuple[float, float, float, float]:
    """Return low-pass, normalized band-pass and the two next integrator states."""
    q, a1, a2, a3, d, scaled_g = coefficients
    v3 = sample - s2
    v1 = a1 * s1 + a2 * v3
    v2 = s2 + a2 * s1 + a3 * v3
    band = s1 / d + scaled_g * v3 if q < 1 else v1 / q
    return v2, band, 2 * v1 - s1, 2 * v2 - s2


def filter_samples(
    definitions: list[ResonantFilter],
    states: list[FilterState],
    samples: np.ndarray,
    values: np.ndarray,
    rate: int,
    backend: Literal["numpy", "native"] = "numpy",
    *,
    equalizer: list[BiquadCoefficients] | None = None,
    equalizer_coefficients: np.ndarray | None = None,
) -> tuple[np.ndarray, list[FilterState]]:
    """Filter source channels before gain/routing, without mutating inputs.

    Values must already have passed `parameters`, as in the instrument renderers.
    State and parameter arrays cross the same boundary for both realizations.
    """
    responses, memory, values = native_inputs(
        definitions,
        states,
        values,
        rate,
        equalizer,
        equalizer_coefficients,
        backend=backend,
    )
    if backend == "native":
        from . import _native

        audio, memory = _native.render_filters(
            samples, rate, (responses, memory, values)
        )
        return audio, restored_states(memory)
    if backend != "numpy":
        raise ValueError(f"Unknown filter backend: {backend}")
    audio = np.array(samples, dtype=np.float64, copy=True)
    for j, response in enumerate(responses):
        if response == 4:
            s1, s2 = memory[j, :, 0].copy(), memory[j, :, 1].copy()
            for i, (b0, b1, b2, a1, a2) in enumerate(values[:, j]):
                current = audio[i]
                result = b0 * current + s1
                s1, s2 = b1 * current - a1 * result + s2, b2 * current - a2 * result
                audio[i] = result
            memory[j, :, 0], memory[j, :, 1] = s1, s2
            continue
        # Coefficients change per frame and are shared by all channel states.
        coefficients: list[StateVariableCoefficients] = [
            state_variable_coefficients(f, q, rate)
            for f, q in values[:, j, :2].tolist()
        ]
        for channel, (s1, s2) in zip(
            range(audio.shape[1]), memory[j].tolist(), strict=True
        ):
            column = audio[:, channel]
            for i, (sample, c) in enumerate(
                zip(column.tolist(), coefficients, strict=True)
            ):
                low, band, s1, s2 = state_variable_step(sample, s1, s2, c)
                if response == 0:
                    column[i] = low
                elif response == 1:
                    column[i] = sample - band - low
                elif response == 2:
                    column[i] = band
                else:
                    column[i] = sample - band
            memory[j, channel] = s1, s2
    if not np.all(np.isfinite(audio)) or not np.all(np.isfinite(memory)):
        raise ValueError("Non-finite filter output or state")
    return audio, restored_states(memory)
