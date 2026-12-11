"""Array evaluation of uFor control ramps and modulation routes."""

from __future__ import annotations

from fractions import Fraction
from functools import cached_property
from math import ceil, isfinite
from typing import Literal

import numpy as np
from ufor import modulation
from ufor.control import TempoMap
from ufor.samples import controls
from ufor.samples.processing import ControlBinding

from . import _native

type CallbackControlKey = tuple[
    str, tuple[float, ...], float, Fraction, float | None, str | None
]
type CallbackControlState = tuple[float, float, float]


def callback_control_key(binding: ControlBinding) -> CallbackControlKey:
    response = binding.callback
    assert response is not None
    return (
        binding.control,
        tuple(response.points),
        response.step,
        binding.smoothing,
        response.initial,
        response.key_pressure_group,
    )


class NativeTempoMap(TempoMap):
    """Tempo queries for the offline EnveLFO runtime."""

    @cached_property
    def prepared(self) -> _native.PreparedTempoMap:
        return _native.PreparedTempoMap(self.model_dump_json())

    def beat_at(self, seconds: Fraction) -> Fraction:
        return Fraction(*self.prepared.beat_at(seconds.as_integer_ratio()))

    def elapsed_beats(self, start: Fraction, end: Fraction) -> Fraction:
        return Fraction(
            *self.prepared.elapsed_beats(
                start.as_integer_ratio(), end.as_integer_ratio()
            )
        )

    def time_for_elapsed_beat(self, beat: Fraction) -> Fraction | None:
        result = self.prepared.time_for_elapsed_beat(beat.as_integer_ratio())
        return None if result is None else Fraction(*result)


def initial_control(
    declaration: controls.ControlDeclaration,
    at: Fraction,
    smoothing: Fraction,
    value: float | None = None,
    *,
    backend: Literal["numpy", "native"],
) -> controls.ControlState:
    if backend == "native":
        return controls.ControlState.model_validate_json(
            _native.initial_control_ramp(
                declaration.model_dump_json(),
                at.as_integer_ratio(),
                smoothing.as_integer_ratio(),
                value,
            )
        )
    return controls.initial_control(declaration, at, smoothing, value)


def control_event(
    declaration: controls.ControlDeclaration,
    state: controls.ControlState,
    event: controls.ControlValueEvent,
    *,
    backend: Literal["numpy", "native"],
) -> controls.ControlState:
    if backend == "native":
        return controls.ControlState.model_validate_json(
            _native.apply_control_ramp(
                declaration.model_dump_json(),
                state.model_dump_json(),
                event.at.as_integer_ratio(),
                event.ordinal,
                event.value,
            )
        )
    return controls.control_event(declaration, state, event)


def control_samples(
    state: controls.ControlState,
    start: int,
    frames: int,
    rate: int,
    *,
    backend: Literal["numpy", "native"] = "numpy",
) -> np.ndarray:
    """Resolve exact anchors once, then generate the linear ramp in arrays."""
    if backend == "native":
        return _native.sample_control_ramp(state.model_dump_json(), start, frames, rate)
    output = np.full(frames, state.target, dtype=np.float64)
    if not frames:
        return output
    elapsed = Fraction(start, rate) - state.at
    if elapsed < 0:
        raise ValueError("Control query precedes current state")
    if state.value == state.target or elapsed >= state.smoothing:
        return output
    count = min(frames, ceil((state.smoothing - elapsed) * rate))
    progress = (float(elapsed * rate) + np.arange(count)) / float(
        state.smoothing * rate
    )
    output[:count] = state.value + (state.target - state.value) * progress
    return output


def modulation_samples(
    definition: modulation.Modulation,
    signals: dict[str, np.ndarray],
    frames: int,
    defaults: dict[tuple[str, str], np.ndarray] | None = None,
    *,
    prepared: _native.PreparedModulation | None = None,
    route_scales: dict[str, np.ndarray] | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """Evaluate blocks in arrays and single observations with uFor's scalar math."""
    if prepared is not None:
        for name, signal in signals.items():
            if signal.shape != (frames, 2):
                raise ValueError(f"Invalid modulation signal {name}")
        return prepared.evaluate(
            {n: np.asarray(s, dtype=np.float64) for n, s in signals.items()},
            frames,
            None
            if defaults is None
            else {n: np.asarray(v, dtype=np.float64) for n, v in defaults.items()},
            route_scales=None
            if route_scales is None
            else {n: np.asarray(s, dtype=np.float64) for n, s in route_scales.items()},
        )
    sources = {s.name: s for s in definition.sources}
    scales = route_scales or {}
    if scales and scales.keys() - {r.name for r in definition.routes}:
        raise ValueError("Route scale references an unknown route")
    for name, scale in scales.items():
        if scale.shape != (frames,) or not np.all((scale >= -1) & (scale <= 1)):
            raise ValueError(f"Invalid input scale for route {name}")
    scalar = frames == 1 and defaults is None
    scalar_signals: dict[str, modulation.SourceValue] = {}
    for name, signal in signals.items():
        if name not in sources:
            raise ValueError(f"Unknown modulation source {name}")
        source = sources[name]
        if signal.shape != (frames, 2):
            raise ValueError(f"Invalid modulation signal {name}")
        if scalar:
            value, weight = signal[0]
            if not (isfinite(value) and isfinite(weight)):
                raise ValueError(f"Invalid modulation signal {name}")
            if not source.minimum <= value <= source.maximum:
                raise ValueError(f"source {name} value is outside its domain")
            if not 0 <= weight <= 1:
                raise ValueError(f"Invalid modulation weight {name}")
            scalar_signals[name] = modulation.SourceValue(
                value=float(value), weight=float(weight)
            )
            continue
        if not np.all(np.isfinite(signal)):
            raise ValueError(f"Invalid modulation signal {name}")
        if np.any((signal[:, 0] < source.minimum) | (signal[:, 0] > source.maximum)):
            raise ValueError(f"source {name} value is outside its domain")
        if np.any((signal[:, 1] < 0) | (signal[:, 1] > 1)):
            raise ValueError(f"Invalid modulation weight {name}")
    if scalar:
        values = modulation.evaluate(
            definition,
            scalar_signals,
            route_scales={n: float(s[0]) for n, s in scales.items()},
        )
        return {
            (v.target.name, v.target.parameter): np.array([v.value]) for v in values
        }
    additions: dict[modulation.Target, list[np.ndarray]] = {
        p.target: [] for p in definition.parameters
    }
    products = {p.target: np.ones(frames) for p in definition.parameters}
    for route in sorted(definition.routes, key=lambda r: (r.source, r.name)):
        if route.source not in signals:
            raise ValueError(f"missing modulation source {route.source}")
        signal = signals[route.source]
        inputs = signal[:, 0]
        if (scale := scales.get(route.name)) is not None:
            inputs = inputs * scale
            source = sources[route.source]
            if np.any((inputs < source.minimum) | (inputs > source.maximum)):
                raise ValueError("Scaled route input outside source domain")
        knots = np.array([p.input for p in route.points])
        amounts = np.array([p.amount for p in route.points])
        index = np.clip(
            np.searchsorted(knots, inputs, side="right") - 1, 0, len(knots) - 1
        )
        mapped = amounts[index]
        if route.interpolation != modulation.Interpolation.step and len(knots) > 1:
            lower = np.minimum(index, len(knots) - 2)
            progress = np.clip(
                (inputs - knots[lower]) / (knots[lower + 1] - knots[lower]), 0, 1
            )
            if route.interpolation == modulation.Interpolation.exponential:
                mapped = np.exp(
                    (1 - progress) * np.log(amounts[lower])
                    + progress * np.log(amounts[lower + 1])
                )
            else:
                mapped = amounts[lower] + progress * (
                    amounts[lower + 1] - amounts[lower]
                )
            mapped = np.where(inputs <= knots[0], amounts[0], mapped)
            mapped = np.where(inputs >= knots[-1], amounts[-1], mapped)
        if route.operation == modulation.Operation.add:
            additions[route.target].append(signal[:, 1] * mapped)
        else:
            products[route.target] *= 1 + signal[:, 1] * (mapped - 1)
    output = {}
    for parameter in definition.parameters:
        value = (
            (
                parameter.default
                if defaults is None
                else defaults[parameter.target.name, parameter.target.parameter]
            )
            + _sum(additions[parameter.target], frames)
        ) * products[parameter.target]
        if np.any(
            ~np.isfinite(value)
            | (value < parameter.minimum)
            | (value > parameter.maximum)
        ):
            raise ValueError(
                f"modulated {parameter.target.name}.{parameter.target.parameter} "
                "is outside its domain"
            )
        output[parameter.target.name, parameter.target.parameter] = value
    return output


def _sum(terms: list[np.ndarray], frames: int) -> np.ndarray:
    if len(terms) < 2:
        return terms[0] if terms else np.zeros(frames)
    # Error-free two-sum expansions retain small terms under cancellation, as
    # scalar math.fsum does. Loop over routes, never over audio samples.
    partials: list[np.ndarray] = []
    for term in terms:
        value = term
        for i, partial in enumerate(partials):
            greater = np.abs(value) >= np.abs(partial)
            large = np.where(greater, value, partial)
            small = np.where(greater, partial, value)
            value = large + small
            partials[i] = small - (value - large)
        partials.append(value)
    total = np.zeros(frames)
    rounding = np.zeros(frames)
    tail = np.zeros(frames)
    exact = np.ones(frames, dtype=bool)
    for partial in reversed(partials):
        tail = np.where(~exact & (tail == 0), partial, tail)
        combined = total + partial
        error = partial - (combined - total)
        total = np.where(exact, combined, total)
        rounding = np.where(exact, error, rounding)
        exact &= error == 0
    # A lower remainder in the same direction resolves a halfway tie. Double
    # the rounding error only when it lands exactly on the adjacent float.
    adjustment = 2 * rounding
    adjusted = total + adjustment
    same_direction = ((rounding > 0) & (tail > 0)) | ((rounding < 0) & (tail < 0))
    return np.where(same_direction & (adjusted - total == adjustment), adjusted, total)
