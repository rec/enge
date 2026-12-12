"""Per-note state for modular oscillators and resonators."""

from __future__ import annotations

from math import cos, exp, isfinite, log, nan, sin, tau

import numpy as np
from ufor import modular
from ufor.noise import sample, white_sample

from . import _native, filters, spectral_voice, waveguide, wavetable


def tables(patch: modular.ModularPatch) -> dict[int, _native.Wavetable]:
    return {
        i: wavetable.prepare([np.asarray(c) for c in m.cycles])
        for i, m in enumerate(patch.modules)
        if isinstance(m, modular.Wavetable)
    }


def initial(m: modular.Module, rate: int) -> list[float]:
    if isinstance(m, modular.Waveguide):
        return waveguide.initial(rate)
    if isinstance(m, (modular.Spectral, modular.Scanned)):
        return spectral_voice.initial(m, rate)
    if isinstance(m, modular.Stochastic):
        return [
            0.0,
            0.0,
            1.0,
            *[1 - 4 * abs(i / m.points - 0.5) for i in range(m.points)],
            *[1.0] * m.points,
        ]
    return [0.0, 0.0]


def step(
    m: modular.Module,
    rate: int,
    state: list[float],
    inputs: list[float],
    key: int,
    age: int,
    table: _native.Wavetable | None,
) -> float:
    if isinstance(m, modular.Waveguide):
        return waveguide.step(m.model, rate, state, inputs, key)
    if isinstance(m, (modular.Spectral, modular.Scanned)):
        return spectral_voice.step(m, rate, state, inputs)
    if isinstance(m, modular.ModalResonator):
        sample, hz, decay = inputs
        if hz <= 0 or decay <= 0:
            return nan
        if hz >= rate / 2:
            state[:] = [0.0, 0.0]
            return 0.0
        radius = exp(-log(1000) / rate / decay)
        if radius >= 1:
            return nan
        angle = tau * (hz / rate)
        a, b = radius * cos(angle), radius * sin(angle)
        x, y = state
        state[:] = [a * x - b * y + sample, b * x + a * y]
        return state[0]
    if isinstance(m, modular.Formant):
        sample, hz, width = inputs
        if not (0 < hz < rate / 2 and width > 0 and 0 < hz / width < float("inf")):
            return nan
        c = filters.state_variable_coefficients(hz, hz / width, rate)
        _, band, state[0], state[1] = filters.state_variable_step(
            sample, state[0], state[1], c
        )
        return band
    hz = inputs[0]
    if not 0 < hz < rate / 2:
        return nan
    if isinstance(m, modular.Wavetable):
        assert table is not None
        if not 0 <= inputs[1] <= 1:
            return nan
        output, phase = table.render(
            (state[0], state[1]), np.array([hz]), np.array([inputs[1]]), rate
        )
        state[:] = phase
        return float(output[0])
    if isinstance(m, modular.Stochastic):
        return _breakpoints(m, rate, state, inputs, key, age)
    phase = state[0] / rate
    if isinstance(m, modular.Harmonic):
        _, ratio, cents, drift = inputs
        if not (ratio > 0 and abs(cents) <= 12700 and 0 <= drift <= 12700):
            return nan
        if drift:
            i, t = divmod(age, rate)
            cents += drift * (
                white_sample(key, i) * (1 - t / rate)
                + white_sample(key, i + 1) * (t / rate)
            )
        hz *= ratio * 2 ** (cents / 1200)
        if not isfinite(hz):
            return nan
        value = sin(tau * (phase + m.phase)) * min(
            1.0, max(0.0, 10.0 - 20.0 * hz / rate)
        )
    else:
        point, depth, resonance = inputs[1:]
        if not (0 < point < 1 and 0 <= depth <= 1 and 1 <= resonance <= 16):
            return nan
        warped = (
            0.5 * phase / point
            if phase < point
            else 0.5 + 0.5 * (phase - point) / (1 - point)
        )
        angle = tau * (phase + depth * (warped - phase))
        whole = int(resonance)
        blend = resonance - whole
        value = sin(angle * whole) * (1 - blend) + sin(angle * (whole + 1)) * blend
    increment = hz - state[1]
    total = state[0] + increment
    state[1] = (total - state[0]) - increment
    state[0] = total % rate
    return value


def _breakpoints(
    m: modular.Stochastic,
    rate: int,
    state: list[float],
    inputs: list[float],
    key: int,
    age: int,
) -> float:
    hz, amplitude, timing = inputs
    if not (0 <= amplitude <= 1 and 0 <= timing <= 1):
        return nan
    n = m.points
    phase, compensation, period = state[:3]
    x = phase / rate * n * period
    for i in range(n):
        width = state[3 + n + i]
        if x < width or i == n - 1:
            break
        x -= width
    value = state[3 + i] + (state[3 + (i + 1) % n] - state[3 + i]) * x / width
    increment = hz / (period if m.free else 1.0) - compensation
    total = phase + increment
    state[1] = (total - phase) - increment
    state[0] = total % rate
    if total >= rate:
        # Keep the cycle boundary fixed while the intermediate points move.
        for j in range(1, 2 * n):
            seed = key ^ (j << 32)
            draw = sample(
                "gaussian" if m.gaussian else "white", seed, age, rate, [], []
            )
            if j < n:
                state[3 + j] = min(1.0, max(-1.0, state[3 + j] + amplitude * draw))
            else:
                state[3 + j] = min(2.0, max(0.5, state[3 + j] + timing * draw))
        # Match the native left-to-right accumulation used by the free clock.
        period = 0.0
        for width in state[3 + n :]:
            period += width
        state[2] = period / n
    return value


JACKS = {
    "waveguide": (
        "frequency_hz",
        "drive",
        "pressure",
        "position",
        "damping",
        "stiffness",
        "decay_seconds",
    ),
    "spectral": ("frequency_hz", "position", "morph", "tilt", "phase_speed"),
    "scanned": ("frequency_hz", "mass", "tension", "damping", "input"),
    "phase_distortion": ("frequency_hz", "breakpoint", "depth", "resonance"),
    "harmonic": ("frequency_hz", "ratio", "detune_cents", "drift_cents"),
    "stochastic": ("frequency_hz", "amplitude_drift", "time_drift"),
    "modal_resonator": ("input", "frequency_hz", "decay_seconds"),
    "formant": ("input", "frequency_hz", "bandwidth_hz"),
    "wavetable": ("frequency_hz", "position"),
}
