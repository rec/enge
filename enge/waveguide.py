"""Variable-length waveguides and playable string and wind patches."""

from __future__ import annotations

import math

from ufor import modular
from ufor.noise import white_sample
from ufor.synth import SynthInstrumentScore

from . import resonant


def instrument(model: modular.WaveguideModel) -> SynthInstrumentScore:
    """Play one waveguide per key, with independent contact or breath controls."""
    from .instruments import patch

    nodes: list[dict[str, object]] = [dict(name="pitch", kind="note_pitch")]
    controls = {"position": 0.25, "damping": 0.5, "stiffness": 0.0}
    if model == "pluck":
        nodes.append(dict(name="drive", kind="note_on"))
    else:
        controls["speed"] = 0.8 if model == "bow" else 0.6
        controls["pressure"] = 0.5
        nodes.extend(
            [
                dict(name="gate", kind="note_gate"),
                dict(name="held", kind="affine", input="gate"),
                dict(
                    name="amount",
                    kind="affine",
                    input="speed",
                    unit="gain",
                    scale=2 if model == "bow" else 1,
                    offset=-1 if model == "bow" else 0,
                ),
                dict(name="drive", kind="product", input="held", gain="amount"),
            ]
        )
    nodes.extend(
        dict(name=n, kind="control", scope="trigger", control=n) for n in controls
    )
    nodes.append(
        dict(
            name="sound",
            kind="waveguide",
            model=model,
            frequency_hz="pitch",
            drive="drive",
            pressure="pressure" if model != "pluck" else 0.5,
            position="position",
            damping="damping",
            stiffness="stiffness",
        )
    )
    return patch(model, model.title(), nodes, "sound", controls)


def coupled_strings(end_frame: int | None = None) -> modular.ModularScore:
    """Two strings on a common soundboard, with separate strike and damper controls."""
    nodes: list[dict[str, object]] = [
        dict(name="coupling", kind="control", control="coupling"),
        dict(name="bridge", kind="affine", input="coupling", scale=0.003, unit="gain"),
        dict(name="previous", kind="delay", input="body"),
        dict(name="return", kind="product", input="previous", gain="bridge"),
    ]
    for name, hz in (("first", 220), ("second", 220.6)):
        nodes.extend(
            [
                dict(name=f"{name}-pick", kind="audio_input", port=name),
                dict(
                    name=f"{name}-force", kind="product", input=f"{name}-pick", gain=0.9
                ),
                dict(name=f"{name}-drive", kind="sum", a=f"{name}-force", b="return"),
                dict(name=f"{name}-gate", kind="control", control=name),
                dict(
                    name=f"{name}-decay",
                    kind="affine",
                    input=f"{name}-gate",
                    scale=2.98,
                    offset=0.02,
                ),
                dict(
                    name=name,
                    kind="waveguide",
                    model="pluck",
                    frequency_hz=hz,
                    position=0.5,
                    drive=f"{name}-drive",
                    decay_seconds=f"{name}-decay",
                ),
            ]
        )
    nodes.extend(
        [
            dict(name="strings", kind="sum", a="first", b="second"),
            dict(name="contact", kind="product", input="strings", gain=0.0007),
            dict(
                name="body",
                kind="modal_resonator",
                input="contact",
                frequency_hz=220,
                decay_seconds=0.18,
            ),
        ]
    )
    return modular.ModularScore.model_validate(
        {
            "name": "coupled-strings",
            "title": "Two strings on a soundboard",
            "body": {
                "controls": {
                    n: {"default": 1} for n in ("first", "second", "coupling")
                },
                "inputs": ["first", "second"],
                "end_frame": end_frame,
                "modules": nodes,
                "outputs": {n: n for n in ("first", "second", "body")},
            },
        }
    )


def initial(rate: int) -> list[float]:
    # Cursor, two all-pass memories, driver quadratures, previous speed,
    # sample count, then the ring. Leave room for reed embouchure bends.
    return [0.0] * (7 + math.ceil(rate / 19) + 4)


def step(
    model: modular.WaveguideModel,
    rate: int,
    state: list[float],
    inputs: list[float],
    key: int,
) -> float:
    """Propagate a round trip, apply the boundary interaction and sample the wave."""
    hz, drive, pressure, position, damping, stiffness, decay = inputs
    if not (
        20 <= hz <= rate / 8
        and -1 <= drive <= 1
        and 0 <= pressure <= 1
        and 0 <= position <= 1
        and 0 <= damping <= 1
        and 0 <= stiffness <= 1
        and 0.01 <= decay <= 60
    ):
        return math.nan

    if model == "reed":
        hz *= 1 + 0.04 * (pressure - 0.5)
    period = rate / hz
    omega = math.tau / period
    # Subtract the dispersive all-pass phase at the fundamental, then
    # absorb the fractional part of the remaining delay in a second section.
    tangent = math.tan(omega / 2)
    spread = 1 + 3 * stiffness
    residual = math.tau - 2 * math.atan(spread * tangent)
    frames = math.floor(residual / omega - 0.5)
    ratio = math.tan((residual - frames * omega) / 2) / tangent
    cursor = int(state[0])
    size = len(state) - 7
    center = (cursor - frames) % size
    # Symmetric damping about the tap adds no phase lag.
    wave = (1 - 0.5 * damping) * state[7 + center] + 0.25 * damping * (
        state[7 + (center + 1) % size] + state[7 + (center - 1) % size]
    )
    for i, lag in enumerate((ratio, spread), 1):
        a = (1 - lag) / (1 + lag)
        b = math.sqrt((1 - a) * (1 + a))
        wave, state[i] = a * wave + b * state[i], b * wave - a * state[i]
    wave *= resonant.loss(hz, decay)
    if model == "pluck":
        wave += drive
    else:
        wave = _interact(model, state, wave, omega, drive, pressure, position, key)
    wave = min(1.0, max(-1.0, wave))
    state[7 + cursor] = wave
    state[0] = float((cursor + 1) % size)
    if model in ("pluck", "bow"):
        # The two travelling waves arrive a fraction of a round trip apart.
        delay = position * period
        age = math.floor(delay)
        frac = delay - age
        other = (cursor - age) % size
        reflected = (1 - frac) * state[7 + other] + frac * state[7 + (other - 1) % size]
        return 0.5 * (wave - reflected)
    return wave


def _interact(
    model: modular.WaveguideModel,
    state: list[float],
    wave: float,
    omega: float,
    drive: float,
    pressure: float,
    position: float,
    key: int,
) -> float:
    # The returning wave drives a damped resonator at the contact point.
    # Register changes move this resonance while the bore length stays fixed.
    if model == "bow" and pressure == 0:
        drive = 0.0
    speed = abs(drive)
    harmonic = 1
    if model == "flute" and speed > 0.65 + 0.2 * position:
        harmonic = 2
    elif model == "brass":
        harmonic = 1 + int(pressure >= 0.4) + int(pressure >= 0.75)
    phase = omega * harmonic
    radius = math.exp(-0.15 * omega)
    a = radius * math.cos(phase)
    b = radius * math.sin(phase)
    x, y = state[3], state[4]
    x, y = a * x - b * y + (1 - radius) * wave, b * x + a * y
    state[3], state[4] = x, y
    attack = drive - state[5]
    state[5] = drive
    state[6] += 1
    if speed == 0:
        return wave if model == "bow" else 0.6 * wave
    if model == "bow":
        # Velocity weakening in the slipping region of the friction curve.
        slip = 4 * (drive - x)
        contact = slip / (1 + slip * slip) - 4 * drive / (1 + 16 * drive * drive)
        boundary = pressure * min(1.0, 4 * speed) * (14 * contact + attack)
    elif model == "reed":
        # A pressure-dependent reed opening clips the positive excursion.
        opening = max(0.0, 1 - (1 + position) * x)
        boundary = speed * ((5 + 2 * pressure) * x * opening + attack)
    elif model == "flute":
        turbulence = white_sample(key, int(state[6]))
        jet = (5 + 3 * pressure) * x
        boundary = speed * (jet / (1 + jet * jet) + 0.04 * turbulence)
    else:
        opening = max(0.0, 0.5 + (1 + position) * x)
        boundary = speed * (12 * x * opening + attack)
    return wave + 0.4 * (math.tanh(boundary) - wave)
