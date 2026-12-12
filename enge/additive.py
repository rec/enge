"""Play additive profiles and a moving vowel through ordinary modular scores."""

import math

import numpy as np
from pydantic import BaseModel, Field
from ufor.envelfo import Envelope
from ufor.synth import SynthInstrumentScore

from .instruments import patch
from .partials import Partial


class Tone(BaseModel, frozen=True):
    """One partial shared across the two ends of a morph."""

    ratio: float = Field(gt=0)
    gain: float
    phase: float = Field(default=0, ge=0, lt=1)
    detune_cents: float = 0
    drift_cents: float = Field(default=0, ge=0)
    amplitude: Envelope | None = None
    pitch: Envelope | None = None
    end_ratio: float | None = Field(default=None, gt=0)
    end_gain: float | None = None


def profile(tracks: list[Partial], reference_hz: float, frame: int) -> dict[int, Tone]:
    """Extract one instant of the 48 kHz partial analysis as a playable profile."""
    if not math.isfinite(reference_hz) or reference_hz <= 0 or frame < 0:
        raise ValueError(
            "Expected a positive reference frequency and nonnegative frame"
        )
    tones = {}
    for i, track in enumerate(sorted(tracks, key=lambda p: p.frequency_hz), 1):
        phase = np.interp(frame, track.positions, track.phases) / math.tau
        tones[i] = Tone(
            ratio=track.frequency_hz / reference_hz,
            gain=float(np.interp(frame, track.positions, track.magnitudes)),
            phase=(phase + frame * track.frequency_hz / 48000 + 0.25) % 1,
        )
    return tones


def drawbars() -> SynthInstrumentScore:
    """Play three independently adjustable sine oscillators in octaves."""
    nodes: list[dict[str, object]] = [dict(name="key", kind="note_pitch")]
    controls = {"one": 0.5, "two": 0.25, "four": 0.125}
    for i, name in enumerate(controls):
        nodes.extend(
            [
                dict(name=f"{name}-hz", kind="pitch", base_hz="key", cents=1200 * i),
                dict(name=f"{name}-sine", kind="sine", frequency_hz=f"{name}-hz"),
                dict(name=f"{name}-level", kind="control", control=name),
                dict(
                    name=f"{name}-gain",
                    kind="affine",
                    input=f"{name}-level",
                    unit="gain",
                ),
                dict(
                    name=name, kind="product", input=f"{name}-sine", gain=f"{name}-gain"
                ),
            ]
        )
    return patch(
        "drawbars", "Three drawbars", nodes, _mix(nodes, list(controls)), controls
    )


def instrument(tones: dict[int, Tone]) -> SynthInstrumentScore:
    """Use positive partial IDs for odd/even grouping and morph identity."""
    if not tones or min(tones) < 1:
        raise ValueError("Supply at least one partial with positive IDs")
    nodes: list[dict[str, object]] = [dict(name="key", kind="note_pitch")]
    envelopes: dict[str, Envelope] = {}
    groups = {i % 2: "odd" if i % 2 else "even" for i in sorted(tones)}
    first, last = min(tones), max(tones)
    controls = {g: 1.0 for g in groups.values()}
    if len(tones) > 1:
        controls["tilt"] = 0.5
    if any(t.end_ratio is not None or t.end_gain is not None for t in tones.values()):
        controls["morph"] = 0
    for name in controls:
        nodes.append(dict(name=name, kind="control", control=name))
    for name in groups.values():
        nodes.append(dict(name=f"{name}-gain", kind="affine", input=name, unit="gain"))
    outputs = []
    for i, tone in sorted(tones.items()):
        name = f"p{i}"
        ratio: float | str = tone.ratio
        cents: float | str = tone.detune_cents
        if tone.end_ratio is not None:
            ratio = f"{name}-ratio"
            nodes.append(
                dict(
                    name=ratio,
                    kind="affine",
                    input="morph",
                    offset=tone.ratio,
                    scale=tone.end_ratio - tone.ratio,
                )
            )
        if tone.pitch is not None:
            key = f"{name}-pitch"
            envelopes[key] = tone.pitch
            cents = f"{name}-cents"
            nodes.append(dict(name=key, kind="generator", binding=key))
            nodes.append(
                dict(
                    name=cents,
                    kind="affine",
                    input=key,
                    scale=100,
                    offset=tone.detune_cents,
                    unit="cents",
                )
            )
        nodes.append(
            dict(
                name=name,
                kind="harmonic",
                frequency_hz="key",
                ratio=ratio,
                phase=tone.phase,
                detune_cents=cents,
                drift_cents=tone.drift_cents,
            )
        )
        gains: list[str | float] = [tone.gain, f"{groups[i % 2]}-gain"]
        if tone.end_gain is not None:
            gains[0] = f"{name}-gain"
            nodes.append(
                dict(
                    name=gains[0],
                    kind="affine",
                    input="morph",
                    offset=tone.gain,
                    scale=tone.end_gain - tone.gain,
                    unit="gain",
                )
            )
        if len(tones) > 1:
            weight = 2 * (i - first) / (last - first) - 1
            gains.append(f"{name}-tilt")
            nodes.append(
                dict(
                    name=gains[-1],
                    kind="affine",
                    input="tilt",
                    scale=2 * weight,
                    offset=1 - weight,
                    unit="gain",
                )
            )
        if tone.amplitude is not None:
            key = f"{name}-amplitude"
            envelopes[key] = tone.amplitude
            nodes.append(dict(name=key, kind="generator", binding=key))
            gains.append(f"{name}-envelope")
            nodes.append(dict(name=gains[-1], kind="affine", input=key, unit="gain"))
        signal = name
        for j, gain in enumerate(gains):
            output = f"{name}-level-{j}"
            nodes.append(dict(name=output, kind="product", input=signal, gain=gain))
            signal = output
        outputs.append(signal)
    return patch(
        "additive",
        "Additive profile",
        nodes,
        _mix(nodes, outputs),
        controls,
        envelopes=envelopes,
    )


def vowel() -> SynthInstrumentScore:
    """Move from ah through ee to oo over sixteen sines and breath noise."""
    nodes: list[dict[str, object]] = [dict(name="key", kind="note_pitch")]
    sources = []
    for i in range(1, 17):
        name = f"h{i}"
        nodes.append(dict(name=name, kind="harmonic", frequency_hz="key", ratio=i))
        sources.append(f"{name}-level")
        nodes.append(dict(name=sources[-1], kind="product", input=name, gain=0.3 / i))
    nodes.extend(
        [
            dict(name="air", kind="noise"),
            dict(name="breath", kind="control", control="aspiration"),
            dict(name="amount", kind="affine", input="breath", scale=0.2, unit="gain"),
            dict(name="aspiration", kind="product", input="air", gain="amount"),
            dict(name="vowel", kind="control", control="vowel"),
            dict(name="weight", kind="affine", input="vowel", unit="gain"),
        ]
    )
    sound = _mix(nodes, [*sources, "aspiration"])
    outputs = []
    for i, (ah, ee, oo, width, gain) in enumerate(_FORMANTS, 1):
        # A quadratic through 0, 0.5 and 1 keeps the transition smooth at ee.
        quadratic = 2 * (ah + oo - 2 * ee)
        name = f"f{i}"
        nodes.extend(
            [
                dict(
                    name=f"{name}-slope",
                    kind="affine",
                    input="vowel",
                    scale=quadratic,
                    offset=oo - ah - quadratic,
                ),
                dict(
                    name=f"{name}-delta",
                    kind="product",
                    input=f"{name}-slope",
                    gain="weight",
                ),
                dict(
                    name=f"{name}-hz",
                    kind="affine",
                    input=f"{name}-delta",
                    offset=ah,
                    unit="hz",
                ),
                dict(
                    name=name,
                    kind="formant",
                    input=sound,
                    frequency_hz=f"{name}-hz",
                    bandwidth_hz=width,
                ),
                dict(name=f"{name}-level", kind="product", input=name, gain=gain),
            ]
        )
        outputs.append(f"{name}-level")
    return patch(
        "vowel",
        "Singing vowels",
        nodes,
        _mix(nodes, outputs),
        {"vowel": 0, "aspiration": 0},
    )


def _mix(nodes: list[dict[str, object]], signals: list[str]) -> str:
    total = signals[0]
    for signal in signals[1:]:
        name = f"mix-{signal}"
        nodes.append(dict(name=name, kind="sum", a=total, b=signal))
        total = name
    return total


_FORMANTS = [
    (800, 300, 350, 90, 1.0),
    (1200, 2300, 800, 120, 0.7),
    (2500, 3000, 2400, 180, 0.45),
]
