"""Playable 48 kHz scores. Save the returned uFor document to keep the sound."""

from math import log2

from ufor.control import Polarity
from ufor.envelfo import Envelope
from ufor.samples.processing import ModalMode
from ufor.synth import SynthInstrumentScore


def patch(
    name: str,
    title: str,
    modules: list[dict[str, object]],
    output: str,
    controls: dict[str, float] | None = None,
    *,
    envelopes: dict[str, Envelope] | None = None,
    release_seconds: float = 0.1,
) -> SynthInstrumentScore:
    """Play one independent mono patch per note, routed equally to both channels."""
    voice: dict[str, object] = {
        "mapping": {"lowest_key": 0, "highest_key": 127, "reference_pitch_hz": 440},
        "modular": {"modules": modules, "outputs": {"mono": output}},
        "envelope": {
            "segments": [{"duration": 0, "to": 1}],
            "release": [{"duration": f"{release_seconds} s", "to": 0}],
        },
    }
    if envelopes:
        voice["envelfos"] = envelopes
        voice["bindings"] = [
            dict(name=n, kind="envelfo", reference=n) for n in envelopes
        ]
        voice["modulation"] = {
            "sources": [
                dict(
                    name=n,
                    scope=e.scope,
                    minimum=-1 if e.polarity == Polarity.bipolar else 0,
                    maximum=1,
                )
                for n, e in envelopes.items()
            ]
        }
    return _score(
        name,
        title,
        voice,
        {k: {"default": v} for k, v in (controls or {}).items()},
    )


def phase_distortion() -> SynthInstrumentScore:
    """Sweep a bent sine between harmonics with the resonance control."""
    return patch(
        "phase",
        "Phase distortion",
        [
            dict(name="key", kind="note_pitch"),
            dict(name="shape", kind="control", control="shape"),
            dict(name="point", kind="affine", input="shape", scale=0.9, offset=0.05),
            dict(name="cycle", kind="sine", frequency_hz="key"),
            dict(name="curve", kind="control", control="curve"),
            dict(name="amount", kind="affine", input="curve", scale=0.045, unit="gain"),
            dict(name="motion", kind="product", input="cycle", gain="amount"),
            dict(name="bend", kind="sum", a="point", b="motion"),
            dict(name="depth", kind="control", control="depth"),
            dict(name="sweep", kind="control", control="resonance"),
            dict(name="multiple", kind="affine", input="sweep", scale=7, offset=1),
            dict(
                name="voice",
                kind="phase_distortion",
                frequency_hz="key",
                breakpoint="bend",
                depth="depth",
                resonance="multiple",
            ),
        ],
        "voice",
        {"shape": 0.2, "curve": 0.0, "depth": 1.0, "resonance": 0.0},
    )


def stochastic(
    *, free: bool = False, gaussian: bool = False, points: int = 2
) -> SynthInstrumentScore:
    """Move a triangle's breakpoints, optionally letting its period wander."""
    return patch(
        "stochastic",
        "Wandering breakpoints",
        [
            dict(name="key", kind="note_pitch"),
            dict(name="amplitude", kind="control", control="amplitude"),
            dict(name="timing", kind="control", control="timing"),
            dict(
                name="voice",
                kind="stochastic",
                frequency_hz="key",
                amplitude_drift="amplitude",
                time_drift="timing",
                free=free,
                gaussian=gaussian,
                points=points,
            ),
        ],
        "voice",
        {"amplitude": 0.1, "timing": 0.1},
    )


def struck(modes: list[ModalMode], reference_key: int = 69) -> SynthInstrumentScore:
    """Excite fitted or hand-written modes with a short white noise burst."""
    if not modes:
        raise ValueError("No decaying resonances found in the strike")
    if not 0 <= reference_key <= 127:
        raise ValueError("Reference key must be in 0..127")
    tune = {"name": "modal_bank", "parameter": "transpose_cents"}
    damp = {"name": "modal_bank", "parameter": "damping"}
    routes = []
    for name, target, unit, points in (
        ("key", tune, "cents", [(k, (k - reference_key) * 100) for k in (0, 127)]),
        ("bend", tune, "cents", [(-1, -200), (1, 200)]),
        ("pressure", damp, "ratio", [(0, 0), (1, 1)]),
    ):
        routes.append(
            dict(
                name=name,
                source=name,
                target=target,
                unit=unit,
                operation="add",
                points=[dict(input=x, amount=y) for x, y in points],
            )
        )
    return _score(
        "struck",
        "Struck resonances",
        {
            "mapping": {"lowest_key": 0, "highest_key": 127, "pitch_tracking": False},
            "noise": "white",
            "processing": {"modal_bank": {"modes": modes}, "volume_db": -18},
            "envelope": {
                "segments": [{"duration": 0, "to": 1}, {"duration": "1 ms", "to": 0}],
                "release": [{"duration": 0, "to": 0}],
            },
            "bindings": [
                {"name": "key", "kind": "key"},
                *[
                    dict(name=k, kind="control", control=k)
                    for k in ("pressure", "bend")
                ],
            ],
            "modulation": {
                "parameters": [
                    dict(
                        target=tune,
                        unit="cents",
                        scope="voice",
                        minimum=-12700,
                        maximum=12700,
                        default=0,
                    ),
                    dict(
                        target=damp,
                        unit="ratio",
                        scope="voice",
                        minimum=0,
                        maximum=1,
                        default=0,
                    ),
                ],
                "sources": [
                    dict(name="key", scope="voice", minimum=0, maximum=127),
                    dict(name="bend", scope="trigger", minimum=-1, maximum=1),
                    dict(name="pressure", scope="trigger", minimum=0, maximum=1),
                ],
                "routes": routes,
            },
        },
        {"pressure": {}, "bend": {"polarity": "bipolar"}},
    )


def vector(
    cycles: list[list[float]] | None = None,
    samples: list[float] | None = None,
    reference_hz: float = 440,
) -> SynthInstrumentScore:
    """Crossfade four harmonics, or a sine, scanned cycles, frozen grains and noise."""
    modules: list[dict[str, object]] = [
        dict(name="key", kind="note_pitch"),
        dict(name="a", kind="sine", frequency_hz="key"),
    ]
    for axis in ("x", "y"):
        modules.extend(
            [
                dict(name=axis, kind="control", control=axis),
                dict(name=f"{axis}-gain", kind="affine", input=axis, unit="gain"),
                dict(
                    name=f"{axis}-inverse",
                    kind="affine",
                    input=axis,
                    unit="gain",
                    offset=1,
                    scale=-1,
                ),
            ]
        )
    if cycles is None and samples is None:
        for i, k in enumerate("bcd", 2):
            modules.extend(
                [
                    dict(
                        name=f"{k}-hz",
                        kind="pitch",
                        base_hz="key",
                        cents=1200 * log2(i),
                    ),
                    dict(name=k, kind="sine", frequency_hz=f"{k}-hz"),
                ]
            )
    elif cycles is not None and samples is not None:
        modules.extend(
            [
                dict(
                    name="b",
                    kind="wavetable",
                    cycles=cycles,
                    position="y",
                    frequency_hz="key",
                ),
                dict(
                    name="c",
                    kind="granular",
                    samples=samples,
                    reference_hz=reference_hz,
                    frequency_hz="key",
                    position="x",
                    freeze=1,
                ),
                dict(name="d", kind="noise"),
            ]
        )
    else:
        raise ValueError("Supply both wavetable cycles and grain samples")
    for a, b, out, axis in (
        ("a", "b", "lower", "x"),
        ("c", "d", "upper", "x"),
        ("lower", "upper", "out", "y"),
    ):
        modules.extend(
            [
                dict(name=f"{a}-mix", kind="product", input=a, gain=f"{axis}-inverse"),
                dict(name=f"{b}-mix", kind="product", input=b, gain=f"{axis}-gain"),
                dict(name=out, kind="sum", a=f"{a}-mix", b=f"{b}-mix"),
            ]
        )
    return patch("vector", "Four corners", modules, "out", {"x": 0.5, "y": 0.5})


def _score(
    name: str,
    title: str,
    voice: dict[str, object],
    controls: dict[str, dict[str, object]],
) -> SynthInstrumentScore:
    return SynthInstrumentScore.model_validate(
        {
            "name": name,
            "title": title,
            "kind": "synth_instrument",
            "timebases": [
                dict(name="output", kind="physical", rate={"numerator": 48000})
            ],
            "inputs": [
                dict(
                    name="performance",
                    stream=dict(
                        family="event",
                        timebase="output",
                        kinds=["trigger", "release", "control_change"],
                    ),
                    binding={"performance": True},
                )
            ],
            "outputs": [
                dict(
                    name="audio",
                    stream=dict(
                        family="sampled",
                        quantity="audio_amplitude",
                        unit="full_scale",
                        timebase="output",
                        channels=["left", "right"],
                    ),
                    binding={"audio": True},
                )
            ],
            "body": {
                "controls": controls,
                "voices": [
                    {
                        "name": name,
                        "channels": [
                            dict(input="mono", output=c, gain=1)
                            for c in ("left", "right")
                        ],
                        **voice,
                    }
                ],
            },
        }
    )
