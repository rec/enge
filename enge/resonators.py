"""Play a set of independently excited modes in a modular voice."""

from math import log2
from typing import Literal

from ufor.synth import SynthInstrumentScore

from .instruments import patch


def instrument(
    body: Literal["bell", "marimba", "drum"],
    excitation: Literal["strike", "sine", "friction"] = "strike",
) -> SynthInstrumentScore:
    """Interpolate strike gains at the input, so old energy keeps ringing."""
    controls = {"position": 0.0, "size": 0.5, "damping": 0.0}
    nodes: list[dict[str, object]] = [dict(name="pitch", kind="note_pitch")]
    nodes.extend(
        dict(name=k, kind="control", control=k, scope="trigger") for k in controls
    )
    nodes.extend(
        [
            dict(
                name="shift",
                kind="affine",
                input="size",
                scale=-2400,
                offset=1200,
                unit="cents",
            ),
            dict(name="root", kind="pitch", base_hz="pitch", cents="shift"),
        ]
    )
    if excitation == "strike":
        nodes.extend(
            [
                dict(name="attack", kind="note_on"),
                dict(name="exciter", kind="affine", input="attack"),
            ]
        )
    else:
        if excitation == "sine":
            nodes.append(dict(name="source", kind="sine", frequency_hz="root"))
            gain = 0.00015
        elif excitation == "friction":
            nodes.append(dict(name="source", kind="noise"))
            gain = 0.01
        else:
            raise ValueError(f"Unknown modal excitation {excitation}")
        nodes.extend(
            [
                dict(name="held", kind="note_gate"),
                dict(
                    name="strength",
                    kind="affine",
                    input="held",
                    unit="gain",
                    scale=gain,
                ),
                dict(name="exciter", kind="product", input="source", gain="strength"),
            ]
        )
    output = "mode-0"
    for i, (ratio, seconds, centre, edge) in enumerate(_MODES[body]):
        nodes.extend(
            [
                dict(
                    name=f"weight-{i}",
                    kind="affine",
                    input="position",
                    unit="gain",
                    scale=edge - centre,
                    offset=centre,
                ),
                dict(
                    name=f"force-{i}",
                    kind="product",
                    input="exciter",
                    gain=f"weight-{i}",
                ),
                dict(
                    name=f"pitch-{i}",
                    kind="pitch",
                    base_hz="root",
                    cents=1200 * log2(ratio),
                ),
                dict(
                    name=f"decay-{i}",
                    kind="affine",
                    input="damping",
                    scale=seconds * (0.2 / ratio - 1),
                    offset=seconds,
                ),
                dict(
                    name=f"mode-{i}",
                    kind="modal_resonator",
                    input=f"force-{i}",
                    frequency_hz=f"pitch-{i}",
                    decay_seconds=f"decay-{i}",
                ),
            ]
        )
        if i:
            nodes.append(dict(name=f"sum-{i}", kind="sum", a=output, b=f"mode-{i}"))
            output = f"sum-{i}"
    return patch(body, body.title(), nodes, output, controls, release_seconds=1.5)


# Authored frequency ratio, time to decay by 60 dB, centre and edge gains.
_MODES = {
    "bell": [
        (1, 2.4, 0.5, 0.15),
        (2.4, 1.7, 0.23, 0.27),
        (3.1, 0.9, 0.09, 0.25),
        (4.5, 0.6, 0.05, 0.2),
    ],
    "marimba": [(1, 1.2, 0.67, 0.23), (4, 0.35, 0.16, 0.4), (10, 0.13, 0.03, 0.17)],
    "drum": [
        (1, 0.5, 0.6, 0.19),
        (1.59, 0.36, 0, 0.35),
        (2.14, 0.19, 0, 0.23),
        (2.3, 0.16, 0.24, 0.07),
    ],
}
