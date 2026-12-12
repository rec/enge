from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_modular import instrument, note, render_voice
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.events import ControlChange, Release
from ufor.modular import ModularScore
from ufor.samples.instrument import SampleInstrumentScore

from enge import resonators, sample_instrument
from enge.modular import render_stream


def test_hard_and_soft_strikes_match_the_sampler_bank(tmp_path: Path) -> None:
    # Equal impulse area, different contact times. The broad strike excites
    # this upper mode less strongly.
    strikes = np.zeros((48, 2))
    strikes[0, 0] = 1
    strikes[:, 1] = 1 / 48
    document = sample_score(frames=48).model_dump(mode="json")
    slot = document["body"]["slots"][0]
    del slot["channels"][1]
    slot["processing"] = {
        "modal_bank": {
            "modes": [{"frequency_hz": 880, "gain": 1, "decay_seconds": 0.5}]
        }
    }
    sampled = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(document), {"asset": strikes}
    )
    trace = sample_instrument.prepare_trace(sampled, [note()], seed=0)
    expected = sample_instrument.OfflineSampler(sampled).advance(
        list(trace.actions), 0, 48000
    )
    assert np.linalg.norm(expected[:, 1]) < np.linalg.norm(expected[:, 0]) / 4
    score = ModularScore.model_validate(
        {
            "name": "hammer",
            "title": "Hammer contact time",
            "body": {
                "inputs": ["strike"],
                "end_frame": 48000,
                "modules": [
                    dict(name="strike", kind="audio_input", port="strike"),
                    dict(
                        name="body",
                        kind="modal_resonator",
                        input="strike",
                        frequency_hz=880,
                        decay_seconds=0.5,
                    ),
                ],
                "outputs": {"out": "body"},
            },
        }
    )
    for backend in ("numpy", "native"):
        played = np.column_stack(
            [
                render_stream(
                    score, 48000, {"strike": np.pad(x, (0, 47952))}, backend=backend
                )["out"]
                for x in strikes.T
            ]
        )
        check_audio(tmp_path / f"hammer-{backend}.wav", played, expected)


@pytest.mark.parametrize("position", [0.0, 1.0])
def test_drum_strike_gains_are_set_at_impact(tmp_path: Path, position: float) -> None:
    start = note(hz=200).model_copy(update={"controls": {"position": position}})
    change = ControlChange(
        tick=751,
        ordinal=1,
        control="position",
        part="main",
        scope="trigger",
        trigger_id="a",
        value=1 - position,
    )
    samples = render_voice(resonators.instrument("drum"), [start, change], 1303)
    time = np.arange(48000) / 48000
    expected = np.zeros(48000)
    gains = [0.19, 0.35, 0.23, 0.07] if position else [0.6, 0, 0, 0.24]
    for hz, decay, gain in zip(
        [200, 318, 428, 460], [0.5, 0.36, 0.19, 0.16], gains, strict=True
    ):
        expected += gain * np.cos(2 * np.pi * hz * time) * 0.001 ** (time / decay)
    check_audio(tmp_path / "drum.wav", samples, np.column_stack([expected, expected]))


@pytest.mark.parametrize(
    ("body", "source"), [("bell", "sine"), ("marimba", "friction")]
)
def test_sustained_excitation_stops_before_the_modes(
    tmp_path: Path,
    body: Literal["bell", "marimba"],
    source: Literal["sine", "friction"],
) -> None:
    score = resonators.instrument(body, source)
    samples = render_voice(
        score,
        [
            note(hz=220),
            Release(tick=12000, ordinal=1, part="main", trigger_id="a"),
            ControlChange(
                tick=20000,
                ordinal=2,
                part="main",
                control="damping",
                scope="trigger",
                trigger_id="a",
                value=1,
            ),
        ],
        13001,
    )
    assert np.max(np.abs(samples[12100:14000])) > 1e-4
    assert np.linalg.norm(samples[44000:]) < np.linalg.norm(samples[14000:18000]) * 0.01
    check_audio(tmp_path / "ring.wav", samples[:, :1], samples[:, 1:])


def test_mode_crossing_nyquist_stays_silent_when_retuned(tmp_path: Path) -> None:
    score = instrument(
        [
            dict(name="hit", kind="note_on"),
            dict(name="control", kind="control", control="speed"),
            dict(
                name="frequency",
                kind="affine",
                input="control",
                unit="hz",
                scale=23780,
                offset=220,
            ),
            dict(
                name="mode",
                kind="modal_resonator",
                input="hit",
                frequency_hz="frequency",
                decay_seconds=1,
            ),
        ],
        "mode",
    )
    samples = render_voice(
        score,
        [
            note(),
            ControlChange(
                tick=1033,
                ordinal=1,
                scope="part",
                part="main",
                control="speed",
                value=1,
            ),
            ControlChange(
                tick=1034,
                ordinal=2,
                scope="part",
                part="main",
                control="speed",
                value=0,
            ),
        ],
        1034,
    )
    expected = np.zeros_like(samples)
    time = np.arange(1033) / 48000
    expected[:1033, 0] = np.cos(2 * np.pi * 220 * time) * 0.001**time
    check_audio(tmp_path / "nyquist.wav", samples, expected)
