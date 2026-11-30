from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_dynamic_synth import change, onset
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.events import KeyPressure
from ufor.samples import instrument

from enge import live, sample_instrument


@pytest.mark.parametrize("backend", ["numpy", "native", "live"])
@pytest.mark.parametrize("location", ["instrument", "slot"])
def test_live_lfo_modulation_preserves_phase_and_onset_through_restore(
    tmp_path: Path, backend: Literal["numpy", "native", "live"], location: str
) -> None:
    rate = 48000
    audible = 4800
    raw = sample_score(frames=audible).model_dump(mode="json")
    raw["body"]["settings"]["controls"] = {"speed": {}, "amount": {}}
    raw["body"]["settings"]["key_pressure_control"] = "amount"
    raw["inputs"][0]["stream"]["kinds"].append("key_pressure")
    rate_target = {"name": "envelfo-motion", "parameter": "rate"}
    depth_target = {"name": "envelfo-motion", "parameter": "depth"}
    amplitude_target = {"name": "processing", "parameter": "amplitude"}
    settings = (
        raw["body"]["settings"] if location == "instrument" else raw["body"]["slots"][0]
    )
    settings.update(
        envelfos={
            "motion": {
                "kind": "lfo",
                "scope": "voice",
                "shape": "triangle",
                "rate": 240,
                "phase": "1/8",
                "center": 0.25,
                "depth": 0.25,
                "delay": "1/400 s",
                "fade_in": "1/100 s",
            }
        },
        bindings=[
            {
                "kind": "control",
                "name": "speed",
                "control": "speed",
                "smoothing": "1/6000 s",
            },
            {"kind": "control", "name": "amount", "control": "amount", "smoothing": 0},
            {"kind": "envelfo", "name": "motion", "reference": "motion"},
        ],
        modulation={
            "sources": [
                {"name": "speed", "scope": "part", "minimum": 0, "maximum": 1},
                {"name": "amount", "scope": "trigger", "minimum": 0, "maximum": 1},
                {"name": "motion", "scope": "voice", "minimum": -1, "maximum": 1},
            ],
            "parameters": [
                {
                    "target": target,
                    "unit": unit,
                    "scope": "voice",
                    "minimum": 0,
                    "maximum": maximum,
                    "default": default,
                }
                for target, unit, maximum, default in (
                    (rate_target, "hz", 240, 240),
                    (depth_target, "ratio", 0.25, 0.25),
                    (amplitude_target, "ratio", 1, 1),
                )
            ],
            "routes": [
                {
                    "name": name,
                    "source": name,
                    "target": target,
                    "unit": unit,
                    "operation": operation,
                    "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": end}],
                }
                for name, target, unit, operation, end in (
                    ("speed", rate_target, "hz", "add", -240),
                    ("amount", depth_target, "ratio", "add", -0.25),
                    ("motion", amplitude_target, "ratio", "multiply", 1),
                )
            ]
            + [
                {
                    "name": "motion-again",
                    "source": "motion",
                    "target": amplitude_target,
                    "unit": "ratio",
                    "operation": "multiply",
                    "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 1}],
                }
            ],
        },
    )
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(
        document, {"asset": np.tile([0.2, 0.1], (audible, 1))}
    )
    notes = [
        (0, 0, "first", "main", 69),
        (181, 0, "overlap-before", "main", 69),
        (181, 2, "overlap-after", "main", 69),
        (181, 3, "other-key", "main", 70),
        (181, 4, "other-part", "other", 69),
    ]
    events = [
        *(
            onset(t, n, p, pitch=440).model_copy(
                update={"ordinal": o, "key": k, "controls": {}}
            )
            for t, o, n, p, k in notes
        ),
        change(53, 1, "speed", scope="part"),
        KeyPressure(tick=181, ordinal=1, part="main", key=69, value=1),
        change(299, 0, "speed", scope="part"),
        KeyPressure(tick=389, ordinal=0, part="main", key=69, value=0),
    ]
    actions = sample_instrument.prepare_trace(
        prepared,
        sorted(events, key=lambda e: (e.tick, e.ordinal)),
        seed=0,
    ).actions
    actual = np.empty((rate, 2))
    replay = np.empty_like(actual)
    if backend == "live":
        engine = live.NativeLiveEngine(
            {"sample": sample_instrument.PersistentSampler(prepared)}, 8192
        )

        def render(output: np.ndarray, start: int, end: int) -> None:
            selected = [a for a in actions if start <= a.tick < end]
            engine.advance_into({"sample": selected}, [], start, end, output[start:end])

        snapshot, restore = engine.snapshot, engine.restore
    else:
        sampler = sample_instrument.OfflineSampler(prepared, backend)

        def render(output: np.ndarray, start: int, end: int) -> None:
            selected = [a for a in actions if start <= a.tick < end]
            output[start:end] = sampler.advance(selected, start, end)

        def snapshot() -> sample_instrument.SamplerSnapshot:
            return sample_instrument.SamplerSnapshot.model_validate_json(
                sampler.snapshot().model_dump_json()
            )

        restore = sampler.restore

    render(actual, 0, 57)
    saved = snapshot()
    for start, end in pairwise(
        [57, 181, 182, 250, 389, 809, *range(4096, rate, 4096), rate]
    ):
        render(actual, start, end)
        if end == 250:
            mid_fade = snapshot()
    restore(saved)
    for start, end in pairwise([57, 58, 61, 201, *range(997, rate, 997), rate]):
        render(replay, start, end)
    np.testing.assert_allclose(replay[57:], actual[57:], rtol=0, atol=2e-12)
    restore(mid_fade)
    for start, end in pairwise([250, 251, *range(8189, rate, 8189), rate]):
        render(replay, start, end)
    np.testing.assert_allclose(replay[250:], actual[250:], rtol=0, atol=2e-12)

    expected = np.zeros_like(actual)
    age = np.arange(audible)
    weight = np.clip((age - 120) / 480, 0, 1)
    for onset_frame, _, _, part, key in notes:
        frame = onset_frame + age
        pressure = np.clip((frame - 53) / 8, 0, 1) - np.clip((frame - 299) / 8, 0, 1)
        hz = 240 * (1 - pressure) if part == "main" else np.full(audible, 240)
        phase = (0.125 + np.r_[0, np.cumsum(hz[:-1] / rate)]) % 1
        depth = (
            np.where((frame >= 181) & (frame < 389), 0.0, 0.25)
            if (part, key) == ("main", 69)
            else 0.25
        )
        wave = 1 - 4 * np.abs(phase - 0.5)
        gain = 1 + weight * (0.25 + depth * wave - 1)
        expected[onset_frame : onset_frame + audible] += gain[:, None] ** 2 * [
            0.2,
            0.15,
        ]
    check_audio(tmp_path / f"live-lfo-{location}-{backend}.wav", actual, expected)
