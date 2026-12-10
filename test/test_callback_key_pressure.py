from copy import deepcopy
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.events import KeyPressure, PerformanceEvent, Trigger
from ufor.samples.instrument import SampleInstrumentScore

from enge import live, sample_instrument


@pytest.mark.parametrize("backend", ["numpy", "native", "live"])
def test_callback_pressure_uses_its_own_key_and_the_lfo_rate_onset_offset(
    backend: Literal["numpy", "native", "live"],
    tmp_path: Path,
) -> None:
    rate = 48000
    raw = sample_score(frames=rate).model_dump(mode="json")
    raw["inputs"][0]["stream"]["kinds"].append("key_pressure")
    settings = raw["body"]["settings"]
    settings["controls"] = {"pressure": {}}
    settings["key_pressure_control"] = "pressure"
    settings["envelfos"] = {
        "wobble": {"kind": "lfo", "shape": "triangle", "rate": 0, "phase": "1/4"}
    }
    settings["bindings"] = [
        {
            "kind": "control",
            "name": "pressure",
            "control": "pressure",
            "smoothing": 0,
            "callback": {"points": [0, 1]},
        },
        {"kind": "envelfo", "name": "wobble", "reference": "wobble"},
    ]
    speed = {"name": "envelfo-wobble", "parameter": "rate"}
    depth = {"name": "envelfo-wobble", "parameter": "depth"}
    volume = {"name": "processing", "parameter": "amplitude"}
    settings["modulation"] = {
        "sources": [
            {"name": "pressure", "scope": "trigger", "minimum": 0, "maximum": 1},
            {"name": "wobble", "scope": "voice", "minimum": -1, "maximum": 1},
        ],
        "parameters": [
            {
                "target": speed,
                "scope": "voice",
                "unit": "hz",
                "minimum": 0,
                "maximum": 24,
                "default": 0,
            },
            {
                "target": depth,
                "scope": "voice",
                "unit": "ratio",
                "minimum": 0,
                "maximum": 1,
                "default": 1,
            },
            {
                "target": volume,
                "scope": "voice",
                "unit": "ratio",
                "minimum": 0,
                "maximum": 2,
                "default": 1,
            },
        ],
        "routes": [
            {
                "name": "rate",
                "source": "pressure",
                "target": speed,
                "unit": "hz",
                "operation": "add",
                "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 24}],
            },
            {
                "name": "depth",
                "source": "pressure",
                "target": depth,
                "unit": "ratio",
                "operation": "add",
                "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": -0.5}],
            },
            {
                "name": "amplitude",
                "source": "wobble",
                "target": volume,
                "unit": "ratio",
                "operation": "multiply",
                "points": [{"input": -1, "amount": 0}, {"input": 1, "amount": 2}],
            },
        ],
    }
    base = raw["body"]["slots"][0]
    raw["body"]["slots"] = []
    for key, channel in ((60, "left"), (61, "right")):
        slot = deepcopy(base)
        slot["name"] = channel
        slot["mapping"] = {
            "lowest_key": key,
            "highest_key": key,
            "pitch_tracking": False,
        }
        slot["channels"] = [
            {"input": source, "output": channel, "gain": 1} for source in ("a", "b")
        ]
        raw["body"]["slots"].append(slot)
    sample = np.tile([0.125, 0], (rate, 1))
    prepared = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(raw), {"asset": sample}
    )
    events: list[PerformanceEvent] = [
        KeyPressure(tick=30, ordinal=0, part="main", key=60, value=0.25),
        Trigger(tick=256, ordinal=0, part="main", trigger_id="left", key=60),
        KeyPressure(tick=639, ordinal=0, part="main", key=60, value=1),
        KeyPressure(tick=700, ordinal=0, part="main", key=61, value=0.25),
        Trigger(tick=940, ordinal=0, part="main", trigger_id="right", key=61),
        KeyPressure(tick=1019, ordinal=0, part="main", key=61, value=0.75),
        KeyPressure(tick=1390, ordinal=0, part="main", key=60, value=0),
        KeyPressure(tick=1700, ordinal=0, part="main", key=61, value=0),
    ]
    actions = sample_instrument.prepare_trace(prepared, events, seed=0).actions
    if backend != "live":
        renderer = sample_instrument.OfflineSampler(prepared, backend)
    else:
        engine = live.NativeLiveEngine(
            {"sample": sample_instrument.PersistentSampler(prepared)}, 256
        )
    actual = np.zeros((rate, 2))
    for start in range(0, rate, 256):
        end = min(start + 256, rate)
        batch = [a for a in actions if start <= a.tick < end]
        if backend == "live":
            saved_live = engine.snapshot() if start == 768 else None
            engine.advance_into({"sample": batch}, [], start, end, actual[start:end])
            if saved_live is not None:
                replay = np.empty_like(actual[start:end])
                engine.restore(saved_live)
                engine.advance_into({"sample": batch}, [], start, end, replay)
                np.testing.assert_array_equal(replay, actual[start:end])
        elif start == 768:
            actual[start:1000] = renderer.advance(batch, start, 1000, callback_end=end)
            saved = sample_instrument.SamplerSnapshot.model_validate_json(
                renderer.snapshot().model_dump_json()
            )
            tail = renderer.advance([], 1000, end)
            renderer = sample_instrument.OfflineSampler(prepared, backend)
            renderer.restore(saved)
            actual[1000:end] = renderer.advance([], 1000, end)
            np.testing.assert_array_equal(actual[1000:end], tail)
        else:
            actual[start:end] = renderer.advance(batch, start, end, callback_end=end)
    expected = np.zeros_like(actual)
    for channel, onset, ticks, values in (
        (0, 256, [0, 30, 512, 639, 1280, 1390], [0, 0.25, 0.25, 1, 1, 0]),
        (1, 940, [512, 700, 768, 1019, 1536, 1700], [0, 0.25, 0.25, 0.75, 0.75, 0]),
    ):
        frames = np.arange(onset, rate)
        pressure = np.interp(frames, ticks, values)
        rate_frames = np.where(frames < 1024, frames - onset % 256, frames)
        step = 24 * np.interp(rate_frames, ticks, values) / rate
        phase = (0.25 + np.r_[0, np.cumsum(step[:-1])]) % 1
        triangle = 1 - 4 * np.abs(phase - 0.5)
        expected[onset:, channel] = 0.125 * (1 + triangle * (1 - 0.5 * pressure))
    # The float64 oracle checks the onset offset and per-key isolation.
    # The callback ramp accumulates in float32 before integration.
    check_audio(tmp_path / "per-key-pressure.wav", actual, expected, atol=3e-8)
