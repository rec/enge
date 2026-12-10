from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_follower import follower_graph
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import effects


@pytest.mark.parametrize("detector_latency", [0, 48], ids=["direct", "aligned"])
def test_audio_detector_hold_reads_the_current_sample_and_resumes_live_tracking(
    tmp_path: Path, detector_latency: int
) -> None:
    rate = 48000
    raw = follower_graph().model_dump(mode="json")
    raw["processors"][1].update(
        attack_seconds=0, release_seconds=0, sample_and_hold=True
    )
    if detector_latency:
        raw["processors"].append({"kind": "waveshaper", "name": "latency", "mix": 0})
        raw["connections"][1]["source"] = {"kind": "processor", "processor": "latency"}
        raw["connections"].append(
            {
                "processor": "latency",
                "port": "input",
                "source": {"kind": "input", "input": "detector"},
            }
        )
    prepared = effects.prepare(audio_effects.EffectGraph.model_validate(raw), rate)
    assert prepared.latency_frames == detector_latency
    frames = np.arange(rate)
    source = 0.1 * np.column_stack(
        [np.sin(2 * np.pi * frames / 100), np.cos(2 * np.pi * frames / 110)]
    )
    source[43003:] = 0
    key = np.select(
        [frames < 9051, frames < 14501, frames < 25003, frames < 33001],
        [0.2, 0.75, 0.4, 0.7],
        default=0,
    )
    level = key.copy()
    level[9051:25003] = 0.75
    level[25003:36501] = 0.7
    expected = source * (10 ** ((-60 + 60 * level) / 20))[:, None]
    if detector_latency:
        expected = np.pad(expected[:-detector_latency], ((detector_latency, 0), (0, 0)))
    inputs = {"main": source, "detector": np.column_stack([key / 2, -key])}
    actions: list[audio_effects.EffectAction] = [
        audio_effects.CaptureAction(tick=9051, ordinal=0, processor="level"),
        audio_effects.CaptureReleaseAction(tick=25003, ordinal=0, processor="level"),
        audio_effects.CaptureAction(tick=25003, ordinal=1, processor="level"),
        audio_effects.InputEndAction(tick=33001, ordinal=0, input="detector"),
        audio_effects.CaptureReleaseAction(tick=36501, ordinal=0, processor="level"),
        audio_effects.InputEndAction(tick=43003, ordinal=0, input="main"),
    ]
    backends: list[tuple[Literal["numpy", "native"], Literal["numpy", "native"]]] = [
        ("numpy", "native"),
        ("native", "numpy"),
    ]
    split = 9070 if detector_latency else 23523
    for origin, target in backends:
        renderer = effects.OfflineEffects(prepared, origin)
        head = renderer.advance(
            {n: a[:split] for n, a in inputs.items()}, actions[:1], 0, split
        )
        resumed = effects.OfflineEffects(prepared, target)
        resumed.restore(
            effects.EffectSnapshot.model_validate_json(
                renderer.snapshot().model_dump_json()
            )
        )
        tail = resumed.advance(
            {n: a[split:] for n, a in inputs.items()}, actions[1:], split, rate
        )
        assert resumed.drained
        check_audio(tmp_path / f"held-{origin}.wav", np.vstack([head, tail]), expected)
    actual, replay, drained = callback_audio(prepared, inputs, actions)
    assert drained
    check_audio(tmp_path / "held-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)
