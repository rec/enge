from pathlib import Path
from typing import Literal

import numpy as np
from test_follower import follower_graph
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import effects


def test_pitch_tracker_controls_gain_holds_pitch_and_releases_to_fallback(
    tmp_path: Path,
) -> None:
    rate = 48000
    raw = follower_graph().model_dump(mode="json")
    raw["inputs"][1]["channels"] = ["mono"]
    raw["processors"][1] = {
        "kind": "pitch_tracker",
        "name": "level",
        "sample_and_hold": True,
    }
    prepared = effects.prepare(audio_effects.EffectGraph.model_validate(raw), rate)
    assert prepared.latency_frames == 0
    frames = np.arange(rate)
    phase = 2 * np.pi * frames / rate
    source = np.full((rate, 2), 0.1)
    source[45003:] = 0
    key = 0.3 * np.sin(220 * phase)
    key[12003:] = 0.3 * np.sin(440 * phase[12003:])
    key[32003:42007] = np.random.default_rng(42).uniform(-0.2, 0.2, 10004)
    key[42007:] = 0
    inputs = {"main": source, "detector": key[:, None]}
    actions: list[audio_effects.EffectAction] = [
        audio_effects.CaptureAction(tick=10901, ordinal=0, processor="level"),
        audio_effects.CaptureReleaseAction(tick=25003, ordinal=0, processor="level"),
        audio_effects.InputEndAction(tick=42007, ordinal=0, input="detector"),
        audio_effects.InputEndAction(tick=45003, ordinal=0, input="main"),
    ]
    reference = effects.OfflineEffects(prepared)
    expected = reference.advance(inputs, actions, 0, rate)
    assert reference.drained
    for window, hz in [
        (slice(300, 1800), 55),
        (slice(5000, 10000), 220),
        (slice(17000, 24000), 220),
        (slice(26500, 30500), 440),
        (slice(35500, 41500), 55),
        (slice(43000, 44000), 55),
    ]:
        normalized = (20 * np.log10(expected[window, 0] / 0.1) + 60) / 60
        np.testing.assert_allclose(55 + 1745 * normalized, hz, atol=1.5)
    split = 19313
    pairs: list[tuple[Literal["numpy", "native"], Literal["numpy", "native"]]] = [
        ("numpy", "native"),
        ("native", "numpy"),
    ]
    for origin, target in pairs:
        first = effects.OfflineEffects(prepared, origin)
        head = first.advance(
            {n: a[:split] for n, a in inputs.items()}, actions[:1], 0, split
        )
        resumed = effects.OfflineEffects(prepared, target)
        resumed.restore(
            effects.EffectSnapshot.model_validate_json(
                first.snapshot().model_dump_json()
            )
        )
        blocks = [head]
        for start in range(split, rate, 491):
            stop = min(start + 491, rate)
            blocks.append(
                resumed.advance(
                    {n: a[start:stop] for n, a in inputs.items()},
                    [a for a in actions if start <= a.tick < stop],
                    start,
                    stop,
                )
            )
        assert resumed.drained
        check_audio(tmp_path / f"tracker-{origin}.wav", np.vstack(blocks), expected)
    actual, replay, drained = callback_audio(prepared, inputs, actions)
    assert drained
    check_audio(tmp_path / "tracker-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)
