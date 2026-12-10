from pathlib import Path

import numpy as np
from test_effects import graph_input
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import effects


def test_distortion_replays_hysteresis_and_resampling_across_backends(
    tmp_path: Path,
) -> None:
    rate = 48000
    prepared = effects.prepare(
        effects.serial_graph(
            audio_effects.AttachmentScope.master,
            graph_input(),
            [
                audio_effects.HysteresisDistortion(
                    name="distortion",
                    input_gain=0.875,
                    depth=0.65,
                    tone=0.925,
                    stages=4,
                    mix=0.375,
                )
            ],
            rate,
        ),
        rate,
    )
    source = np.zeros((rate, 2))
    clock = np.arange(6144) / rate
    source[320:6464, 0] = 0.61 * np.sin(2 * np.pi * 937 * clock)
    source[320:6464, 1] = -0.37 * np.sin(2 * np.pi * 487 * clock)
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=6464, ordinal=0, input="main")
    ]
    offline = effects.OfflineEffects(prepared, "numpy")
    expected = offline.advance({"main": source}, actions, 0, rate)
    assert np.max(np.abs(expected[:128])) > 0.05
    assert np.max(np.abs(expected[640:6400] - source[640:6400])) > 0.05
    assert np.max(np.abs(expected[6464:8192])) > 0.001

    split = 4099
    first = effects.OfflineEffects(prepared, "numpy")
    head = first.advance({"main": source[:split]}, [], 0, split)
    saved = effects.EffectSnapshot.model_validate_json(
        first.snapshot().model_dump_json()
    )
    restored = effects.OfflineEffects(prepared, "native")
    restored.restore(saved)
    tail = restored.advance({"main": source[split:]}, actions, split, rate)
    check_audio(
        tmp_path / "restored.wav", np.vstack([head, tail]), expected, atol=1e-10
    )
    live, replay, _ = callback_audio(prepared, {"main": source}, actions)
    check_audio(tmp_path / "live.wav", live, expected, atol=1e-10)
    np.testing.assert_array_equal(live, replay)
