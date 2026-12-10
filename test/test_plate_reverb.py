from pathlib import Path

import numpy as np
from test_effects import graph_input
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import effects


def test_plate_reverb_replays_the_delayed_stereo_tail_across_backends(
    tmp_path: Path,
) -> None:
    rate = 48000
    prepared = effects.prepare(
        effects.serial_graph(
            audio_effects.AttachmentScope.master,
            graph_input(),
            [
                audio_effects.PlateReverb(
                    name="room",
                    predelay_seconds=0.1,
                    dry_gain=0,
                    wet_gain=0.6,
                    decay=0.65,
                )
            ],
            rate,
        ),
        rate,
    )
    source = np.zeros((rate, 2))
    clock = np.arange(240) / rate
    source[4096:4336, 0] = 0.4 * np.sin(2 * np.pi * 710 * clock)
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=4336, ordinal=0, input="main")
    ]
    offline = effects.OfflineEffects(prepared, "native")
    fresh = offline.snapshot()
    expected = offline.advance({"main": source}, actions, 0, rate)
    np.testing.assert_array_equal(expected[:8000], 0)
    assert np.max(np.abs(expected[9200:18000]), axis=0).min() > 0.001
    assert np.max(np.abs(expected[17000:, 0] - expected[17000:, 1])) > 0.001

    split = 16003
    first = effects.OfflineEffects(prepared, "numpy")
    first.restore(fresh)
    head = first.advance({"main": source[:split]}, actions, 0, split)
    saved = effects.EffectSnapshot.model_validate_json(
        first.snapshot().model_dump_json()
    )
    restarted = effects.OfflineEffects(prepared, "native")
    restarted.restore(saved)
    tail = restarted.advance({"main": source[split:]}, [], split, rate)
    check_audio(
        tmp_path / "restored.wav", np.vstack([head, tail]), expected, atol=1e-10
    )

    live, replay, _ = callback_audio(prepared, {"main": source}, actions)
    check_audio(tmp_path / "live.wav", live, expected, atol=1e-10)
    np.testing.assert_array_equal(live, replay)
