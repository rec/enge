from pathlib import Path

import numpy as np
from test_effects import graph_input
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import effects


def test_strings_returns_a_mono_tail_and_replays_its_resonator_state(
    tmp_path: Path,
) -> None:
    rate = 48000
    prepared = effects.prepare(
        effects.serial_graph(
            audio_effects.AttachmentScope.master,
            graph_input(),
            [audio_effects.SympatheticStrings(name="strings", count=2, wet=0.85)],
            rate,
        ),
        rate,
    )
    source = np.zeros((rate, 2))
    tone = 0.3 * np.sin(2 * np.pi * 34.6478 * np.arange(4608) / rate)
    source[:4608] = np.column_stack((tone, -tone))
    source[10000:14608] = np.column_stack((tone, tone))
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=14608, ordinal=0, input="main")
    ]
    offline = effects.OfflineEffects(prepared, "numpy")
    expected = offline.advance({"main": source}, actions, 0, rate)
    wet = expected - source
    np.testing.assert_allclose(wet[:10000], 0, rtol=0, atol=1e-8)
    np.testing.assert_allclose(wet[:, 0], wet[:, 1], rtol=0, atol=1e-12)
    assert np.max(np.abs(wet[23500:25000])) > 1e-4
    assert not offline.drained

    split = 18033
    first = effects.OfflineEffects(prepared, "numpy")
    head = first.advance({"main": source[:split]}, actions, 0, split)
    saved = effects.EffectSnapshot.model_validate_json(
        first.snapshot().model_dump_json()
    )
    restored = effects.OfflineEffects(prepared, "native")
    restored.restore(saved)
    tail = restored.advance({"main": source[split:]}, [], split, rate)
    check_audio(tmp_path / "portable.wav", np.vstack([head, tail]), expected, atol=1e-9)
    actual, replay, drained = callback_audio(prepared, {"main": source}, actions)
    assert not drained
    check_audio(tmp_path / "callback.wav", actual, expected, atol=1e-9)
    np.testing.assert_array_equal(actual, replay)
