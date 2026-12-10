from pathlib import Path

import numpy as np
from test_effects import graph_input
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import effects


def test_auto_pan_keeps_stereo_phase_through_silence_and_snapshot(
    tmp_path: Path,
) -> None:
    rate = 48000
    processor = audio_effects.AutoPan(
        name="pan",
        wave=audio_effects.AutoPanWave.square,
        frequency_hz=375,
        phase_offset=0.5,
        depth=0.75,
        dry=0.25,
        wet=0.5,
    )
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master, graph_input(), [processor], rate
    )
    prepared = effects.prepare(graph, rate)
    source = np.empty((rate, 2))
    source[:] = [0.25, -0.5]
    source[3101:14259] = 0
    source[40000:] = 0
    displacement = np.where(np.arange(rate) % 128 < 64, 0.375, -0.375)
    expected = source * np.column_stack(
        (0.25 + 0.5 * (1 - displacement), 0.25 + 0.5 * (1 + displacement))
    )
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=40000, ordinal=0, input="main")
    ]

    split = 6103
    offline = effects.OfflineEffects(prepared, "numpy")
    head = offline.advance({"main": source[:split]}, [], 0, split)
    saved = effects.EffectSnapshot.model_validate_json(
        offline.snapshot().model_dump_json()
    )
    restored = effects.OfflineEffects(prepared, "native")
    restored.restore(saved)
    tail = restored.advance({"main": source[split:]}, actions, split, rate)
    assert restored.drained and restored.stopped_at == 40000
    check_audio(tmp_path / "portable.wav", np.concatenate((head, tail)), expected)
    result, replay, drained = callback_audio(prepared, {"main": source}, actions)
    assert drained
    check_audio(tmp_path / "native.wav", result, expected)
    np.testing.assert_array_equal(result, replay)
