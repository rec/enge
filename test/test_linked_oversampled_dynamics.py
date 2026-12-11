from pathlib import Path

import numpy as np
import pytest
from test_effects import graph_input
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import effects


@pytest.mark.parametrize(
    ("processor", "direction"),
    [
        (
            audio_effects.OversampledGate(
                name="gate", threshold_db=-35, detector_link="callback_held_right"
            ),
            1,
        ),
        (
            audio_effects.OversampledCompressor(
                name="comp",
                threshold_db=-35,
                attack_seconds=0.0001,
                ratio=12,
                detector_link="callback_held_right",
            ),
            -1,
        ),
    ],
)
def test_linked_oversampled_detector_follows_callback_boundaries_and_replay(
    processor: audio_effects.OversampledGate | audio_effects.OversampledCompressor,
    direction: int,
    tmp_path: Path,
) -> None:
    rate = 48000
    prepared = effects.prepare(
        effects.serial_graph(
            audio_effects.AttachmentScope.master, graph_input(), [processor], rate
        ),
        rate,
    )
    source = np.zeros((rate, 2))
    source[:4800, 0] = 1 / 128
    source[[996, 3987], 1] = 1.0
    stop: list[audio_effects.EffectAction] = [
        audio_effects.StopAction(tick=6303, ordinal=0)
    ]
    renderer = effects.OfflineEffects(prepared, "numpy")
    expected = np.empty_like(source)
    for first in range(0, rate, 997):
        last = min(first + 997, rate)
        expected[first:last] = renderer.advance(
            {"main": source[first:last]},
            [a for a in stop if first <= a.tick < last],
            first,
            last,
        )
    uninterrupted = effects.OfflineEffects(prepared, "native").advance(
        {"main": source}, stop, 0, rate
    )
    assert (
        direction * np.mean(expected[1200:1250, 0] - uninterrupted[1200:1250, 0])
        > 0.002
    )
    live, replay, drained = callback_audio(prepared, {"main": source}, stop, split=2991)
    assert drained
    check_audio(tmp_path / "linked.wav", live, expected, atol=1e-8)
    np.testing.assert_array_equal(live, replay)
