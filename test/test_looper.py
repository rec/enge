from pathlib import Path

import numpy as np
import pytest
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import effects


@pytest.mark.parametrize("capacity,latency", [(997, 0), (2000, 48)])
def test_looper_preserves_recorded_period_and_cross_backend_state(
    tmp_path: Path, capacity: int, latency: int
) -> None:
    processors: list[audio_effects.Processor] = []
    if latency:
        processors.append(audio_effects.Waveshaper(name="align", mix=0))
    processors.append(
        audio_effects.Looper(name="loop", maximum_recording_seconds=capacity / 48000)
    )
    prepared = effects.prepare(
        effects.serial_graph(
            audio_effects.AttachmentScope.master,
            audio_effects.GraphInput(
                name="main",
                channels=["left", "right"],
                source=audio_effects.MainStream(),
            ),
            processors,
            48000,
        ),
        48000,
    )
    assert prepared.latency_frames == latency
    frame = np.arange(48000)
    source = np.column_stack(
        [0.2 * np.sin(2 * np.pi * f * frame / 48000) for f in (220, 330)]
    )
    record_at, play_at, stop_at = 101, 1151, 5801
    bypass_at, resume_at, input_end = 2400, 2861, 4500
    source[input_end:] = 0
    actions: list[audio_effects.EffectAction] = [
        audio_effects.LooperAction(
            tick=record_at, ordinal=0, processor="loop", command="record"
        ),
        audio_effects.LooperAction(
            tick=play_at, ordinal=0, processor="loop", command="play"
        ),
        audio_effects.BypassAction(
            tick=bypass_at, ordinal=0, processor="loop", bypassed=True
        ),
        audio_effects.BypassAction(
            tick=resume_at, ordinal=0, processor="loop", bypassed=False
        ),
        audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main"),
        audio_effects.LooperAction(
            tick=stop_at, ordinal=0, processor="loop", command="stop"
        ),
    ]
    expected = np.zeros_like(source)
    expected[latency:] = source[: 48000 - latency]
    period = min(capacity, play_at - record_at)
    actual_play, actual_stop = play_at + latency, stop_at + latency
    expected[actual_play:actual_stop] = source[
        record_at + (frame[actual_play:actual_stop] - actual_play) % period
    ]
    dry = np.zeros_like(source)
    dry[latency:] = source[: 48000 - latency]
    fade = audio_effects.BYPASS_FADE_FRAMES
    bypass = np.clip((frame - bypass_at - latency) / fade, 0, 1)
    bypass -= np.clip((frame - resume_at - latency) / fade, 0, 1)
    expected += bypass[:, None] * (dry - expected)
    bypass_split, tail_split = bypass_at + latency + 13, input_end + 117
    for first_backend in ("numpy", "native"):
        alternate = "native" if first_backend == "numpy" else "numpy"
        renderer = effects.OfflineEffects(prepared, first_backend)
        blocks = []
        for start, end, destination in (
            (0, 120, alternate),
            (120, 801, first_backend),
            (801, bypass_split, alternate),
            (bypass_split, tail_split, first_backend),
            (tail_split, 48000, first_backend),
        ):
            blocks.append(
                renderer.advance(
                    {"main": source[start:end]},
                    [a for a in actions if start <= a.tick < end],
                    start,
                    end,
                )
            )
            saved = effects.EffectSnapshot.model_validate_json(
                renderer.snapshot().model_dump_json()
            )
            renderer = effects.OfflineEffects(prepared, destination)
            renderer.restore(saved)
        assert renderer.drained
        check_audio(
            tmp_path / f"loop-{first_backend}.wav", np.concatenate(blocks), expected
        )
    actual, replay, drained = callback_audio(
        prepared, {"main": source}, actions, split=input_end - 72
    )
    assert drained
    check_audio(tmp_path / "loop-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)
