from pathlib import Path

import numpy as np
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import effects


def spectral_graph() -> effects.PreparedEffects:
    return effects.prepare(
        effects.serial_graph(
            audio_effects.AttachmentScope.master,
            audio_effects.GraphInput(
                name="main",
                channels=["left", "right"],
                source=audio_effects.MainStream(),
            ),
            [audio_effects.SpectralFreeze(name="spectrum")],
            48000,
        ),
        48000,
    )


def test_spectral_freeze_reconstructs_unfrozen_input_at_declared_latency(
    tmp_path: Path,
) -> None:
    prepared = spectral_graph()
    latency = prepared.latency_frames
    assert latency == 1024
    source = np.random.default_rng(16).uniform(-0.2, 0.2, (48000, 2))
    source[31003:] = 0
    actions: list[audio_effects.EffectAction] = [
        audio_effects.BypassAction(
            tick=12003, ordinal=0, processor="spectrum", bypassed=True
        ),
        audio_effects.BypassAction(
            tick=21007, ordinal=0, processor="spectrum", bypassed=False
        ),
        audio_effects.InputEndAction(tick=31003, ordinal=0, input="main"),
    ]
    expected = np.zeros_like(source)
    expected[latency:] = source[:-latency]
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        actual = renderer.advance({"main": source}, actions, 0, 48000)
        assert renderer.drained
        check_audio(tmp_path / f"stft-identity-{backend}.wav", actual, expected)
    actual, replay, drained = callback_audio(prepared, {"main": source}, actions)
    assert drained
    check_audio(tmp_path / "stft-identity-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)


def test_spectral_freeze_holds_the_capture_through_input_end_and_replays(
    tmp_path: Path,
) -> None:
    prepared = spectral_graph()
    frames = np.arange(48000)
    angle = 2 * np.pi * frames / 48000
    signal = np.where(frames < 13000, np.sin(750 * angle), np.sin(1500 * angle))
    source = np.column_stack([0.24 * signal, 0.12 * signal])
    source[25003:] = 0
    actions: list[audio_effects.EffectAction] = [
        audio_effects.FreezeAction(
            tick=12003, ordinal=0, processor="spectrum", frozen=True
        ),
        audio_effects.InputEndAction(tick=25003, ordinal=0, input="main"),
        audio_effects.FreezeAction(
            tick=34001, ordinal=0, processor="spectrum", frozen=False
        ),
    ]
    reference = effects.OfflineEffects(prepared)
    expected = reference.advance({"main": source}, actions, 0, 48000)
    assert reference.drained
    held = expected[28000:32000, 0]
    old_tone = abs(np.vdot(np.exp(750j * angle[28000:32000]), held))
    new_tone = abs(np.vdot(np.exp(1500j * angle[28000:32000]), held))
    assert old_tone > 100
    assert old_tone > 50 * new_tone
    assert not np.any(expected[36000:])
    for origin in ("numpy", "native"):
        destination = "native" if origin == "numpy" else "numpy"
        renderer = effects.OfflineEffects(prepared, origin)
        split = 24013
        head = renderer.advance({"main": source[:split]}, actions[:1], 0, split)
        saved = effects.EffectSnapshot.model_validate_json(
            renderer.snapshot().model_dump_json()
        )
        resumed = effects.OfflineEffects(prepared, destination)
        resumed.restore(saved)
        blocks = [head]
        for start in range(split, 48000, 521):
            end = min(start + 521, 48000)
            blocks.append(
                resumed.advance(
                    {"main": source[start:end]},
                    [a for a in actions if start <= a.tick < end],
                    start,
                    end,
                )
            )
        assert resumed.drained
        check_audio(
            tmp_path / f"stft-freeze-{origin}.wav", np.concatenate(blocks), expected
        )
    actual, replay, drained = callback_audio(prepared, {"main": source}, actions)
    assert drained
    check_audio(tmp_path / "stft-freeze-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)
