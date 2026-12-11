from pathlib import Path

import numpy as np
import pytest
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects
from ufor.samples.processing import EqualizerBand, EqualizerResponse

from enge import _native, effects


def equalizer_graph() -> effects.PreparedEffects:
    return effects.prepare(
        effects.serial_graph(
            audio_effects.AttachmentScope.master,
            audio_effects.GraphInput(
                name="main",
                channels=["left", "right"],
                source=audio_effects.MainStream(),
            ),
            [
                audio_effects.Equalizer(
                    name="tone",
                    bands=[
                        EqualizerBand(
                            name="bass",
                            frequency_hz=1000,
                            gain_db=-6,
                            resonance=0.707,
                            response=EqualizerResponse.low_shelf,
                        ),
                        EqualizerBand(
                            name="treble",
                            frequency_hz=1000,
                            gain_db=6,
                            resonance=0.707,
                            response=EqualizerResponse.high_shelf,
                        ),
                        EqualizerBand(
                            name="bell",
                            frequency_hz=1000,
                            gain_db=3,
                            bandwidth_octaves=1,
                        ),
                    ],
                ),
            ],
            48000,
        ),
        48000,
    )


def test_shelf_tilt_and_parametric_band_preserve_tuning_and_resume(
    tmp_path: Path,
) -> None:
    prepared = equalizer_graph()
    assert prepared.latency_frames == 0
    frames = np.arange(48000)
    nyquist = 1 - 2 * (frames % 2)
    pivot = np.sin(2 * np.pi * frames / 48)
    source = 0.1 * np.column_stack([1 + nyquist, pivot])
    split, input_end = 2393, 4801
    source[input_end:] = 0
    actions: list[audio_effects.EffectAction] = [
        audio_effects.ParameterAction(
            tick=1801,
            ordinal=i,
            processor="tone",
            parameter=parameter,
            value=value,
            duration_frames=1000,
        )
        for i, (parameter, value) in enumerate(
            [
                ("bass-gain_db", 6),
                ("treble-gain_db", -6),
                ("bell-bandwidth_octaves", 2),
            ]
        )
    ]
    actions.extend(
        [
            audio_effects.ParameterAction(
                tick=2001,
                ordinal=0,
                processor="tone",
                parameter="bell-frequency_hz",
                value="1.5 kHz",
                duration_frames=205,
            ),
            audio_effects.ParameterAction(
                tick=2501,
                ordinal=0,
                processor="tone",
                parameter="bell-frequency_hz",
                value=1000,
                duration_frames=205,
            ),
            audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main"),
        ]
    )
    reference = effects.OfflineEffects(prepared)
    expected = reference.advance({"main": source}, actions, 0, 48000)
    assert reference.drained
    for window, tilt in [(slice(480, 960), 6), (slice(3360, 4320), -6)]:
        bass = np.mean(expected[window, 0]) / 0.1
        treble = np.mean(expected[window, 0] * nyquist[window]) / 0.1
        bell = np.sqrt(2 * np.mean(expected[window, 1] ** 2)) / 0.1
        np.testing.assert_allclose(
            [bass, treble, bell], 10 ** (np.array([-tilt, tilt, 3]) / 20), atol=1e-10
        )
    assert np.any(expected[input_end : input_end + 99])
    assert not np.any(expected[input_end + 2000 :])
    for origin in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, origin)
        destination = "native" if origin == "numpy" else "numpy"
        resumed = effects.OfflineEffects(prepared, destination)
        blocks = [
            renderer.advance(
                {"main": source[:split]},
                [a for a in actions if a.tick < split],
                0,
                split,
            )
        ]
        snapshot = effects.EffectSnapshot.model_validate_json(
            renderer.snapshot().model_dump_json()
        )
        resumed.restore(snapshot)
        for start in range(split, 48000, 523):
            end = min(start + 523, 48000)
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
            tmp_path / f"equalizer-{origin}.wav", np.concatenate(blocks), expected
        )
    live, replay, drained = callback_audio(
        prepared, {"main": source}, actions, split=split
    )
    assert drained
    check_audio(tmp_path / "equalizer-live.wav", live, expected)
    np.testing.assert_array_equal(live, replay)


def test_live_equalizer_rejects_nyquist_automation_and_recovers(tmp_path: Path) -> None:
    prepared = equalizer_graph()
    runtime = _native.LiveRuntime.empty(48000, 2, 48000, 128)
    runtime.set_effect_graph(
        *effects.native_live_graph(prepared), 4, input_routes=[[-2]]
    )
    saved = runtime.snapshot()
    invalid = audio_effects.ParameterAction(
        tick=20001,
        ordinal=0,
        processor="tone",
        parameter="bell-frequency_hz",
        value=24000,
    )
    source = np.full((48000, 2), 0.1, dtype=np.float64)
    actual = np.ones_like(source)
    runtime.submit_effects(effects.native_live_actions(prepared, [invalid], 0, 48000))
    with pytest.raises(ValueError, match="Invalid live equalizer parameters"):
        runtime.process_into(actual, [source])
    assert runtime.failed()
    check_audio(tmp_path / "equalizer-invalid.wav", actual, np.zeros_like(source))
    runtime.restore(saved)
    runtime.process_into(actual, [source])
    expected = effects.OfflineEffects(prepared, "native").advance(
        {"main": source}, [], 0, 48000
    )
    check_audio(tmp_path / "equalizer-recovered.wav", actual, expected)
