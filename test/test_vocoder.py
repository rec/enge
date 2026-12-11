from pathlib import Path

import numpy as np
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects
from ufor.samples import processing

from enge import effects, filters


def test_vocoder_applies_each_modulator_band_to_the_matched_carrier_band(
    tmp_path: Path,
) -> None:
    rate = 48000
    centers = [450, 1800]
    graph = audio_effects.vocoder_graph(
        "voice",
        audio_effects.AttachmentScope.master,
        audio_effects.GraphInput(
            name="main", channels=["left", "right"], source=audio_effects.MainStream()
        ),
        audio_effects.GraphInput(
            name="modulator",
            channels=["mono"],
            source=audio_effects.HostStream(stream="modulator"),
        ),
        centers,
        rate,
        attack_seconds=0,
        release_seconds=0,
    )
    prepared = effects.prepare(graph, rate)
    assert prepared.latency_frames == 0
    band_change, modulator_end, carrier_end = 1903, 3001, 3601
    frames = np.arange(rate)
    first, second = [np.sin(2 * np.pi * f * frames / rate) for f in centers]
    carrier = np.column_stack([0.2 * (first + second), 0.1 * (first - second)])
    modulator = (0.25 * np.where(frames < band_change, first, second))[:, None]
    modulator[modulator_end:] = 0
    carrier[carrier_end:] = 0
    expected = np.zeros_like(carrier)
    for center in centers:
        band = processing.ResonantFilter(
            name="band", response="bandpass", cutoff_hz=center, q=4
        )
        values = filters.parameters([band], rate, rate)
        filtered_carrier, _ = filters.filter_samples(
            [band], filters.initial_states([band], 2), carrier, values, rate
        )
        filtered_modulator, _ = filters.filter_samples(
            [band], filters.initial_states([band], 1), modulator, values, rate
        )
        expected += filtered_carrier * np.abs(filtered_modulator)
    inputs = {"main": carrier, "modulator": modulator}
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=modulator_end, ordinal=0, input="modulator"),
        audio_effects.InputEndAction(tick=carrier_end, ordinal=0, input="main"),
    ]
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        actual = renderer.advance(inputs, actions, 0, rate)
        assert renderer.drained
        check_audio(tmp_path / f"vocoder-{backend}.wav", actual, expected)
    actual, replay, drained = callback_audio(prepared, inputs, actions, split=2203)
    assert drained
    check_audio(tmp_path / "vocoder-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)
