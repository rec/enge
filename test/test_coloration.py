from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_effects import graph_input
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects
from waveshaper_oracle import waveshaper_audio

from enge import effects


@pytest.fixture(scope="module")
def coloration_input() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = np.column_stack(
        [
            0.7 * np.cos(2 * np.pi * f * np.arange(48000) / 48000) + 0.2
            for f in (997, 13001)
        ]
    )
    source[INPUT_END:] = 0
    z = np.exp(-2j * np.pi * np.arange(FFT_SIZE // 2 + 1) / FFT_SIZE)
    g = np.tan(np.pi * 20 / 48000)
    pole = (1 - g) / (1 + g)
    high = (1 + pole) / 2 * (1 - z) / (1 - pole * z)
    # The 20 Hz highpass tail is below comparison tolerance before this cut.
    first = np.fft.irfft(
        np.fft.rfft(source, n=FFT_SIZE, axis=0) * high[:, None], n=FFT_SIZE, axis=0
    )[:16384]
    for array in (source, z, first):
        array.setflags(write=False)
    return source, z, first


@pytest.mark.parametrize(
    "profile,cutoff,bias", [("tape", 8000, 0), ("tube", 12000, 0.25)]
)
def test_coloration_matches_independent_linear_transfers_and_oversampling(
    tmp_path: Path,
    profile: Literal["tape", "tube"],
    cutoff: float,
    bias: float,
    coloration_input: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    graph = audio_effects.coloration_graph(
        "color", audio_effects.AttachmentScope.master, graph_input(), profile, 48000
    )
    prepared = effects.prepare(graph, 48000)
    assert prepared.latency_frames == 48
    split = 4928
    source, z, first = coloration_input
    shaped = waveshaper_audio(first, 2, bias)
    k = np.tan(np.pi * cutoff / 48000)
    den = 1 + np.sqrt(2) * k + k * k
    low = (
        k
        * k
        * (1 + z) ** 2
        / (den + 2 * (k * k - 1) * z + (1 - np.sqrt(2) * k + k * k) * z * z)
    )
    expected = np.zeros_like(source)
    expected[:FFT_SIZE] = np.fft.irfft(
        np.fft.rfft(shaped, n=FFT_SIZE, axis=0) * low[:, None], n=FFT_SIZE, axis=0
    )
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=INPUT_END, ordinal=0, input="main")
    ]
    pairs: list[tuple[Literal["numpy", "native"], Literal["numpy", "native"]]] = [
        ("numpy", "native"),
        ("native", "numpy"),
    ]
    for origin, target in pairs:
        renderer = effects.OfflineEffects(prepared, origin)
        before = renderer.advance({"main": source[:split]}, actions, 0, split)
        saved = effects.EffectSnapshot.model_validate_json(
            renderer.snapshot().model_dump_json()
        )
        restored = effects.OfflineEffects(prepared, target)
        restored.restore(saved)
        after = restored.advance({"main": source[split:]}, [], split, 48000)
        assert restored.drained
        check_audio(
            tmp_path / f"{origin}-{target}.wav", np.vstack([before, after]), expected
        )
    actual, replay, drained = callback_audio(
        prepared, {"main": source}, actions, split=split
    )
    assert drained
    check_audio(tmp_path / "callback.wav", actual, expected)
    np.testing.assert_array_equal(replay, actual)


INPUT_END = 4003
FFT_SIZE = 32768
