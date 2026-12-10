from collections import deque
from pathlib import Path

import numpy as np
from test_resonant_delay import replay_resonance
from ufor import audio_effects

from enge import effects


def spectral_blur_graph(time_hops: int, radius: int) -> audio_effects.EffectGraph:
    return effects.serial_graph(
        audio_effects.AttachmentScope.master,
        audio_effects.GraphInput(
            name="main", channels=["left", "right"], source=audio_effects.MainStream()
        ),
        [
            audio_effects.SpectralBlur(
                name="blur", time_hops=time_hops, frequency_radius_bins=radius
            )
        ],
        48000,
    )


def test_spectral_blur_at_minimum_smoothing_reconstructs_delayed_audio(
    tmp_path: Path,
) -> None:
    graph = spectral_blur_graph(1, 0)
    assert effects.prepare(graph, 48000).latency_frames == 1024
    source = np.random.default_rng(42).uniform(-0.15, 0.15, (48000, 2))
    end = 29011
    source[end:] = 0
    expected = np.zeros_like(source)
    expected[1024:] = source[:-1024]
    actions: list[audio_effects.EffectAction] = [
        audio_effects.BypassAction(
            tick=6007, ordinal=0, processor="blur", bypassed=True
        ),
        audio_effects.BypassAction(
            tick=19007, ordinal=0, processor="blur", bypassed=False
        ),
        audio_effects.InputEndAction(tick=end, ordinal=0, input="main"),
    ]
    replay_resonance(tmp_path, graph, source, actions, expected, True)


def test_spectral_blur_averages_time_and_frequency_and_finishes_its_tail(
    tmp_path: Path,
) -> None:
    time_hops, radius = 8, 8
    size, hop = 1024, 256
    end = 24007
    frames = np.arange(48000)
    source = np.column_stack(
        [0.17 * np.cos(frames * np.pi / 8), 0.1 * np.sin(frames * np.pi / 17)]
    )
    source[:7000] = 0
    source[end:] = 0
    source[end - 5, 1] += 0.25
    result = np.zeros_like(source)

    window = np.sqrt((1 - np.cos(2 * np.pi * np.arange(size) / size)) / 2)
    bins = size // 2 + 1
    history: deque[np.ndarray] = deque(maxlen=time_hops)
    for start in range(hop - size, end + (time_hops - 1) * hop, hop):
        indexes = start + np.arange(size)
        input_block = np.where(indexes[:, None] >= 0, source[indexes], 0)
        spectrum = np.fft.rfft(input_block * window[:, None], axis=0)
        observed = np.abs(spectrum)
        history.append(observed)
        time_mean = np.sum(history, axis=0) / time_hops
        bin_mean = np.asarray(
            [
                time_mean[max(0, b - radius) : min(bins, b + radius + 1)].mean(axis=0)
                for b in range(bins)
            ]
        )
        nominal = 2 * np.pi * ((np.arange(bins) * start) % size) / size
        phase = np.where(
            observed > observed.max(axis=0) / 2**40,
            np.angle(spectrum),
            nominal[:, None],
        )
        resynthesis = bin_mean * (np.cos(phase) + 1j * np.sin(phase))
        resynthesis[[0, -1]] = resynthesis[[0, -1]].real
        first = start + size
        result[first : first + size] += (
            0.5 * window[:, None] * np.fft.irfft(resynthesis, n=size, axis=0)
        )

    assert np.max(np.abs(result[end + 2 * size :])) > 0.00001
    assert not np.any(result[end + 2 * size + (time_hops - 1) * hop :])
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=end, ordinal=0, input="main")
    ]
    replay_resonance(
        tmp_path, spectral_blur_graph(time_hops, radius), source, actions, result, True
    )
