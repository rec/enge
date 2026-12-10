from pathlib import Path

import numpy as np
from test_resonant_delay import replay_resonance
from ufor import audio_effects

from enge import effects


def spectral_delay_graph(
    bands: list[audio_effects.SpectralDelayBand],
) -> audio_effects.EffectGraph:
    return effects.serial_graph(
        audio_effects.AttachmentScope.master,
        audio_effects.GraphInput(
            name="main", channels=["left", "right"], source=audio_effects.MainStream()
        ),
        [audio_effects.SpectralDelay(name="echo", bands=bands)],
        48000,
    )


def test_spectral_delay_retains_complex_phase_in_its_feedback_echoes(
    tmp_path: Path,
) -> None:
    graph = spectral_delay_graph(
        [audio_effects.SpectralDelayBand(upper_bin=513, delay_hops=3, feedback=0.3)]
    )
    assert effects.prepare(graph, 48000).latency_frames == 1024
    source = np.zeros((48000, 2))
    source[5] = [0.2, -0.1]
    source[23900] = [-0.15, 0.3]
    expected = np.zeros_like(source)
    for echo, offset in enumerate(range(1024 + 768, len(source), 768)):
        expected[offset:] += (0.3**echo) * source[:-offset]
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=23901, ordinal=0, input="main")
    ]
    replay_resonance(tmp_path, graph, source, actions, expected, True)


def test_spectral_delay_schedules_each_band_on_its_own_hop_clock(
    tmp_path: Path,
) -> None:
    size, hop = 1024, 256
    bands = [
        audio_effects.SpectralDelayBand(upper_bin=64, delay_hops=64),
        audio_effects.SpectralDelayBand(upper_bin=192, delay_hops=7),
        audio_effects.SpectralDelayBand(upper_bin=513, delay_hops=0),
    ]
    end = 24007
    frames = np.arange(48000)
    source = 0.1 * np.column_stack(
        [
            np.sin(2 * np.pi * 1500 * frames / 48000),
            np.cos(2 * np.pi * 6000 * frames / 48000),
        ]
    )
    source[:21000] = 0
    source[end:] = 0
    source[end - 5] += [0.25, -0.2]
    expected = np.zeros_like(source)
    window = np.sqrt((1 - np.cos(2 * np.pi * np.arange(size) / size)) / 2)
    for start in range(hop - size, end, hop):
        indexes = start + np.arange(size)
        input_block = np.where(indexes[:, None] >= 0, source[indexes], 0)
        spectrum = np.fft.rfft(input_block * window[:, None], axis=0)
        first_bin = 0
        for band in bands:
            isolated = np.zeros_like(spectrum)
            isolated[first_bin : band.upper_bin] = spectrum[first_bin : band.upper_bin]
            audio = np.fft.irfft(isolated, n=size, axis=0) * (window[:, None] / 2)
            first = start + size + band.delay_hops * hop
            expected[first : first + size] += audio
            first_bin = band.upper_bin
    assert np.max(np.abs(expected[end + 16000 : end + 18000])) > 0.01
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=end, ordinal=0, input="main")
    ]
    replay_resonance(
        tmp_path, spectral_delay_graph(bands), source, actions, expected, True
    )
