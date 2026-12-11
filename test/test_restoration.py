from pathlib import Path

import numpy as np
from test_effects import graph_input
from test_modulated_multitap import replay_audio
from test_resonant_delay import replay_resonance
from ufor import audio_effects
from ufor.samples.processing import FilterResponse, ResonantFilter

from enge import effects


def test_hum_and_dc_repair_preserves_the_passband(tmp_path: Path) -> None:
    rate = 48000
    phase = 2 * np.pi * np.arange(rate) / rate
    signal = 0.2 + 0.12 * np.sin(60 * phase) + 0.1 * np.sin(990 * phase)
    source = np.column_stack([signal, -signal / 2])
    end = 14703
    source[end:] = 0
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [
            audio_effects.Highpass(name="dc", cutoff_hz=20),
            audio_effects.Filter(
                name="hum",
                filters=[
                    ResonantFilter(
                        name="mains", response=FilterResponse.notch, cutoff_hz=60, q=3
                    )
                ],
            ),
        ],
        rate,
    )
    prepared = effects.prepare(graph, rate)
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=end, ordinal=0, input="main")
    ]
    renderer = effects.OfflineEffects(prepared)
    expected = renderer.advance({"main": source}, actions, 0, rate)
    window = slice(9600, 14400)
    result = expected[window, 0]
    hum, passband = (
        2 * abs(np.vdot(np.exp(1j * f * phase[window]), result)) / len(result)
        for f in (60, 990)
    )
    assert abs(np.mean(result)) < 1e-6
    assert hum < 1e-5
    assert 0.099 < passband < 0.101
    assert renderer.drained
    replay_audio(tmp_path, graph, source, actions, expected, True, split=12003)


def test_click_reducer_repairs_an_isolated_spike_across_a_checkpoint(
    tmp_path: Path,
) -> None:
    rate = 48000
    end = 42001
    source = np.full((rate, 2), 0.1)
    source[15003:, 0] = 0.55
    source[0] = [0.8, -0.8]
    source[12211, 0] = 0.9
    source[23927, 0] = -0.5
    source[26001, 1] = 0.9
    source[35001:35003, 1] = 0.9
    source[end - 1, 0] = -0.5
    source[end:] = 0
    repaired = source.copy()
    repaired[23927, 0] = 0.55
    repaired[26001, 1] = 0.1
    expected = np.vstack([np.zeros((1, 2)), repaired[:-1]])
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [audio_effects.ClickReducer(name="repair", threshold=0.2)],
        rate,
    )
    assert effects.prepare(graph, rate).latency_frames == 1
    actions: list[audio_effects.EffectAction] = [
        audio_effects.BypassAction(
            tick=12001, ordinal=0, processor="repair", bypassed=True
        ),
        audio_effects.BypassAction(
            tick=12801, ordinal=0, processor="repair", bypassed=False
        ),
        audio_effects.InputEndAction(tick=end, ordinal=0, input="main"),
    ]
    replay_resonance(tmp_path, graph, source, actions, expected, True)


def test_spectral_denoiser_reduces_quiet_bins_and_preserves_a_loud_tone(
    tmp_path: Path,
) -> None:
    rate = 48000
    size = 1024
    end = 38001
    phase = 2 * np.pi * np.arange(rate) / size
    source = np.column_stack([0.015 * np.sin(33 * phase), 0.8 * np.cos(42 * phase)])
    source[end:] = 0
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [
            audio_effects.SpectralDenoiser(
                name="repair", noise_magnitude=0.03, minimum_gain=0.125
            )
        ],
        rate,
    )
    prepared = effects.prepare(graph, rate)
    assert prepared.latency_frames == size
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=end, ordinal=0, input="main")
    ]
    reference = effects.OfflineEffects(prepared)
    expected = reference.advance({"main": source}, actions, 0, rate)
    assert reference.drained
    left = np.pad(source[:-size, 0], (size, 0)) * 0.125
    np.testing.assert_allclose(expected[:, 0], left, atol=1e-12)
    window = slice(4096, 32768)
    direct = source[window.start - size : window.stop - size, 1]
    right = expected[window, 1]
    gain = np.dot(right, direct) / np.dot(direct, direct)
    assert 0.79 < gain < 0.94
    assert np.max(np.abs(expected[end + 2 * size :])) == 0
    replay_resonance(tmp_path, graph, source, actions, expected, True)
