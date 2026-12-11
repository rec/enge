from pathlib import Path

import numpy as np
import pytest
from test_modulated_multitap import replay_audio
from ufor import audio_effects
from ufor.samples.processing import FilterResponse, ResonantFilter

from enge import effects


def bank_graph(
    processors: list[audio_effects.Processor], gains_db: list[float]
) -> audio_effects.EffectGraph:
    source = audio_effects.InputSource(input="main")
    mixer = audio_effects.Mixer(
        name="sum",
        inputs=[
            audio_effects.MixerInput(name=p.name, gain_db=g)
            for p, g in zip(processors, gains_db, strict=True)
        ],
    )
    return audio_effects.EffectGraph(
        scope=audio_effects.AttachmentScope.master,
        inputs=[
            audio_effects.GraphInput(
                name="main",
                channels=["left", "right"],
                source=audio_effects.MainStream(),
            )
        ],
        processors=[*processors, mixer],
        connections=[
            audio_effects.Connection(processor=p.name, port="input", source=source)
            for p in processors
        ]
        + [
            audio_effects.Connection(
                processor=mixer.name,
                port=p.name,
                source=audio_effects.ProcessorSource(processor=p.name),
            )
            for p in processors
        ],
        output=audio_effects.ProcessorSource(processor=mixer.name),
        maximum_block_frames=48000,
    )


def test_comb_has_one_delayed_copy_and_drains_across_the_checkpoint(
    tmp_path: Path,
) -> None:
    rate = 48000
    delay = 113
    pulse = 901
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        audio_effects.GraphInput(
            name="main", channels=["left", "right"], source=audio_effects.MainStream()
        ),
        [
            audio_effects.TapDelay(
                name="comb",
                delay_seconds=delay / rate,
                maximum_delay_seconds=delay / rate,
                mix=0.5,
            ),
        ],
        rate,
    )
    source = np.zeros((rate, 2))
    source[pulse] = [0.2, -0.3]
    expected = source / 2
    expected[pulse + delay] = source[pulse] / 2
    replay_audio(
        tmp_path,
        graph,
        source,
        [audio_effects.InputEndAction(tick=pulse + 1, ordinal=0, input="main")],
        expected,
        True,
        split=pulse + 27,
    )


def test_notch_bank_rejects_both_tuned_frequencies(tmp_path: Path) -> None:
    rate = 48000
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        audio_effects.GraphInput(
            name="main", channels=["left", "right"], source=audio_effects.MainStream()
        ),
        [
            audio_effects.Filter(
                name="notches",
                filters=[
                    ResonantFilter(
                        name=f"notch-{frequency}",
                        response=FilterResponse.notch,
                        cutoff_hz=frequency,
                        q=8,
                    )
                    for frequency in [1200, 3000]
                ],
            ),
        ],
        rate,
    )
    phase = 2 * np.pi * np.arange(rate) / rate
    source = 0.1 * np.column_stack(
        [np.sin(1200 * phase) + np.sin(3000 * phase), np.sin(800 * phase)]
    )
    end = 6001
    source[end:] = 0
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=end, ordinal=0, input="main")
    ]
    prepared = effects.prepare(graph, rate)
    expected = effects.OfflineEffects(prepared).advance(
        {"main": source}, actions, 0, rate
    )
    assert np.max(np.abs(expected[4000:5500, 0])) < 1e-10
    assert np.max(np.abs(expected[4000:5500, 1])) > 0.09
    assert np.any(expected[end : end + 150])
    assert not np.any(expected[18000:])
    replay_audio(tmp_path, graph, source, actions, expected, True, split=5303)


def test_tuned_bank_keeps_each_resonators_damping_decay_and_gain(
    tmp_path: Path,
) -> None:
    rate = 48000
    processors: list[audio_effects.Processor] = [
        audio_effects.ResonantDelay(
            name="low", frequency_hz=437, damping_hz=3400, decay_seconds=0.07
        ),
        audio_effects.ResonantDelay(
            name="high", frequency_hz=1061, damping_hz=7900, decay_seconds=0.03
        ),
    ]
    gains = [-3.0, -7.0]
    second_pulse = 1901
    source = np.zeros((rate, 2))
    source[[0, second_pulse]] = [0.2, -0.1]
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=second_pulse + 1, ordinal=0, input="main")
    ]
    expected = np.zeros_like(source)
    graph = bank_graph(processors, gains)
    for processor, gain in zip(processors, gains, strict=True):
        isolated = effects.serial_graph(
            graph.scope, graph.inputs[0], [processor], graph.maximum_block_frames
        )
        stem = effects.OfflineEffects(effects.prepare(isolated, rate)).advance(
            {"main": source}, actions, 0, rate
        )
        expected += 10 ** (gain / 20) * stem
    assert np.any(expected[second_pulse + 99 : second_pulse + 599])
    assert not np.any(expected[16000:])
    replay_audio(
        tmp_path, graph, source, actions, expected, True, split=second_pulse + 27
    )


@pytest.mark.parametrize("centers", [[700, 1220, 2600], [300, 2200, 3000]])
def test_vowel_bank_matches_the_parallel_bandpass_response(
    tmp_path: Path, centers: list[int]
) -> None:
    rate = 48000
    resonances = [5.0, 8.0, 11.0]
    gains = [0.0, -3.0, -5.0]
    processors: list[audio_effects.Processor] = [
        audio_effects.Filter(
            name=f"formant-{i}",
            filters=[
                ResonantFilter(
                    name="band", response=FilterResponse.bandpass, cutoff_hz=f, q=q
                )
            ],
        )
        for i, (f, q) in enumerate(zip(centers, resonances, strict=True))
    ]
    second_pulse = 1901
    source = np.zeros((rate, 2))
    source[[0, second_pulse]] = [0.2, -0.1]
    z = np.exp(-2j * np.pi * np.arange(rate // 2 + 1) / rate)
    transfer = np.zeros_like(z)
    for frequency, q, gain in zip(centers, resonances, gains, strict=True):
        g = np.tan(np.pi * frequency / rate)
        damping = (1 - z) * (1 + z) * g / q
        transfer += (
            10 ** (gain / 20) * damping / ((1 - z) ** 2 + damping + g**2 * (1 + z) ** 2)
        )
    expected = np.fft.irfft(np.fft.rfft(source, axis=0) * transfer[:, None], axis=0)
    replay_audio(
        tmp_path,
        bank_graph(processors, gains),
        source,
        [audio_effects.InputEndAction(tick=second_pulse + 1, ordinal=0, input="main")],
        expected,
        True,
        split=second_pulse + 27,
    )
