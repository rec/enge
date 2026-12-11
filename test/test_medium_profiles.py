from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_convolution import convolution_graph, direct_convolution
from test_modulated_multitap import replay_audio
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects
from ufor.samples.processing import (
    EqualizerBand,
    EqualizerResponse,
    FilterResponse,
    ResonantFilter,
    biquad_coefficients,
)
from waveshaper_oracle import waveshaper_audio

from enge import effects


@pytest.mark.parametrize(
    ("profile", "low", "high"),
    [("telephone", 300, 3400), ("radio", 180, 4700)],
)
def test_voice_channel_coloration_reduces_rumble_and_treble(
    tmp_path: Path, profile: Literal["telephone", "radio"], low: int, high: int
) -> None:
    rate = 48000
    band = [
        ResonantFilter(name="low", response=FilterResponse.highpass, cutoff_hz=low),
        ResonantFilter(name="high", response=FilterResponse.lowpass, cutoff_hz=high),
    ]
    processors: list[audio_effects.Processor] = [
        audio_effects.Filter(name="band", filters=band)
    ]
    if profile == "radio":
        processors.append(audio_effects.Waveshaper(name="drive", drive=2, curve="soft"))
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        audio_effects.GraphInput(
            name="main", channels=["left", "right"], source=audio_effects.MainStream()
        ),
        processors,
        rate,
    )
    frames = np.arange(rate)
    phases = 2 * np.pi * frames[:, None] * np.array([60, 1000, 8000]) / rate
    signal = np.sin(phases).sum(axis=1)
    source = np.column_stack([0.06 * signal, 0.1 * signal])
    end = 4003
    source[end:] = 0
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=end, ordinal=0, input="main")
    ]
    prepared = effects.prepare(graph, rate)
    assert prepared.latency_frames == (48 if profile == "radio" else 0)
    # Evaluate the causal linear response with zero padding for the IIR tails.
    fft_size = 65536
    z = np.exp(-2j * np.pi * np.arange(fft_size // 2 + 1) / fft_size)
    spectrum = np.fft.rfft(source, n=fft_size, axis=0)
    for definition in band:
        c = biquad_coefficients(definition, rate)
        transfer = (c.b0 + c.b1 * z + c.b2 * z**2) / (1 + c.a1 * z + c.a2 * z**2)
        spectrum *= transfer[:, None]
    expected = np.fft.irfft(spectrum, n=fft_size, axis=0)[:rate]
    if profile == "radio":
        expected = waveshaper_audio(expected, 2)
    # This window contains an integer number of periods of all three tones.
    window = slice(1200, 3600)
    energy = np.abs(expected[window, 0] @ np.exp(-1j * phases[window]))
    assert energy[0] < 0.2 * energy[1]
    assert energy[2] < 0.4 * energy[1]
    replay_audio(tmp_path, graph, source, actions, expected, True, split=2201)


def test_vinyl_surface_input_keeps_its_own_level_and_end(tmp_path: Path) -> None:
    rate = 48000
    channels = ["left", "right"]
    program = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        audio_effects.GraphInput(
            name="main", channels=channels, source=audio_effects.MainStream()
        ),
        [
            audio_effects.Highpass(name="rumble", cutoff_hz=25),
            audio_effects.Equalizer(
                name="tone",
                bands=[
                    EqualizerBand(
                        name="body",
                        frequency_hz=180,
                        gain_db=2,
                        resonance=0.707,
                        response=EqualizerResponse.low_shelf,
                    ),
                    EqualizerBand(
                        name="treble",
                        frequency_hz=4500,
                        gain_db=-3,
                        resonance=0.707,
                        response=EqualizerResponse.high_shelf,
                    ),
                ],
            ),
        ],
        rate,
    )
    graph = audio_effects.EffectGraph(
        scope=program.scope,
        inputs=[
            *program.inputs,
            audio_effects.GraphInput(
                name="surface",
                channels=channels,
                source=audio_effects.HostStream(stream="surface"),
            ),
        ],
        processors=[
            *program.processors,
            audio_effects.Mixer(
                name="record",
                inputs=[
                    audio_effects.MixerInput(name="music"),
                    audio_effects.MixerInput(name="surface", gain_db=-24),
                ],
            ),
        ],
        connections=[
            *program.connections,
            audio_effects.Connection(
                processor="record", port="music", source=program.output
            ),
            audio_effects.Connection(
                processor="record",
                port="surface",
                source=audio_effects.InputSource(input="surface"),
            ),
        ],
        output=audio_effects.ProcessorSource(processor="record"),
        maximum_block_frames=rate,
    )
    phase = 2 * np.pi * np.arange(rate) / rate
    source = 0.2 * np.column_stack([np.sin(300 * phase), np.sin(5600 * phase)])
    source[4001:] = 0
    surface = np.random.default_rng(42).uniform(-0.2, 0.2, (rate, 2))
    surface[7001:] = 0
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=4001, ordinal=0, input="main"),
        audio_effects.InputEndAction(tick=7001, ordinal=0, input="surface"),
    ]
    expected = (
        effects.OfflineEffects(effects.prepare(program, rate)).advance(
            {"main": source}, actions[:1], 0, rate
        )
        + 10 ** (-24 / 20) * surface
    )
    prepared = effects.prepare(graph, rate)
    inputs = {"main": source, "surface": surface}
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        actual = renderer.advance(inputs, actions, 0, rate)
        assert renderer.drained
        check_audio(tmp_path / f"vinyl-{backend}.wav", actual, expected)
    actual, replay, drained = callback_audio(prepared, inputs, actions, split=4801)
    assert drained
    check_audio(tmp_path / "vinyl-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)


def test_speaker_impulse_response_colors_each_channel_and_keeps_its_tail(
    tmp_path: Path,
) -> None:
    rate = 48000
    partition = 128
    impulse = np.zeros((41, 4))
    impulse[[3, 10, 22, 38], 0] = [0.65, -0.37, 0.2, -0.07]
    impulse[[4, 12, 21, 36], 3] = [0.7, -0.41, 0.18, -0.05]
    prepared = effects.prepare(
        convolution_graph(len(impulse), partition), rate, audio={"ir": impulse}
    )
    source = np.zeros((rate, 2))
    source[[0, 23921, 31000]] = [0.3, -0.2]
    expected = direct_convolution(source, impulse, partition)
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=31001, ordinal=0, input="main")
    ]
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        actual = renderer.advance({"main": source}, actions, 0, rate)
        assert renderer.drained
        check_audio(tmp_path / f"speaker-{backend}.wav", actual, expected)
    native, replay, drained = callback_audio(prepared, {"main": source}, actions)
    assert drained
    check_audio(tmp_path / "speaker-live.wav", native, expected)
    np.testing.assert_array_equal(native, replay)
