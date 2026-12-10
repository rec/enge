from pathlib import Path

import numpy as np
from test_resonant_delay import replay_resonance
from ufor import audio_effects


def test_rearranged_capture_slices_and_dropout_are_frame_addressed(
    tmp_path: Path,
) -> None:
    rate = 48000
    window = 4096
    capture = 22811
    fade = 64
    length = 512
    channels = ["left", "right"]
    buffer = audio_effects.CapturedBuffer(
        name="slices", mode="scrub", window_seconds=window / rate
    )
    silence = audio_effects.ChannelMatrix(
        name="silence",
        input_channels=channels,
        output_channels=channels,
        coefficients=[[0, 0], [0, 0]],
    )
    dropout = audio_effects.Crossfader(name="dropout", position=0, law="linear")
    graph = audio_effects.EffectGraph(
        scope=audio_effects.AttachmentScope.master,
        inputs=[
            audio_effects.GraphInput(
                name="main",
                channels=channels,
                source=audio_effects.MainStream(),
            )
        ],
        processors=[buffer, silence, dropout],
        connections=[
            audio_effects.Connection(
                processor="slices",
                port="input",
                source=audio_effects.InputSource(input="main"),
            ),
            audio_effects.Connection(
                processor="silence",
                port="input",
                source=audio_effects.InputSource(input="main"),
            ),
            audio_effects.Connection(
                processor="dropout",
                port="first",
                source=audio_effects.ProcessorSource(processor="slices"),
            ),
            audio_effects.Connection(
                processor="dropout",
                port="second",
                source=audio_effects.ProcessorSource(processor="silence"),
            ),
        ],
        output=audio_effects.ProcessorSource(processor="dropout"),
        maximum_block_frames=rate,
    )
    source = np.random.default_rng(16).uniform(-0.2, 0.2, (rate, 2))
    end = 33001
    source[end:] = 0
    recorded = source[capture - window : capture]
    expected = source.copy()
    transition = np.arange(fade)[:, None] / fade
    expected[capture : capture + fade] = (1 - transition) * source[
        capture : capture + fade
    ] + transition * recorded[0]
    actions: list[audio_effects.EffectAction] = [
        audio_effects.CaptureAction(tick=capture, ordinal=0, processor="slices")
    ]
    play = capture + fade
    order = [2560, 512, 3072, 1024]
    for offset in order:
        actions.extend(
            [
                audio_effects.ParameterAction(
                    tick=play,
                    ordinal=0,
                    processor="slices",
                    parameter="position",
                    value=offset / (window - 1),
                ),
                audio_effects.ParameterAction(
                    tick=play,
                    ordinal=1,
                    processor="slices",
                    parameter="position",
                    value=(offset + length - 1) / (window - 1),
                    duration_frames=length - 1,
                ),
            ]
        )
        expected[play : play + length] = recorded[offset : offset + length]
        play += length
    pause = capture + fade + 2 * length + 30
    resume = pause + 113
    expected[pause:resume] = 0
    expected[play : play + fade] = (
        transition * source[play : play + fade]
        + (1 - transition) * recorded[order[-1] + length - 1]
    )
    actions.extend(
        [
            audio_effects.ParameterAction(
                tick=pause,
                ordinal=0,
                processor="dropout",
                parameter="position",
                value=1,
            ),
            audio_effects.ParameterAction(
                tick=resume,
                ordinal=0,
                processor="dropout",
                parameter="position",
                value=0,
            ),
            audio_effects.CaptureReleaseAction(
                tick=play, ordinal=0, processor="slices"
            ),
            audio_effects.InputEndAction(tick=end, ordinal=0, input="main"),
        ]
    )
    actions.sort(key=lambda action: (action.tick, action.ordinal))
    replay_resonance(tmp_path, graph, source, actions, expected, True)
