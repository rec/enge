from pathlib import Path

import numpy as np
from test_follower import follower_graph
from test_persistent_effects import callback_audio
from test_resonant_delay import replay_resonance
from test_synth import check_audio
from ufor import audio_effects

from enge import effects


def test_audio_keyed_pump_releases_after_detector_end(tmp_path: Path) -> None:
    rate = 48000
    raw = follower_graph().model_dump()
    raw["processors"][1]["release_seconds"] = 0.012
    raw["modulation"]["parameters"][0]["minimum"] = -18
    raw["modulation"]["routes"][0]["points"] = [
        {"input": 0, "amount": 0},
        {"input": 1, "amount": -18},
    ]
    prepared = effects.prepare(audio_effects.EffectGraph.model_validate(raw), rate)
    phase = 2 * np.pi * np.arange(rate) / rate
    source = 0.15 * np.column_stack([np.sin(440 * phase), np.sin(500 * phase)])
    source[43001:] = 0
    level = np.zeros(rate)
    peak = np.zeros(rate)
    position = 0
    previous = 0.0
    for stop, amplitude in [
        (8000, 0),
        (12000, 0.9),
        (20000, 0),
        (23501, 0.65),
        (rate, 0),
    ]:
        time_constant = rate * (0.005 if amplitude > previous else 0.012)
        level[position:stop] = amplitude + (previous - amplitude) * np.exp(
            -np.arange(1, stop - position + 1) / time_constant
        )
        peak[position:stop] = amplitude
        previous = level[stop - 1]
        position = stop
    detector = np.column_stack([peak / 2, -peak])
    expected = source * (10 ** (-18 * level / 20))[:, None]
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=23501, ordinal=0, input="detector"),
        audio_effects.InputEndAction(tick=43001, ordinal=0, input="main"),
    ]
    inputs = {"main": source, "detector": detector}
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        actual = renderer.advance(inputs, actions, 0, rate)
        assert renderer.drained
        check_audio(tmp_path / f"pump-{backend}.wav", actual, expected)
    actual, replay, drained = callback_audio(prepared, inputs, actions)
    assert drained
    check_audio(tmp_path / "pump-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)


def test_event_pump_applies_the_dip_before_its_same_frame_recovery(
    tmp_path: Path,
) -> None:
    rate = 48000
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        audio_effects.GraphInput(
            name="main", channels=["left", "right"], source=audio_effects.MainStream()
        ),
        [audio_effects.Gain(name="pump")],
        rate,
    )
    frames = np.arange(rate)
    phase = 2 * np.pi * frames / rate
    source = 0.15 * np.column_stack([np.sin(400 * phase), np.sin(510 * phase)])
    end = 43001
    source[end:] = 0
    gain = np.zeros(rate)
    actions: list[audio_effects.EffectAction] = []
    for frame in [12003, 21901, 33001]:
        actions.extend(
            [
                audio_effects.ParameterAction(
                    tick=frame,
                    ordinal=0,
                    processor="pump",
                    parameter="gain_db",
                    value=-18,
                ),
                audio_effects.ParameterAction(
                    tick=frame,
                    ordinal=1,
                    processor="pump",
                    parameter="gain_db",
                    value=0,
                    duration_frames=7200,
                ),
            ]
        )
        gain[frame : frame + 7200] = -18 * (1 - np.arange(7200) / 7200)
    actions.append(audio_effects.InputEndAction(tick=end, ordinal=0, input="main"))
    expected = source * (10 ** (gain / 20))[:, None]
    replay_resonance(tmp_path, graph, source, actions, expected, True)
