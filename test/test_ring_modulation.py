from pathlib import Path

import numpy as np
from test_modulated_multitap import replay_audio
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import effects


def test_generated_ring_uses_continuous_bipolar_audio_rate_gain(tmp_path: Path) -> None:
    rate = 48000
    depth = 0.8
    phase = 0.25
    motion = 240
    graph = audio_effects.sine_ring_graph(
        "ring",
        audio_effects.AttachmentScope.master,
        audio_effects.GraphInput(
            name="main", channels=["left", "right"], source=audio_effects.MainStream()
        ),
        rate,
        rate_hz=motion,
        depth=depth,
        phase=phase,
    )
    cycles = np.arange(rate) / rate
    source = 0.15 * np.column_stack(
        [np.sin(2 * np.pi * 1000 * cycles), np.cos(2 * np.pi * 1500 * cycles)]
    )
    end = 3011
    source[end:] = 0
    gain = 1 - depth + depth * np.sin(2 * np.pi * (motion * cycles + phase))
    expected = source * gain[:, None]
    assert gain.min() < 0
    replay_audio(
        tmp_path,
        graph,
        source,
        [audio_effects.InputEndAction(tick=end, ordinal=0, input="main")],
        expected,
        True,
        split=1928,
    )


def test_ring_depth_and_dc_removal_preserve_independent_input_end(
    tmp_path: Path,
) -> None:
    rate = 48000
    depth = 0.75
    cutoff = 60
    channels = ["left", "right"]
    graph = audio_effects.ring_modulator_graph(
        "ring",
        audio_effects.AttachmentScope.master,
        audio_effects.GraphInput(
            name="main", channels=channels, source=audio_effects.MainStream()
        ),
        audio_effects.GraphInput(
            name="key", channels=channels, source=audio_effects.HostStream(stream="key")
        ),
        rate,
        depth=depth,
        dc_cutoff_hz=cutoff,
    )
    prepared = effects.prepare(graph, rate)
    frames = np.arange(rate)
    main_end, key_end = 6007, 1803
    main = 0.15 * np.column_stack(
        [
            np.cos(2 * np.pi * 330 * frames / rate),
            np.sin(2 * np.pi * 880 * frames / rate),
        ]
    )
    main[main_end:] = 0
    levels = np.array([0.6, -0.4])
    key = np.where(frames[:, None] < key_end, levels, 0)
    tangent = np.tan(np.pi * cutoff / rate)
    pole = (1 - tangent) / (1 + tangent)
    step = (1 + pole) / 2 * pole**frames
    step[key_end:] -= step[: rate - key_end].copy()
    expected = main * (1 - depth + depth * step[:, None] * levels)
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=key_end, ordinal=0, input="key"),
        audio_effects.InputEndAction(tick=main_end, ordinal=0, input="main"),
    ]
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        actual = renderer.advance({"main": main, "key": key}, actions, 0, rate)
        assert renderer.drained
        check_audio(tmp_path / f"ring-dc-{backend}.wav", actual, expected)
    live, resumed, drained = callback_audio(
        prepared, {"main": main, "key": key}, actions, split=key_end + 1
    )
    assert drained
    check_audio(tmp_path / "ring-dc-live.wav", live, expected)
    np.testing.assert_array_equal(live, resumed)
