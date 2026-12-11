from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from test_modulated_multitap import replay_audio
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects
from ufor.control import TempoMap

from enge import effects


def input_stream(stereo: bool) -> audio_effects.GraphInput:
    return audio_effects.GraphInput(
        name="main",
        channels=["left", "right"] if stereo else ["centre"],
        source=audio_effects.MainStream(),
    )


def source_audio(stereo: bool, active_frames: int = 36003) -> np.ndarray:
    time = np.arange(48000) / 48000
    source = np.column_stack(
        [
            0.1 * np.sin(2 * np.pi * f * time) + 0.03 * np.cos(6 * np.pi * f * time)
            for f in ([220, 330] if stereo else [220])
        ]
    )
    source[active_frames:] = 0
    return source


def delayed_audio(
    source: np.ndarray, depth: float, rate: float, phase: float
) -> np.ndarray:
    frames = np.arange(48000)
    positions = frames - np.maximum(
        1, 48000 * (0.005 + depth * np.sin(2 * np.pi * (rate * frames / 48000 + phase)))
    )
    return np.column_stack(
        [
            np.interp(
                positions,
                np.arange(-1, 48000),
                np.concatenate([[0], source[:, c]]),
                left=0,
                right=0,
            )
            for c in range(source.shape[1])
        ]
    )


@pytest.mark.parametrize(
    "stereo,depth,phase",
    [(False, 0, 0.25), (True, 0.1, 0.25), (True, 1, 0.25), (False, 0.5, 0.125)],
)
def test_tremolo_matches_linear_amplitude_and_shared_phase_across_replay(
    tmp_path: Path, stereo: bool, depth: float, phase: float
) -> None:
    rate_hz, input_end = 25, 2403
    graph = audio_effects.tremolo_graph(
        "pulse",
        audio_effects.AttachmentScope.master,
        input_stream(stereo),
        48000,
        rate_hz=rate_hz,
        depth=depth,
        phase=phase,
    )
    source = source_audio(stereo, input_end)
    time = np.arange(input_end) / 48000
    gain = 1 - depth / 2 + depth / 2 * np.sin(2 * np.pi * (rate_hz * time + phase))
    expected = np.zeros_like(source)
    expected[:input_end] = source[:input_end] * gain[:, None]
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main")
    ]
    replay_audio(tmp_path, graph, source, actions, expected, True, split=1003)


def test_rhythmic_gate_observes_step_edges_when_host_tempo_changes(
    tmp_path: Path,
) -> None:
    pattern = [1.0, 0.0, 0.6, 0.25]
    graph = audio_effects.rhythmic_gate_graph(
        "gate",
        audio_effects.AttachmentScope.master,
        input_stream(True),
        48000,
        pattern,
        Fraction(1, 4),
    )
    tempo_map = TempoMap.model_validate(
        {
            "points": [
                {"at_seconds": 0, "beat": 0, "bpm": 2400},
                {"at_seconds": "1/40", "beat": 1, "bpm": 4800},
            ]
        }
    )
    prepared = effects.prepare(graph, 48000, tempo_map)
    tempo_change, input_end = 1200, 1803
    source = source_audio(True, input_end)
    frame = np.arange(input_end)
    step = np.where(
        frame < tempo_change, frame // 300, 4 + (frame - tempo_change) // 150
    )
    expected = np.zeros_like(source)
    expected[:input_end] = (
        source[:input_end] * np.asarray(pattern)[step % len(pattern), None]
    )
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main")
    ]
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        actual = renderer.advance({"main": source}, actions, 0, 48000)
        assert renderer.drained
        check_audio(tmp_path / f"rhythmic-gate-{backend}.wav", actual, expected)
    actual, replay, drained = callback_audio(
        prepared, {"main": source}, actions, split=tempo_change - 23
    )
    assert drained
    check_audio(tmp_path / "rhythmic-gate-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)


def test_auto_pan_matches_equal_power_channel_gains_through_replay(
    tmp_path: Path,
) -> None:
    rate_hz, input_end = 25, 3603
    graph = audio_effects.auto_pan_graph(
        "pan",
        audio_effects.AttachmentScope.master,
        input_stream(False),
        48000,
        rate_hz=rate_hz,
        depth=0.8,
        phase=0.125,
    )
    source = source_audio(False, input_end)
    position = 0.5 + 0.4 * np.sin(
        2 * np.pi * (rate_hz * np.arange(48000) / 48000 + 0.125)
    )
    angle = position * np.pi / 2
    expected = source * np.column_stack([np.cos(angle), np.sin(angle)])
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main")
    ]
    replay_audio(tmp_path, graph, source, actions, expected, True, split=1801)


@pytest.mark.parametrize(
    "stereo,depth,rate,phase",
    [(False, 0, 40, 0), (True, 0.0005, 40, 0), (False, 0.0005, 28, 0.125)],
)
def test_vibrato_matches_fractional_delay_bias_and_shared_motion_across_replay(
    tmp_path: Path, stereo: bool, depth: float, rate: float, phase: float
) -> None:
    graph = audio_effects.vibrato_graph(
        "pitch",
        audio_effects.AttachmentScope.master,
        input_stream(stereo),
        48000,
        depth_seconds=depth,
        rate_hz=rate,
        phase=phase,
    )
    input_end = 1803
    source = source_audio(stereo, input_end)
    expected = delayed_audio(source, depth, rate, phase)
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main")
    ]
    replay_audio(tmp_path, graph, source, actions, expected, True, split=877)


def test_vibrato_warm_bypass_keeps_shared_motion_and_history(tmp_path: Path) -> None:
    graph = audio_effects.vibrato_graph(
        "pitch", audio_effects.AttachmentScope.master, input_stream(True), 48000
    )
    input_end = 12003
    bypass_at, resume_at = 3003, 7007
    source = source_audio(True, input_end)
    wet = delayed_audio(source, 0.0005, 5, 0)
    frames = np.arange(48000)
    mix = (
        1
        - np.clip((frames - bypass_at) / 64, 0, 1)
        + np.clip((frames - resume_at) / 64, 0, 1)
    )
    expected = source + mix[:, None] * (wet - source)
    actions: list[audio_effects.EffectAction] = [
        audio_effects.BypassAction(
            tick=bypass_at, ordinal=0, processor="pitch", bypassed=True
        ),
        audio_effects.BypassAction(
            tick=resume_at, ordinal=0, processor="pitch", bypassed=False
        ),
        audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main"),
    ]
    replay_audio(tmp_path, graph, source, actions, expected, True, split=5003)


def test_tremolo_stop_ends_immediately(tmp_path: Path) -> None:
    graph = audio_effects.tremolo_graph(
        "pulse",
        audio_effects.AttachmentScope.master,
        input_stream(True),
        48000,
        depth=1,
    )
    source = source_audio(True)
    time = np.arange(48000) / 48000
    expected = source * (0.5 + 0.5 * np.sin(2 * np.pi * (5 * time + 0.25)))[:, None]
    stop = 2407
    expected[stop:] = 0
    actions: list[audio_effects.EffectAction] = [
        audio_effects.StopAction(tick=stop, ordinal=0)
    ]
    replay_audio(tmp_path, graph, source, actions, expected, True, split=1703)
