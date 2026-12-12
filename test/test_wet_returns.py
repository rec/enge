from pathlib import Path

import numpy as np
import pytest
from test_effects import graph_input
from test_reverb import reverb_graph
from test_synth import check_audio
from ufor import audio_effects

from enge import effects
from enge.wet_returns import WetReturns


def returns() -> tuple[effects.PreparedEffects, effects.PreparedEffects]:
    delay = audio_effects.TapDelay(
        name="echo", delay_seconds=0.001, maximum_delay_seconds=0.01, feedback=0.5
    )
    limiter = audio_effects.Limiter(
        name="look", lookahead_seconds=0.00025, ceiling_db=0
    )

    def prepare(processors: list[audio_effects.Processor]) -> effects.PreparedEffects:
        return effects.prepare(
            effects.serial_graph(
                audio_effects.AttachmentScope.master, graph_input(), processors, 48000
            ),
            48000,
        )

    return prepare([delay]), prepare([*reverb_graph().processors, limiter])


def test_reverse_does_not_cut_off_echo_or_duplicate_dry_impulse(tmp_path: Path) -> None:
    graphs = returns()
    audio = np.zeros((48000, 2))
    audio[0, 0] = 1
    audio[13, 1] = 0.5
    positions = np.zeros(48000)
    positions[1:49] = 1
    player = WetReturns(*graphs, backend="numpy")
    assert player.latency_frames == 12
    expected = player.advance(audio, positions)
    np.testing.assert_array_equal(np.flatnonzero(expected[:60, 0]), [12])
    assert expected[12, 0] == 1
    assert expected[25, 1] == 0.5
    assert expected[60, 0] == 1
    assert expected[108, 0] == 0.5
    first = audio_effects.reverb_delay_frames(48000)[0]
    assert np.any(expected[25 + first :, 1])
    actual = np.empty_like(audio)
    player = WetReturns(*graphs)
    for start, end in ((0, 1), (1, 47), (47, 174)):
        actual[start:end] = player.advance(audio[start:end], positions[start:end])
        if end == 47:
            checkpoint = player.snapshot()
            player = WetReturns(*graphs)
            player.restore(checkpoint)
    for start in range(174, len(audio), 512):
        end = start + 512
        actual[start:end] = player.advance(audio[start:end], positions[start:end])
    check_audio(tmp_path / "reversible.wav", actual, expected)


def test_one_way_tail_has_explicit_cutoff(tmp_path: Path) -> None:
    graphs = returns()
    audio = np.zeros((48000, 2))
    audio[0, 0] = 1
    positions = np.ones(48000)
    positions[0] = 0
    player = WetReturns(*graphs, tail_frames=80)
    head = player.advance(audio[:43], positions[:43])
    restored = WetReturns(*graphs, tail_frames=80)
    restored.restore(player.snapshot())
    with pytest.raises(ValueError, match="reverse"):
        restored.advance(audio[43:45], np.zeros(2))
    actual = np.concatenate((head, restored.advance(audio[43:], positions[43:])))
    expected = np.zeros_like(audio)
    expected[[12, 60], 0] = 1
    check_audio(tmp_path / "one-way.wav", actual, expected)
    with pytest.raises(ValueError, match="fully wet"):
        WetReturns(graphs[0], effects.prepare(reverb_graph(mix=0.5), 48000))
