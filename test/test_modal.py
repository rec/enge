from pathlib import Path

import numpy as np
import pytest
from test_effects import graph_input
from test_modulated_multitap import replay_audio
from test_rubberband import write_wav
from ufor import audio_effects
from ufor.samples.processing import ModalBankSettings, ModalMode

from enge import effects
from enge.modal import fit_modes


def test_fit_struck_body_ignores_sustained_tone(tmp_path: Path) -> None:
    time = np.arange(48000) / 48000
    expected = [(231.7, 0.6, 1.8), (718.2, 0.25, 0.55)]
    strike = 0.1 * np.sin(2 * np.pi * 1100 * time)
    for frequency, gain, decay in expected:
        strike += gain * 0.001 ** (time / decay) * np.sin(2 * np.pi * frequency * time)
    write_wav(tmp_path / "strike.wav", strike[:, None])
    modes = fit_modes(strike)
    for mode, (frequency, gain, decay) in zip(modes, expected, strict=True):
        assert mode.frequency_hz == pytest.approx(frequency, abs=0.1)
        assert mode.gain == pytest.approx(gain, rel=0.01)
        assert mode.decay_seconds == pytest.approx(decay, rel=0.01)
    assert fit_modes(strike, maximum_modes=1) == modes[:1]
    assert fit_modes(np.zeros_like(strike)) == []


def test_modal_tail_retunes_and_damps_across_checkpoint(tmp_path: Path) -> None:
    bank = ModalBankSettings(
        modes=[
            ModalMode(frequency_hz=220, gain=0.8, decay_seconds=1),
            ModalMode(frequency_hz=610, gain=-0.2, decay_seconds=0.4),
            ModalMode(frequency_hz=24000, gain=1, decay_seconds=1),
        ],
        mix=0.75,
    )
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [audio_effects.ModalBank(name="body", bank=bank)],
        48000,
    )
    source = np.zeros((48000, 2))
    source[0] = [0.5, -0.25]
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=1, ordinal=0, input="main"),
        audio_effects.ParameterAction(
            tick=2001,
            ordinal=0,
            processor="body",
            parameter="transpose_cents",
            value=1200,
        ),
        audio_effects.ParameterAction(
            tick=4001, ordinal=0, processor="body", parameter="damping", value=0.5
        ),
    ]
    frames = np.arange(48000)
    cycles = (frames + np.maximum(0, frames - 2000)) / 48000
    decay = (frames + 9 * np.maximum(0, frames - 4000)) / 48000
    wet = sum(
        m.gain
        * np.cos(2 * np.pi * m.frequency_hz * cycles)
        * 0.001 ** (decay / m.decay_seconds)
        for m in bank.modes[:2]
    )
    expected = source * 0.25 + np.asarray(wet)[:, None] * source[0] * 0.75
    replay_audio(tmp_path, graph, source, actions, expected, True, split=3001)
