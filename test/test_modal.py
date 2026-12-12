from pathlib import Path

import numpy as np
import pytest
from test_rubberband import write_wav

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
