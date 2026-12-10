from pathlib import Path

import numpy as np
import pytest
from test_synth import check_audio

from enge.stereo_analysis import analyze_stereo


@pytest.mark.parametrize("relationship", ["same", "opposed", "quadrature", "silent"])
def test_stereo_meter_and_scope_on_host_audio(
    tmp_path: Path, relationship: str
) -> None:
    rate = 48000
    phase = 2 * np.pi * np.arange(rate) / 128
    left = 0.25 * np.sin(phase)
    match relationship:
        case "same":
            right, expected = 2 * left, 1.0
        case "opposed":
            right, expected = -2 * left, -1.0
        case "quadrature":
            right, expected = 0.5 * np.cos(phase), 0.0
        case _:
            right, expected = np.zeros_like(left), None
    host = np.column_stack([left, right])
    host[0] = 0.75
    result = analyze_stereo(host)
    if expected is None:
        assert result.correlation is None
    else:
        assert result.correlation == pytest.approx(expected, abs=1e-14)
    assert result.linked_peak == pytest.approx(0.25 if expected is None else 0.5)
    assert len(result.phase_points) == 128
    np.testing.assert_array_equal(result.phase_points[0], host[-1024])
    np.testing.assert_array_equal(result.phase_points[-1], host[-1])
    assert analyze_stereo(host[-1024:]) == result
    check_audio(tmp_path / f"stereo-{relationship}.wav", host, host)


def test_stereo_meter_empty_input_and_invalid_audio() -> None:
    result = analyze_stereo(np.empty((0, 2)))
    assert result.correlation is None
    assert result.linked_peak == 0.0
    assert result.phase_points == []
    with pytest.raises(ValueError, match="left and right"):
        analyze_stereo(np.zeros((1, 1)))
    with pytest.raises(ValueError, match="finite"):
        analyze_stereo(np.array([[0.0, np.inf]]))
