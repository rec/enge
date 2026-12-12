from pathlib import Path

import numpy as np
import pytest
from test_synth import check_audio

from enge.audition import Audition, Results


def test_synchronous_loop_switches_and_reproducible_blind_trials(
    tmp_path: Path,
) -> None:
    time = np.arange(48000) / 48000
    original = np.sin(2 * np.pi * 440 * time[:, None]) * [0.4, -0.2]
    repaired = np.cos(2 * np.pi * 880 * time[:, None]) * [0.1, -0.05]
    loop = Audition(original, repaired, start_frame=1200, stop_frame=13200)
    mixed = np.vstack(
        [
            loop.read("original", 0, 11501),
            loop.read("repaired", 11501, 12503),
            loop.read("difference", 24004, 23996),
        ]
    )
    index = np.arange(48000) % 12000 + 1200
    expected = original[index] - repaired[index]
    expected[:11501] = original[index[:11501]]
    expected[11501:24004] = repaired[index[11501:24004]]
    check_audio(tmp_path / "switch.wav", mixed, expected)

    trials, key = loop.abx(12, seed=42)
    assert {t.original for t in key.trials} == {"A", "B"}
    assert {t.answer for t in key.trials} == {"A", "B"}
    assert any(t.original != t.answer for t in key.trials)
    responses = []
    for trial, assignment in zip(trials, key.trials, strict=True):
        a = trial.read("A", 0, 12000)
        b = trial.read("B", 0, 12000)
        x = trial.read("X", 0, 12000)
        np.testing.assert_allclose(np.mean(a**2), np.mean(b**2))
        assert not np.array_equal(a, b)
        np.testing.assert_allclose(
            a if assignment.original == "A" else b, original[1200:13200] / 4
        )
        np.testing.assert_array_equal(x, a if assignment.answer == "A" else b)
        responses.append(assignment.answer)
    path = tmp_path / "responses.json"
    with pytest.raises(ValueError, match="one response"):
        key.export(path, responses[:-1])
    assert key.export(path, responses) == 12
    saved = Results.model_validate_json(path.read_bytes())
    assert saved.responses == responses
    _, repeat = loop.abx(12, seed=saved.key.seed)
    assert repeat == saved.key
