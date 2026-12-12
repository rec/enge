from pathlib import Path

import numpy as np
from test_synth import check_audio

from enge.restoration import NoiseProfile, learn_noise, reduce_noise


def test_learn_surface_noise_without_clicks_and_preserve_a_fading_tone(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    white = rng.normal(0, 0.006, 48001)
    noise = np.column_stack([np.diff(white), white[:-1] + white[1:]])
    frames = np.arange(48000)
    envelope = np.where(frames < 16000, 0, np.exp(-(frames - 16000) / 14000))
    clean = (
        envelope[:, None]
        * 0.25
        * np.sin(2 * np.pi * frames[:, None] * [750, 9000] / 48000)
    )
    source = clean + noise
    source[6000, 0] += 0.9
    source.setflags(write=False)
    profile = learn_noise(source, 0, 12000)
    assert profile.windows_used[0] == profile.windows_used[1] - 4
    saved = NoiseProfile.model_validate_json(profile.model_dump_json())
    result = reduce_noise(source, saved)
    preview = reduce_noise(source, saved, start_frame=13753, stop_frame=40137)
    np.testing.assert_array_equal(preview, result[13753:40137])
    np.testing.assert_array_equal(reduce_noise(source, saved, maximum_cut_db=0), source)
    # A profile with the two spectra swapped should leave more residual noise.
    wrong = reduce_noise(source[:, ::-1], saved)[:, ::-1]
    for window in (slice(18000, 26000), slice(38000, 47000)):
        residual = np.std(result[window] - clean[window], axis=0)
        assert np.all(residual < 0.65 * np.std(noise[window], axis=0))
        assert np.all(residual < 0.85 * np.std(wrong[window] - clean[window], axis=0))
        level = np.sum(result[window] * clean[window], axis=0) / np.sum(
            clean[window] ** 2, axis=0
        )
        np.testing.assert_allclose(level, 1, atol=0.01)
    limited = reduce_noise(source, saved, maximum_cut_db=3)
    assert np.all(
        np.std(limited[8000:14000], axis=0)
        >= 10 ** (-3 / 20) * np.std(noise[8000:14000], axis=0)
    )
    split = 32769
    resumed = np.vstack(
        [
            reduce_noise(source, profile, stop_frame=split),
            reduce_noise(source, saved, start_frame=split),
        ]
    )
    check_audio(tmp_path / "surface.wav", resumed, result)
