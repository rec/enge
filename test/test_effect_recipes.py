from pathlib import Path

import numpy as np
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import effect_recipes, effects


def test_lead_ducks_only_the_matching_backing_band(tmp_path: Path) -> None:
    graph = effect_recipes.frequency_selective_ducking(
        [500, 4000], q=4, threshold_db=-24, maximum_cut_db=6, release_seconds=0.02
    )
    prepared = effects.prepare(
        audio_effects.EffectGraph.model_validate_json(graph.model_dump_json()), 48000
    )
    time = np.arange(48000) / 48000
    frequencies = np.array([80, 500, 4000, 12000])
    tones = np.sin(2 * np.pi * time[:, None] * frequencies)
    backing = tones.sum(axis=1)[:, None] * [0.1, -0.05]
    lead = np.zeros((48000, 1))
    lead[4800:19200, 0] = 0.8 * tones[4800:19200, 1]
    lead[19200:33600, 0] = 0.8 * tones[19200:33600, 2]
    inputs = {"backing": backing, "lead": lead}
    live, replayed, _ = callback_audio(prepared, inputs, [], split=19213)
    np.testing.assert_array_equal(live, replayed)
    np.testing.assert_allclose(live[:4800], backing[:4800], atol=1e-12)
    for stop, band in ((19200, 1), (33600, 2), (48000, None)):
        window = live[stop - 4800 : stop, 0]
        levels = np.abs(np.fft.rfft(window))[frequencies // 10] / 240
        db = 20 * np.log10(levels)
        if band is not None:
            np.testing.assert_allclose(db[band], -6, atol=1e-6)
            db = np.delete(db, band)
        # A bell has finite skirts. Keep the other tones within 0.05 dB.
        np.testing.assert_allclose(db, 0, atol=0.05)
    offline = effects.process_audio(
        prepared, inputs, backend="native", block_frames=509
    )
    check_audio(tmp_path / "duck.wav", live, offline)
