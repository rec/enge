from pathlib import Path

import numpy as np
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import effect_recipes, effects


def test_spectral_chord_changes_only_on_selected_onsets(tmp_path: Path) -> None:
    intervals = [-500, 0, 400]
    graph = effect_recipes.rhythmic_spectral_capture(
        175.78125, intervals_cents=intervals, delay_beats=(0.125, 0.25)
    )
    prepared = effects.prepare(graph, 48000)
    frames = np.arange(48000)
    frequency = np.where(frames < 6000, 480, 960)
    signal = np.sin(2 * np.pi * frames * frequency / 48000)[:, None] * [0.2, 0.1]
    signal[:2500, 1] = 0.1 * np.sin(2 * np.pi * frames[:2500] * 1125 / 48000)
    signal[22400:] = 0
    inputs = {"main": signal}
    actions: list[audio_effects.EffectAction] = [
        audio_effects.CaptureAction(tick=t, processor=f"voice{i}", ordinal=i)
        for t in (5500, 22016)
        for i in range(3)
    ]
    actions.extend(
        audio_effects.FreezeAction(
            tick=39000, processor=f"voice{i}", ordinal=i, frozen=False
        )
        for i in range(3)
    )
    actual, replayed, _ = callback_audio(prepared, inputs, actions, split=22017)
    np.testing.assert_array_equal(actual, replayed)
    # The 1125 Hz band arrives after 8 hops, 480 Hz after 16, plus graph latency.
    for channel, delay in ((1, 2048), (0, 4096)):
        start = prepared.latency_frames + delay + 768
        np.testing.assert_allclose(
            actual[start : start + 768, channel], signal[768:1536, channel], atol=0.005
        )
    for start, hz in ((12000, 480), (31000, 960)):
        window = actual[start : start + 8000, 0] * np.hanning(8000)
        spectrum = np.abs(np.fft.rfft(window, n=48000))
        for cents in intervals:
            target = round(hz * 2 ** (cents / 1200))
            band = spectrum[target - 8 : target + 9]
            assert abs(np.argmax(band) - 8) <= 1
            assert band.max() > 10
    for backend in ("numpy", "native"):
        player = effects.OfflineEffects(prepared, backend)
        blocks = []
        for start in range(0, 48000, 509):
            stop = min(start + 509, 48000)
            batch = [a for a in actions if start <= a.tick < stop]
            blocks.append(
                player.advance({"main": signal[start:stop]}, batch, start, stop)
            )
            if start <= 22016 < stop:
                saved = effects.EffectSnapshot.model_validate_json(
                    player.snapshot().model_dump_json()
                )
                player = effects.OfflineEffects(
                    prepared, "native" if backend == "numpy" else "numpy"
                )
                player.restore(saved)
        check_audio(tmp_path / f"chord-{backend}.wav", actual, np.vstack(blocks))


def test_room_preserves_reflections_and_overlap_energy_at_both_decays(
    tmp_path: Path,
) -> None:
    response = np.random.default_rng(42).normal(0, 0.003, (4800, 2))
    response[[100, 430, 805]] = [[0.5, 0.4], [0.1, -0.08], [-0.12, 0.05]]
    response.setflags(write=False)
    impulse = np.zeros((48000, 1))
    impulse[0] = 1
    inputs = {"main": impulse}
    tails = []
    for decay in (0.25, 2):
        room = effect_recipes.hybrid_room(response, 48000, decay_seconds=decay)
        actual, replayed, _ = callback_audio(room, inputs, [], split=3981)
        np.testing.assert_array_equal(actual, replayed)
        aligned = actual[room.latency_frames :]
        np.testing.assert_allclose(aligned[:2880], response[:2880], atol=1e-12)
        np.testing.assert_allclose(
            np.sum(aligned[2880:4800] ** 2), np.sum(response[2880:] ** 2), rtol=1e-10
        )
        tails.append(np.sum(aligned[24000:] ** 2))
        offline = effects.process_audio(
            room, inputs, backend="native", block_frames=509
        )
        check_audio(tmp_path / f"room-{decay}.wav", actual, offline)
    assert tails[1] > 100 * tails[0] > 0


def test_whistle_and_overtone_follow_pitch_then_release_on_noise(
    tmp_path: Path,
) -> None:
    graph = effect_recipes.pitch_following_resonance()
    prepared = effects.prepare(
        audio_effects.EffectGraph.model_validate_json(graph.model_dump_json()), 48000
    )
    time = np.arange(48000) / 48000
    phase = 2 * np.pi * time * np.where(time < 0.3, 400, 600)
    tone = 0.4 * np.sin(phase) + 0.2 * np.sin(2 * phase) + 0.05 * np.sin(4 * phase)
    signal = tone[:, None] * [1, 0.5]
    signal[28800:] = np.random.default_rng(42).uniform(-0.4, 0.4, (19200, 2))
    inputs = {"main": signal}
    live, replayed, _ = callback_audio(prepared, inputs, [], split=14513)
    np.testing.assert_array_equal(live, replayed)
    for stop, hz in ((14400, 400), (28800, 600)):
        window = live[stop - 4800 : stop, 0]
        bins = np.array([1, 2, 4]) * (hz // 10)
        levels = np.abs(np.fft.rfft(window))[bins] / 2400
        cuts = 20 * np.log10(levels / [0.4, 0.2, 0.05])
        np.testing.assert_allclose(cuts, [-9, -9, 0], atol=0.5)
    np.testing.assert_allclose(live[-4800:], signal[-4800:], atol=1e-7)
    offline = effects.process_audio(
        prepared, inputs, backend="native", block_frames=509
    )
    check_audio(tmp_path / "whistle.wav", live, offline)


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
