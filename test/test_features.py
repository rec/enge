from pathlib import Path

import numpy as np
import pytest
from test_noise import score, trigger
from test_synth import check_audio
from ufor import synth_trace

from enge import features, noise


def observed(track: features.Track, index: int) -> float:
    value = track.values[index]
    assert value is not None
    return value


def test_tone_noise_and_gaps_retain_source_frames(tmp_path: Path) -> None:
    x = np.zeros((144000, 2))
    t = np.arange(48000) / 48000
    x[24000:72000, 1] = 0.5 * np.sin(2 * np.pi * 440 * t)
    x[96000:, 1] = np.random.default_rng(42).normal(0, 0.1, len(t))
    bands = {
        "low": features.Band(low_hz=250, high_hz=600),
        "high": features.Band(low_hz=8000, high_hz=24000),
    }
    tracks = features.extract(x, channel=1, bands=bands)
    assert tracks.channel == 1 and tracks.frames == 144000
    assert tracks.onsets[0] in range(24000, 24005)
    assert 96000 in tracks.onsets
    assert tracks.pitch_hz.frames[100] == 48000
    assert tracks.pitch_hz.values[100] == pytest.approx(440, abs=1)
    assert observed(tracks.confidence, 100) > 0.99
    assert tracks.amplitude.values[100] == pytest.approx(0.35, abs=0.01)
    assert observed(tracks.transient, 50) > 0.49
    assert observed(tracks.flux, 50) > observed(tracks.flux, 100)
    assert tracks.centroid_hz.values[100] == pytest.approx(440, abs=0.1)
    assert tracks.energy["low"].values[100] == pytest.approx(0.125, abs=0.001)
    assert observed(tracks.energy["high"], 100) < 1e-8
    assert observed(tracks.harmonicity, 100) > 0.99
    assert tracks.momentary_lufs.frames[9] == 48000
    assert -10.5 < observed(tracks.momentary_lufs, 9) < -9
    assert tracks.pitch_hz.values[175] is None
    assert tracks.pitch_hz.values[250] is None
    assert observed(tracks.noisiness, 250) > 0.4
    assert observed(tracks.brightness, 250) > 0.85
    assert observed(tracks.energy["high"], 250) > 0.004
    loaded = features.Features.model_validate_json(tracks.model_dump_json())
    assert loaded == tracks
    curve = loaded.pitch_hz.sample(np.arange(len(x)))
    assert np.isnan(curve[84001])
    assert curve[48123] == pytest.approx(440, abs=1)
    with pytest.raises(ValueError, match="gaps"):
        loaded.pitch_hz.controls("note", 200, 800)
    events = loaded.pitch_hz.controls("note", 200, 800, gap=0)
    assert events[175].value == 0 and events[100].value == pytest.approx(0.4, abs=0.002)
    # The RMS lane should reconstruct the known gate on complete 10 ms blocks.
    gate = np.repeat(np.asarray(loaded.amplitude.values, dtype=float), 480)
    expected = np.sqrt(np.mean(x[:, 1].reshape(-1, 480) ** 2, axis=1))
    check_audio(
        tmp_path / "envelope.wav",
        gate[:, None],
        np.repeat(expected, 480)[:, None],
    )


def test_full_rate_pitch_on_an_integer_period(tmp_path: Path) -> None:
    t = np.arange(48000) / 48000
    tone = np.sin(2 * np.pi * 1000 * t)
    tracks = features.extract(tone[:, None])
    assert tracks.pitch_hz.values[50] == pytest.approx(1000, abs=1e-6)
    pitch = tracks.pitch_hz.sample(np.arange(48000))
    reference = tone.copy()
    # Exclude edge windows containing zero padding.
    reference[:2400] = reference[-2400:] = 0
    rendered = np.sin(2 * np.pi * t * pitch)
    rendered[:2400] = rendered[-2400:] = 0
    check_audio(
        tmp_path / "pitch.wav", rendered[:, None], reference[:, None], atol=1e-8
    )


def test_audio_envelope_drives_noise_filter_after_reload(tmp_path: Path) -> None:
    source = np.zeros((48000, 1))
    source[12000:36000, 0] = 0.25
    track = features.extract(source).amplitude
    restored = features.Track.model_validate_json(track.model_dump_json())
    controls = restored.controls(
        "color", 0, 0.25, part="main", trigger_id="note", first_ordinal=1
    )
    assert [c.tick for c in controls if c.value == 1] == list(range(12000, 36000, 480))
    document = score()
    prepared = noise.prepare(document)
    actions = synth_trace.prepare(document.body, [trigger(), *controls], seed=9).actions
    expected = noise.OfflineNoise(prepared).advance(list(actions), 0, 48000)
    baseline = synth_trace.prepare(document.body, [trigger()], seed=9).actions
    dry = noise.OfflineNoise(prepared).advance(list(baseline), 0, 48000)
    np.testing.assert_array_equal(expected[:12000], dry[:12000])
    assert np.std(expected[24000:36000]) > 1.5 * np.std(dry[24000:36000])
    live = noise.PersistentNoise(prepared, action_capacity=128)
    parts = []
    for start in range(0, 48000, 997):
        stop = min(48000, start + 997)
        parts.append(
            live.advance([a for a in actions if start <= a.tick < stop], start, stop)
        )
    check_audio(tmp_path / "control.wav", np.concatenate(parts), expected)


def test_reject_ambiguous_frames_and_unresolved_bands() -> None:
    with pytest.raises(ValueError, match="increasing"):
        features.Track(frames=[7, 7], values=[0.0, 1.0])
    with pytest.raises(ValueError, match="bins"):
        features.extract(
            np.zeros((48000, 1)), bands={"narrow": features.Band(low_hz=2, high_hz=3)}
        )
