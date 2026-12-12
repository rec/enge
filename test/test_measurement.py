import wave
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from test_synth import check_audio
from ufor.events import Trigger
from ufor.samples.instrument import SampleInstrumentScore

from enge import live, measurement, sample_instrument


def test_stimulus_wav_matches_native_channel_sequence(tmp_path: Path) -> None:
    signal = measurement.multitone([500, 3000], 24000, fade_frames=240)
    assert np.mean(signal**2) == pytest.approx(0.01)
    assert signal[0] == signal[-1] == 0
    spectrum = np.abs(np.fft.rfft(signal))
    assert set(np.argsort(spectrum)[-2:]) == {250, 1500}
    path = tmp_path / "stimulus.wav"
    score, assets = measurement.export_sequence(
        path,
        signal,
        channels=["left", "right"],
        order=["right", "left", "right"],
        gap_frames=1200,
    )
    score = SampleInstrumentScore.model_validate_json(score.model_dump_json())
    pin = score.assets[0].content
    assert pin and pin.sha256 == sha256(path.read_bytes()).hexdigest()
    with wave.open(str(path)) as stream:
        assert stream.getframerate() == 48000
        data = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i4")
    expected = data.reshape(-1, 2).astype(float) / 2**31
    np.testing.assert_allclose(expected[:24000, 1], signal, atol=2**-32, rtol=0)
    assert not expected[:25200, 0].any()
    assert not expected[24000:25200].any()
    np.testing.assert_array_equal(expected[:25200, 1], expected[25200:50400, 0])
    np.testing.assert_array_equal(expected[:25200], expected[50400:])
    prepared = sample_instrument.prepare(score, assets)
    actions = sample_instrument.prepare_trace(
        prepared,
        [Trigger(tick=0, ordinal=0, part="main", trigger_id="run", key=36)],
        seed=0,
    ).actions
    engine = live.NativeLiveEngine(
        {"test": sample_instrument.PersistentSampler(prepared)}, 511
    )
    output = np.empty_like(expected)
    for start in range(0, len(output), 511):
        end = min(start + 511, len(output))
        engine.advance_into(
            {"test": list(actions) if not start else []},
            [],
            start,
            end,
            output[start:end],
        )
    np.testing.assert_array_equal(output, expected)


def test_seeded_noise_has_requested_band_and_level(tmp_path: Path) -> None:
    burst = measurement.band_noise(500, 2000, seed=17)
    check_audio(
        tmp_path / "band.wav",
        burst[:, None],
        measurement.band_noise(500, 2000, seed=17)[:, None],
    )
    assert np.mean(burst**2) == pytest.approx(0.01)
    spectrum = np.abs(np.fft.rfft(burst))
    assert np.max(spectrum[:500]) < 1e-10
    assert np.max(spectrum[2001:]) < 1e-10
    assert np.min(spectrum[500:2001]) > 0.001
    with pytest.raises(ValueError, match="clip"):
        measurement.multitone([1000], rms_dbfs=-1)
