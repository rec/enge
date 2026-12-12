from pathlib import Path

import numpy as np
import pytest
from test_synth import check_audio

from enge import effects
from enge.response import Impulse, Sweep


def test_recover_delayed_filter_and_reflection(tmp_path: Path) -> None:
    sweep = Sweep(frames=48000, tail_frames=48000)
    source = sweep.stimulus()
    inverse = sweep.inverse(regularization_db=-150)
    unit = np.fft.irfft(np.fft.rfft(source) * np.fft.rfft(inverse), n=len(source))
    check_audio(
        tmp_path / "inverse.wav", unit[:, None], np.eye(len(unit), 1), atol=1e-7
    )
    assert source[480] == pytest.approx(10 ** (-18 / 20))
    assert source[5280] == 0 and source[-48001] == pytest.approx(0, abs=1e-14)
    assert not source[-48000:].any()
    # A recorded loopback includes 87 frames of converter latency.
    ref = np.roll(source, 87) * 0.7
    recorded = (
        0.6 * np.roll(ref, 121) + 0.3 * np.roll(ref, 122) - 0.25 * np.roll(ref, 2521)
    )
    raw = sweep.recover(recorded, reference=ref, regularization_db=-150)
    assert raw.arrival_frame == 121
    expected = np.zeros(48000)
    expected[[121, 122, 2521]] = [0.6, 0.3, -0.25]
    check_audio(
        tmp_path / "response.wav", raw.samples[:, None], expected[:, None], atol=1e-7
    )
    assert sweep.recover(recorded).arrival_frame == 208
    direct = raw.window(121, 1121, fade_out=48)
    assert direct.samples[-1] == 0 and raw.samples[2521] == pytest.approx(-0.25)
    spectrum = direct.spectrum(48000)
    assert spectrum.frequency_hz[12000] == 12000
    assert spectrum.magnitude[12000] == pytest.approx(abs(0.6 - 0.3j))
    assert spectrum.phase_radians[12000] == pytest.approx(np.angle(0.6 - 0.3j))
    assert spectrum.group_delay_frames[0] == pytest.approx(1 / 3, abs=1e-5)
    delay = Impulse(np.roll(np.eye(1, 48000)[0], 121)).spectrum()
    np.testing.assert_allclose(delay.group_delay_frames, 121, atol=1e-10)
    null = Impulse(np.array([1.0, -1.0])).spectrum()
    assert np.isnan(null.group_delay_frames[0]) and np.isnan(null.phase_radians[0])
    prepared = direct.convolution(128)
    audio = source[:48000, None]
    expected = np.zeros_like(audio)
    expected[128:, 0] = np.convolve(audio[:, 0], [0.6, 0.3])[: 48000 - 128]
    for backend in ("numpy", "native"):
        actual = effects.process_audio(
            prepared, {"main": audio}, backend=backend, block_frames=513
        )
        check_audio(tmp_path / f"room-{backend}.wav", actual, expected, atol=1e-7)


def test_band_decay_needs_sufficient_range(tmp_path: Path) -> None:
    noise = np.random.default_rng(42).standard_normal(96000)
    envelope = 10 ** (-3 * np.arange(len(noise)) / (48000 * 0.8))
    impulse = Impulse(noise * envelope)
    for low, high in [(500, 1000), (2000, 4000)]:
        band = impulse.decay(low, high)
        assert band.t20_seconds == pytest.approx(0.8, abs=0.1)
        assert band.noise_rms < 1e-6
    noisy = Impulse(noise * (envelope + 0.25))
    assert noisy.decay(500, 1000).t20_seconds is None
    assert noisy.noise_rms > 0.2
    assert noisy.arrival_frame is None or noisy.arrival_frame < 1000
    assert Impulse(np.zeros(48000)).arrival_frame is None
    check_audio(
        tmp_path / "decay.wav",
        impulse.window(0, 48000).samples[:, None],
        (noise[:48000] * envelope[:48000])[:, None],
    )


def test_invalid_capture_and_reference() -> None:
    sweep = Sweep()
    with pytest.raises(ValueError, match="complete"):
        sweep.recover(np.ones(48000))
    with pytest.raises(ValueError, match="Silent"):
        sweep.inverse(reference=np.zeros_like(sweep.stimulus()))
    with pytest.raises(ValueError, match="range"):
        Sweep(low_hz=1500, high_hz=800)
    with pytest.raises(ValueError, match="fit"):
        Impulse(np.ones(48)).window(0, 47, fade_out=48)
