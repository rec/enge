"""Reproducible digital test signals. Levels are RMS relative to amplitude 1."""

import wave
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from ufor.oscillator import Oscillator, Waveform
from ufor.samples.instrument import SampleInstrumentScore
from ufor.samples.processing import ChannelRoute

from . import noise, presets, slices, synth


def multitone(
    frequencies_hz: list[float],
    frames: int = 48000,
    *,
    sample_rate: int = 48000,
    rms_dbfs: float = -20,
    fade_frames: int = 0,
) -> np.ndarray:
    """Make one sine or an equal-amplitude burst. Level includes both cosine fades."""
    if (
        frames < 2
        or not frequencies_hz
        or not all(0 < f < sample_rate / 2 for f in frequencies_hz)
    ):
        raise ValueError("Provide frequencies strictly between DC and Nyquist")
    if not 0 <= 2 * fade_frames <= frames:
        raise ValueError("Fades must fit in the burst")
    signal = np.zeros(frames)
    sine = Oscillator(waveform=Waveform.sine)
    for frequency in frequencies_hz:
        signal += synth.waveform_samples(sine, 0, frames, sample_rate / frequency)
    if fade_frames:
        fade = np.sin(np.arange(fade_frames) * (np.pi / 2 / fade_frames)) ** 2
        signal[:fade_frames] *= fade
        signal[-fade_frames:] *= fade[::-1]
    return _calibrate(signal, rms_dbfs)


def band_noise(
    low_hz: float,
    high_hz: float,
    frames: int = 48000,
    *,
    sample_rate: int = 48000,
    rms_dbfs: float = -20,
    seed: int = 0,
) -> np.ndarray:
    """Keep the inclusive FFT bins of a seeded, periodically repeatable noise burst."""
    if frames < 2 or not 0 < low_hz <= high_hz <= sample_rate / 2:
        raise ValueError("Specify a positive noise band within Nyquist")
    spectrum = np.fft.rfft(noise.noise_samples(seed, 0, frames)[:, 0])
    frequencies = np.fft.rfftfreq(frames, 1 / sample_rate)
    spectrum[(frequencies < low_hz) | (frequencies > high_hz)] = 0
    return _calibrate(np.fft.irfft(spectrum, n=frames), rms_dbfs)


def export_sequence(
    path: Path,
    signal: np.ndarray,
    *,
    channels: list[str],
    order: list[str],
    gap_frames: int = 0,
    sample_rate: int = 48000,
) -> tuple[SampleInstrumentScore, dict[str, np.ndarray]]:
    """Write a PCM32 WAV and return its pinned uFor score and exact playback arrays.

    Trigger key 36 once. Each name in order plays the same mono burst followed
    by gap_frames of silence, including after the last channel for room decay.
    """
    if (
        not channels
        or len(set(channels)) != len(channels)
        or not order
        or not set(order) <= set(channels)
    ):
        raise ValueError("Sequence must use declared, unique output channels")
    if gap_frames < 0 or sample_rate <= 0 or signal.ndim != 1 or not signal.size:
        raise ValueError("Expected mono samples, a positive rate and a nonnegative gap")
    quantized = np.rint(signal.astype(np.float64) * 2**31)
    if not np.all((quantized >= -(2**31)) & (quantized < 2**31)):
        raise ValueError("Signal exceeds the PCM32 range")
    step = len(signal) + gap_frames
    pcm = np.zeros((step * len(order), len(channels)), dtype="<i4")
    for i, name in enumerate(order):
        pcm[i * step : i * step + len(signal), channels.index(name)] = quantized
    buffer = BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(len(channels))
        stream.setsampwidth(4)
        stream.setframerate(sample_rate)
        stream.writeframes(pcm.tobytes())
    encoded = buffer.getvalue()
    routes = [ChannelRoute(input=c, output=c, gain=1) for c in channels]
    document = presets.instrument_interface(
        "stimulus", "Measurement stimulus", sample_rate, channels
    )
    document.update(
        kind="instrument",
        body=slices.slice_body("stimulus", [0, len(pcm)], routes),
        assets=[
            {
                "name": "stimulus",
                "location": {"kind": "relative_file", "path": path.name},
                "encoding": "WAV/PCM_32",
                "content": {
                    "byte_length": len(encoded),
                    "sha256": sha256(encoded).hexdigest(),
                },
                "audio": {
                    "timebase": "output",
                    "channels": channels,
                    "frames": len(pcm),
                },
            }
        ],
    )
    score = SampleInstrumentScore.model_validate(document)
    with path.open("xb") as file:
        file.write(encoded)
    return score, {"stimulus": pcm.astype(np.float64) / 2**31}


def _calibrate(signal: np.ndarray, rms_dbfs: float) -> np.ndarray:
    rms = np.sqrt(np.mean(signal**2))
    if not rms or not np.isfinite(rms_dbfs) or rms_dbfs > 0:
        raise ValueError("Expected nonzero signal and finite nonpositive RMS dBFS")
    signal *= 10 ** (rms_dbfs / 20) / rms
    if np.max(np.abs(signal)) >= 1:
        raise ValueError("Requested RMS would clip. Reduce the level")
    return signal
