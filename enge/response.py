"""Measure a mono path at 48 kHz from a sweep and its recorded response."""

from math import log, pi
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from ufor.audio_effects import EffectGraph

from . import effects

_RATE = 48000


class Sweep(BaseModel, frozen=True):
    """Frame zero is the playback origin. The isolated pilot is at frame 480."""

    frames: int = Field(default=240000, ge=2)
    tail_frames: int = Field(default=96000, ge=1)
    low_hz: float = Field(default=20, gt=0)
    high_hz: float = Field(default=20000, lt=_RATE / 2)
    fade_frames: int = Field(default=480, ge=2)
    peak_dbfs: float = Field(default=-18, le=0)

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if self.low_hz >= self.high_hz or self.fade_frames * 2 > self.frames:
            raise ValueError("Check sweep frequency range and fade length")
        return self

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    def stimulus(self) -> np.ndarray:
        """Return the pilot, 100 ms gap, exponential sweep and post-roll."""
        result = np.zeros(5280 + self.frames + self.tail_frames)
        result[480] = 1
        k = log(self.high_hz / self.low_hz) / (self.frames - 1)
        phase = (
            2 * pi * self.low_hz / (_RATE * k) * np.expm1(k * np.arange(self.frames))
        )
        signal = result[5280 : 5280 + self.frames]
        signal[:] = np.sin(phase)
        fade = np.sin(np.linspace(0, pi / 2, self.fade_frames)) ** 2
        signal[: self.fade_frames] *= fade
        signal[-self.fade_frames :] *= fade[::-1]
        return result * 10 ** (self.peak_dbfs / 20)

    def inverse(
        self, *, reference: np.ndarray | None = None, regularization_db: float = -90
    ) -> np.ndarray:
        """Real circular inverse filter for exactly one complete capture."""
        return np.fft.irfft(
            self._inverse_spectrum(reference, regularization_db),
            n=5280 + self.frames + self.tail_frames,
        )

    def _inverse_spectrum(
        self, reference: np.ndarray | None, regularization_db: float
    ) -> np.ndarray:
        x = self.stimulus() if reference is None else self._capture(reference)
        if not np.isfinite(regularization_db) or not -300 <= regularization_db < 0:
            raise ValueError("Set the inverse power floor between -300 and 0 dB")
        spectrum = np.fft.rfft(x)
        power = abs(spectrum) ** 2
        if not power.max():
            raise ValueError("Silent reference")
        return spectrum.conj() / (power + power.max() * 10 ** (regularization_db / 10))

    def recover(
        self,
        recording: np.ndarray,
        *,
        reference: np.ndarray | None = None,
        regularization_db: float = -90,
    ) -> "Impulse":
        """Return the causal impulse relative to playback or a recorded loopback."""
        y = self._capture(recording)
        inverse = self._inverse_spectrum(reference, regularization_db)
        raw = np.fft.irfft(np.fft.rfft(y) * inverse, n=len(y))
        return Impulse(raw[: self.tail_frames])

    def _capture(self, x: np.ndarray) -> np.ndarray:
        if (
            x.shape != (5280 + self.frames + self.tail_frames,)
            or x.dtype.kind != "f"
            or not np.isfinite(x).all()
        ):
            raise ValueError(
                "Expected one finite mono capture matching the complete stimulus"
            )
        return x


class Decay(BaseModel, frozen=True):
    low_hz: float
    high_hz: float
    noise_rms: float
    t20_seconds: float | None


class Spectrum(BaseModel, frozen=True):
    frequency_hz: np.ndarray
    magnitude: np.ndarray
    phase_radians: np.ndarray
    group_delay_frames: np.ndarray

    model_config = ConfigDict(arbitrary_types_allowed=True)


class Impulse:
    """The unscaled response. Each edit returns an independent copy."""

    def __init__(self, samples: np.ndarray) -> None:
        if (
            samples.ndim != 1
            or not samples.size
            or samples.dtype.kind != "f"
            or not np.isfinite(samples).all()
        ):
            raise ValueError("Expected finite mono impulse samples")
        self.samples = np.array(samples, dtype=float, copy=True)
        self.samples.flags.writeable = False

    @property
    def noise_rms(self) -> float:
        return float(
            np.sqrt(np.mean(self.samples[-max(1, len(self.samples) // 10) :] ** 2))
        )

    @property
    def arrival_frame(self) -> int | None:
        """First excursion within 20 dB of peak and above six times tail RMS."""
        level = abs(self.samples)
        crossings = np.flatnonzero(level > max(self.noise_rms * 6, 0.1 * level.max()))
        return int(crossings[0]) if len(crossings) else None

    def window(
        self, start: int, stop: int, *, fade_in: int = 0, fade_out: int = 0
    ) -> "Impulse":
        if (
            not 0 <= start < stop <= len(self.samples)
            or min(fade_in, fade_out) < 0
            or fade_in + fade_out > stop - start
        ):
            raise ValueError("Window and fades must fit the impulse")
        x = self.samples[start:stop].copy()
        for side, count in [(x, fade_in), (x[::-1], fade_out)]:
            if count:
                side[:count] *= np.sin(np.linspace(0, pi / 2, count)) ** 2
        return Impulse(x)

    def spectrum(self, frames: int | None = None) -> Spectrum:
        """Unwrap phase within valid bands and differentiate the complex response."""
        n = len(self.samples) if frames is None else frames
        if n < len(self.samples):
            raise ValueError("Window the response before shortening its transform")
        response = np.fft.rfft(self.samples, n)
        weighted = np.fft.rfft(self.samples * np.arange(len(self.samples)), n)
        magnitude = abs(response)
        valid = magnitude > magnitude.max() * 1e-12
        phase = np.full_like(magnitude, np.nan)
        delay = np.full_like(magnitude, np.nan)
        delay[valid] = (weighted[valid] / response[valid]).real
        edges = np.flatnonzero(np.diff(valid, prepend=False, append=False))
        for a, b in edges.reshape(-1, 2):
            phase[a:b] = np.unwrap(np.angle(response[a:b]))
        return Spectrum(
            frequency_hz=np.fft.rfftfreq(n, 1 / _RATE),
            magnitude=magnitude,
            phase_radians=phase,
            group_delay_frames=delay,
        )

    def decay(self, low_hz: float, high_hz: float) -> Decay:
        """Estimate 60 dB decay from the -5 to -25 dB backward energy slope."""
        if not 0 < low_hz < high_hz < _RATE / 2:
            raise ValueError("Expected a positive band below Nyquist")
        n = 2 * len(self.samples)
        bins = np.fft.rfftfreq(n, 1 / _RATE)
        # Raised cosine transitions inside the selected band avoid hard FFT edges.
        width = (high_hz - low_hz) / 10
        taper = np.clip(np.minimum(bins - low_hz, high_hz - bins) / width, 0, 1)
        band = np.fft.irfft(
            np.fft.rfft(self.samples, n) * np.sin(pi / 2 * taper) ** 2, n
        )[: len(self.samples)]
        power = band**2
        floor = float(np.mean(power[-max(1, len(power) // 10) :]))
        seconds = _decay_time(power, floor)
        return Decay(
            low_hz=low_hz,
            high_hz=high_hz,
            noise_rms=np.sqrt(floor),
            t20_seconds=seconds,
        )

    def convolution(self, partition_frames: int = 256) -> effects.PreparedEffects:
        """Prepare enge's mono convolution directly from this in-memory response."""
        graph = EffectGraph.model_validate(
            {
                "scope": "master",
                "timebases": [{"name": "ir", "rate": {"numerator": _RATE}}],
                "assets": [
                    {
                        "name": "ir",
                        "location": {"kind": "relative_file", "path": "ir.wav"},
                        "encoding": "wav",
                        "content": {},
                        "audio": {
                            "timebase": "ir",
                            "channels": ["mono"],
                            "frames": len(self.samples),
                        },
                    }
                ],
                "inputs": [
                    {"name": "main", "channels": ["mono"], "source": {"kind": "main"}}
                ],
                "processors": [
                    {
                        "kind": "convolution",
                        "name": "measured",
                        "partition_frames": partition_frames,
                        "input_channels": ["mono"],
                        "output_channels": ["mono"],
                        "kernels": [
                            {
                                "input_channel": "mono",
                                "output_channel": "mono",
                                "asset": "ir",
                                "channel": "mono",
                            }
                        ],
                    }
                ],
                "connections": [
                    {
                        "processor": "measured",
                        "port": "input",
                        "source": {"kind": "input", "input": "main"},
                    }
                ],
                "output": {"kind": "processor", "processor": "measured"},
                "maximum_block_frames": 48000,
            }
        )
        return effects.prepare(graph, _RATE, audio={"ir": self.samples[:, None]})


def _decay_time(power: np.ndarray, floor: float) -> float | None:
    # Use 5 ms power blocks to reject captures without adequate headroom.
    count = len(power) // 240
    if count < 10:
        return None
    blocks = power[: count * 240].reshape(-1, 240).mean(axis=1)
    if blocks.max() <= floor * 10**3.5:
        return None
    energy = np.cumsum((blocks - floor)[::-1])[::-1]
    if energy[0] <= 0:
        return None
    db = 10 * np.log10(np.maximum(energy / energy[0], 1e-30))
    start = int(np.searchsorted(-np.minimum.accumulate(db), 5))
    stop = int(np.searchsorted(-np.minimum.accumulate(db), 25))
    if (
        stop - start < 6
        or stop >= count * 0.9
        or np.mean(blocks[stop - 2 : stop]) <= floor * 10
    ):
        return None
    times = np.arange(start, stop) * 240 / _RATE
    slope, offset = np.polyfit(times, db[start:stop], 1)
    error = db[start:stop] - (slope * times + offset)
    if slope >= 0 or np.mean(error**2) > 1:
        return None
    return float(-60 / slope)
