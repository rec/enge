"""Measure tape wow and flutter against a known pilot at 48 kHz."""

from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .partials import measure_carrier


class SpeedCurve(BaseModel, frozen=True):
    """Map original frame boundaries to corrected time, including the end."""

    pilot_hz: float = Field(gt=0, lt=24000)
    source_frames: list[int]
    corrected_frames: list[float]

    model_config = ConfigDict(allow_inf_nan=False)

    @model_validator(mode="after")
    def valid_map(self) -> Self:
        if (
            len(self.source_frames) < 2
            or len(self.source_frames) != len(self.corrected_frames)
            or self.source_frames[0] != 0
            or self.corrected_frames[0] != 0
            or np.any(np.diff(self.source_frames) <= 0)
            or np.any(np.diff(self.corrected_frames) <= 0)
        ):
            raise ValueError("Expected increasing frame positions starting at zero")
        return self

    @property
    def speed_ratios(self) -> np.ndarray:
        """Playback speed relative to nominal on each source interval."""
        return np.diff(self.corrected_frames) / np.diff(self.source_frames)

    def correct(self, audio: np.ndarray) -> np.ndarray:
        """Resample all channels together on the corrected timeline."""
        if (
            audio.ndim != 2
            or not audio.size
            or len(audio) != self.source_frames[-1]
            or not np.isfinite(audio).all()
        ):
            raise ValueError("Provide the complete transfer matching the speed curve")
        targets = np.asarray(self.corrected_frames)
        positions = np.asarray(self.source_frames, dtype=float)
        return resample_transfer(audio, targets, positions)


def resample_transfer(
    audio: np.ndarray, targets: np.ndarray, positions: np.ndarray
) -> np.ndarray:
    """Read source positions at increasing target boundaries from zero to end."""
    result = np.empty((round(targets[-1]), audio.shape[1]))
    offsets = np.arange(-32, 33)
    window = np.blackman(len(offsets))
    for start in range(0, len(result), 4096):
        block = result[start : start + 4096]
        times = np.arange(start, start + len(block) + 1)
        source = np.interp(times, targets, positions)
        # Narrow the reconstruction filter while reading faster than 1:1.
        cutoff = 1 / np.maximum(1, np.diff(source))
        samples = source[:-1, None]
        indices = np.rint(samples).astype(int) + offsets
        kernel = np.sinc((indices - samples) * cutoff[:, None]) * window
        kernel /= kernel.sum(axis=1, keepdims=True)
        kernel[(indices < 0) | (indices >= len(audio))] = 0
        np.clip(indices, 0, len(audio) - 1, out=indices)
        block[:] = np.einsum("ij,ijk->ik", kernel, audio[indices])
    return result


def measure_speed(pilot: np.ndarray, pilot_hz: float) -> SpeedCurve:
    """Estimate speed from a continuous isolated reference tone without resampling."""
    if not 0 < pilot_hz < 24000 or pilot.ndim != 1 or not np.isfinite(pilot).all():
        raise ValueError(
            "Expected a finite mono pilot with known frequency below Nyquist"
        )
    if pilot_hz * len(pilot) < 14 * 48000:
        raise ValueError("Pilot is too short to measure speed")
    omega = 2 * np.pi * pilot_hz / 48000
    half = round(5 * 48000 / pilot_hz)
    size = 2 * half + 1
    hop = max(1, round(2 * 48000 / pilot_hz))
    if len(pilot) < size + 2 * hop:
        raise ValueError("Pilot is too short to measure speed")
    frames = np.lib.stride_tricks.sliding_window_view(pilot, size)[::hop]
    starts = np.arange(len(frames)) * hop
    window = np.hanning(size)
    values = measure_carrier(frames, window, starts, omega)
    amplitude = np.abs(values)
    rms = np.linalg.norm(pilot) / np.sqrt(len(pilot))
    if amplitude.min() <= 0.1 * np.median(amplitude) or np.median(amplitude) < rms / 2:
        raise ValueError("Missing or interrupted pilot")
    centers = starts + half
    corrected = centers + np.unwrap(np.angle(values)) / omega
    rates = np.diff(corrected) / hop
    if np.any(np.abs(rates - 1) > 0.1):
        raise ValueError("Pilot is unstable or more than 10 percent off speed")
    # Continue the local speed slope to each unobserved end interval's midpoint.
    tail = len(pilot) - centers[-1]
    first = rates[0] + (rates[0] - rates[1]) * (half + hop) / (2 * hop)
    last = rates[-1] + (rates[-1] - rates[-2]) * (tail + hop) / (2 * hop)
    corrected -= corrected[0] - half * first
    end = corrected[-1] + tail * last
    return SpeedCurve(
        pilot_hz=pilot_hz,
        source_frames=[0, *centers.tolist(), len(pilot)],
        corrected_frames=[0.0, *corrected.tolist(), float(end)],
    )
