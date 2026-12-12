"""Separate stable sinusoidal tracks from the unmodelled part of a mono note."""

from itertools import pairwise
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from ufor.samples import source

from . import _native


class Partial(BaseModel, frozen=True):
    """Carrier frequency and slowly changing complex amplitude at frame positions."""

    frequency_hz: float = Field(gt=0)
    positions: list[int]
    magnitudes: list[float]
    phases: list[float]

    model_config = ConfigDict(allow_inf_nan=False)

    @model_validator(mode="after")
    def valid_track(self) -> Self:
        if not self.positions or not len(self.positions) == len(self.magnitudes) == len(
            self.phases
        ):
            raise ValueError("Provide a magnitude and phase at every position")
        if (
            self.positions[0] < 0
            or any(a >= b for a, b in pairwise(self.positions))
            or min(self.magnitudes) < 0
        ):
            raise ValueError(
                "Expected increasing frame positions and nonnegative magnitudes"
            )
        return self

    def render(self, frames: int, *, ratio: float = 1, pitch: float = 1) -> np.ndarray:
        """Retune this track and scale its duration independently at 48 kHz."""
        count = _duration(frames, ratio)
        if not np.isfinite(pitch) or not 0 < pitch * self.frequency_hz < 24000:
            raise ValueError("Transposed partial must be between DC and Nyquist")
        positions = np.arange(count) / ratio
        envelope = np.interp(positions, self.positions, self.magnitudes)
        phase = np.interp(positions, self.positions, self.phases)
        offset = self.phases[0]
        angle = positions * (2 * np.pi * self.frequency_hz / 48000) + phase - offset
        return envelope * np.cos(offset + angle * ratio * pitch)


def measure_carrier(
    frames: np.ndarray, window: np.ndarray, starts: np.ndarray, omega: float
) -> np.ndarray:
    """Measure complex amplitude relative to a carrier in radians per frame."""
    kernel = window * np.exp(-1j * omega * np.arange(len(window))) * (2 / window.sum())
    return (frames @ kernel.real + 1j * (frames @ kernel.imag)) * np.exp(
        -1j * omega * starts
    )


def analyze(
    note: np.ndarray, maximum_partials: int = 16
) -> tuple[list[Partial], np.ndarray]:
    """Return stable tracks and the exact subtraction residual for a 48 kHz note.

    Use a single sustained pitch or a struck sound. Each track follows slow
    drift within one analysis bin. Unresolved components stay in the residual.
    """
    size = 4096
    hop = size // 4
    if note.ndim != 1 or len(note) < size * 2 or not np.isfinite(note).all():
        raise ValueError("Expected at least 8192 finite mono samples")
    if maximum_partials < 1:
        raise ValueError("Expected positive partial count")
    window = np.blackman(size)
    frames = np.lib.stride_tricks.sliding_window_view(note, size)[::hop]
    power = np.zeros(2 * size + 1)
    for frame in frames:
        power += np.abs(np.fft.rfft(frame * window, n=4 * size)) ** 2
    peaks = (
        np.flatnonzero(
            (power[1:-1] > power[:-2])
            & (power[1:-1] >= power[2:])
            & (power[1:-1] > max(power.max() * 1e-5, np.median(power) * 12))
        )
        + 1
    )
    tracks = []
    starts = np.arange(len(frames)) * hop
    centers = starts + size // 2
    residual = note.astype(np.float64, copy=True)
    for peak in peaks[np.argsort(-power[peaks])]:
        if not 12 <= peak <= 2 * size - 12:
            continue
        hz = peak * 48000 / (4 * size)
        if any(abs(t.frequency_hz - hz) < 3 * 48000 / size for t in tracks):
            continue
        # Remove the carrier before unwrapping so the phase increments
        # describe local detuning even when many cycles fit in a hop.
        omega = 2 * np.pi * hz / 48000
        values = measure_carrier(frames, window, starts, omega)
        magnitudes = np.abs(values)
        phases = np.unwrap(np.angle(values))
        active = magnitudes > 0.1 * magnitudes.max()
        steps = np.diff(phases)[active[1:] & active[:-1]]
        if len(steps) < 2 or np.std(steps) > np.pi / 2:
            continue
        drift = float(np.median(steps)) / hop
        phases -= drift * centers
        track = Partial(
            frequency_hz=hz + drift * 48000 / (2 * np.pi),
            positions=centers.tolist(),
            magnitudes=magnitudes.tolist(),
            phases=phases.tolist(),
        )
        residual -= track.render(len(note))
        tracks.append(track)
        if len(tracks) == maximum_partials:
            break
    return tracks, residual


def sampler_source(
    tracks: list[Partial], residual: np.ndarray, residual_slice: str
) -> tuple[source.PartialsSource, np.ndarray]:
    """Export a playable uFor source and its mono 48 kHz residual slice.

    The portable oscillators have fixed initial phases. Keep any later
    phase drift in the returned audio so the original note still nulls.
    """
    remainder = resynthesize(tracks, residual)
    frames = np.arange(len(remainder))
    partials = []
    for track in tracks:
        phase = (track.phases[0] / (2 * np.pi) + 0.25) % 1
        points = [
            source.AmplitudePoint(frame=f, value=v)
            for f, v in zip(track.positions, track.magnitudes, strict=True)
        ]
        if points[0].frame:
            points.insert(0, source.AmplitudePoint(frame=0, value=points[0].value))
        partials.append(
            source.Partial(
                frequency_hz=track.frequency_hz,
                phase_cycles=phase,
                gain=1,
                amplitude=points,
            )
        )
        amplitude = np.interp(frames, track.positions, track.magnitudes)
        remainder -= amplitude * np.sin(
            2 * np.pi * (phase + frames * track.frequency_hz / 48000)
        )
    return source.PartialsSource(
        kind="partials",
        frame_rate_hz=48000,
        partials=partials,
        residual_slice=residual_slice,
    ), remainder


def resynthesize(
    tracks: list[Partial],
    residual: np.ndarray,
    *,
    ratio: float = 1,
    pitches: dict[int, float] | None = None,
    residual_gain: float = 1,
) -> np.ndarray:
    """Mix edited tracks with the residual. Pass zero gain to hear only tones."""
    pitches = pitches or {}
    if any(i < 0 or i >= len(tracks) for i in pitches):
        raise ValueError("Unknown partial index")
    if (
        residual.ndim != 1
        or not np.isfinite(residual).all()
        or not np.isfinite(residual_gain)
    ):
        raise ValueError("Expected finite mono residual and gain")
    frames = len(residual)
    output = np.zeros(_duration(frames, ratio))
    if residual_gain:
        if ratio != 1:
            if not hasattr(_native, "rubberband_stretch"):
                raise RuntimeError("Build with Rubber Band to stretch the residual")
            residual = _native.rubberband_stretch(
                np.ascontiguousarray(residual[:, None], dtype=float), ratio, 1.0
            )[:, 0]
        output += residual * residual_gain
    for i, track in enumerate(tracks):
        output += track.render(frames, ratio=ratio, pitch=pitches.get(i, 1))
    return output


def _duration(frames: int, ratio: float) -> int:
    if not np.isfinite(ratio) or (count := round(frames * ratio)) < 1:
        raise ValueError("Duration must yield a positive frame count")
    return count
