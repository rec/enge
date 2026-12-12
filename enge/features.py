"""Frame-indexed control tracks from a single channel of a 48 kHz recording."""

from itertools import pairwise
from math import isfinite
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from ufor.events import ControlChange

from . import delivery, pitch_tracker, slices


class Band(BaseModel, frozen=True):
    low_hz: float = Field(ge=0)
    high_hz: float = Field(le=24000)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.high_hz <= self.low_hz:
            raise ValueError("Expected ascending band edges")
        return self


class Track(BaseModel, frozen=True):
    """Samples on the source frame clock. A missing value breaks interpolation."""

    frames: list[int]
    values: list[float | None]

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if (
            len(self.frames) != len(self.values)
            or any(t < 0 for t in self.frames)
            or any(b <= a for a, b in pairwise(self.frames))
        ):
            raise ValueError("Expected one value per increasing nonnegative frame")
        return self

    def sample(self, frames: np.ndarray) -> np.ndarray:
        """Interpolate inside observed runs. Return NaN in gaps and outside."""
        valid = np.array([v is not None for v in self.values], dtype=bool)
        edges = np.flatnonzero(np.diff(valid, prepend=False, append=False))
        result = np.full(frames.shape, np.nan)
        for start, stop in edges.reshape(-1, 2):
            selected = (frames >= self.frames[start]) & (
                frames <= self.frames[stop - 1]
            )
            result[selected] = np.interp(
                frames[selected],
                self.frames[start:stop],
                np.asarray(self.values[start:stop], dtype=float),
            )
        return result

    def controls(
        self,
        name: str,
        low: float,
        high: float,
        *,
        gap: float | None = None,
        part: str | None = None,
        trigger_id: str | None = None,
        first_ordinal: int = 0,
    ) -> list[ControlChange]:
        """Map low..high to 0..1. Choose an explicit normalized value for gaps."""
        if not isfinite(low) or not isfinite(high) or high <= low:
            raise ValueError("Expected a finite increasing control range")
        if None in self.values and gap is None:
            raise ValueError("Choose a normalized control value for gaps")
        if gap is not None and not 0 <= gap <= 1:
            raise ValueError("Choose a gap value between zero and one")
        events = []
        for i, (tick, value) in enumerate(zip(self.frames, self.values, strict=True)):
            if value is None:
                assert gap is not None
                level = gap
            else:
                level = min(1.0, max(0.0, (value - low) / (high - low)))
            events.append(
                ControlChange(
                    tick=tick,
                    ordinal=first_ordinal + i,
                    control=name,
                    value=level,
                    scope="trigger"
                    if trigger_id is not None
                    else "part"
                    if part is not None
                    else "instrument",
                    part=part,
                    trigger_id=trigger_id,
                )
            )
        return events

    model_config = ConfigDict(allow_inf_nan=False)


class Features(BaseModel, frozen=True):
    frames: int
    channel: int
    onsets: list[int]
    amplitude: Track
    transient: Track
    momentary_lufs: Track
    pitch_hz: Track
    confidence: Track
    centroid_hz: Track
    brightness: Track
    flux: Track
    harmonicity: Track
    noisiness: Track
    bands: dict[str, Band]
    energy: dict[str, Track]


def extract(
    audio: np.ndarray,
    *,
    channel: int = 0,
    bands: dict[str, Band] | None = None,
    minimum_hz: float = 60,
    maximum_hz: float = 2000,
    minimum_confidence: float = 0.85,
) -> Features:
    """Analyze centered 2048-frame windows every 10 ms and report source ticks."""
    if (
        audio.ndim != 2
        or not audio.size
        or not 0 <= channel < audio.shape[1]
        or audio.dtype.kind != "f"
    ):
        raise ValueError("Select a channel of floating audio shaped (frames, channels)")
    if not 0 < minimum_hz < maximum_hz or not 0 < minimum_confidence <= 1:
        raise ValueError("Invalid pitch range or confidence threshold")
    settings = pitch_tracker.prepare(48000, minimum_hz, maximum_hz, minimum_confidence)
    mono = audio[:, channel : channel + 1].astype(float, copy=False)
    report = delivery.measure(mono)
    bands = {} if bands is None else bands
    size = settings.group * pitch_tracker.WINDOW
    taper = np.hanning(size)
    bins = np.fft.rfftfreq(size, 1 / 48000)
    selections = {
        k: (bins >= b.low_hz) & ((bins < b.high_hz) | (b.high_hz == 24000))
        for k, b in bands.items()
    }
    if not all(m.any() for m in selections.values()):
        raise ValueError("Selected band contains no analysis bins")
    scale = np.full(len(bins), 2 / (size * np.sum(taper**2)))
    scale[[0, -1]] *= 0.5
    x = np.pad(mono[:, 0], size // 2)
    ticks = list(range(0, len(mono), 480))
    amplitude: list[float | None] = []
    transient: list[float | None] = []
    pitch: list[float | None] = []
    confidence: list[float | None] = []
    centroid: list[float | None] = []
    brightness: list[float | None] = []
    flux: list[float | None] = []
    harmonicity: list[float | None] = []
    noisiness: list[float | None] = []
    energy: dict[str, list[float | None]] = {k: [] for k in bands}
    previous = np.zeros_like(bins)
    previous_peak = 0.0
    for tick in ticks:
        window = x[tick : tick + size]
        block = mono[tick : tick + 480, 0]
        peak = float(np.max(abs(block)))
        amplitude.append(float(np.sqrt(np.mean(block**2))))
        transient.append(max(0.0, peak - previous_peak))
        previous_peak = peak
        grouped = window.reshape(-1, settings.group).mean(axis=1)
        hz, certainty = pitch_tracker.estimate(grouped, settings)
        if hz is not None:
            hz = _refine_pitch(window, hz, settings.group)
            if not minimum_hz <= hz <= maximum_hz:
                hz = None
        pitch.append(hz)
        confidence.append(certainty)
        power = abs(np.fft.rfft(window * taper)) ** 2 * scale
        for name, mask in selections.items():
            energy[name].append(float(power[mask].sum()))
        magnitude = np.sqrt(power)
        flux.append(float(np.linalg.norm(np.maximum(magnitude - previous, 0))))
        previous = magnitude
        total = power.sum()
        if total <= 1e-20:
            centroid.append(None)
            brightness.append(None)
            noisiness.append(None)
        else:
            centroid.append(float(np.dot(power, bins) / total))
            brightness.append(float(power[bins >= 2000].sum() / total))
            noisiness.append(
                float(np.exp(np.mean(np.log(np.maximum(power, 1e-30)))) / power.mean())
            )
        if hz is None or total <= 1e-20:
            harmonicity.append(None)
        else:
            harmonics = np.rint(bins / hz)
            near = (harmonics >= 1) & (
                abs(bins - hz * harmonics) <= min(hz / 4, 2 * bins[1])
            )
            harmonicity.append(float(power[near].sum() / total))

    return Features(
        frames=len(mono),
        channel=channel,
        onsets=slices.suggest_markers(mono)[1:-1],
        amplitude=Track(frames=ticks, values=amplitude),
        transient=Track(frames=ticks, values=transient),
        momentary_lufs=Track(
            frames=[r.stop for r in report.readings],
            values=[r.momentary_lufs for r in report.readings],
        ),
        pitch_hz=Track(frames=ticks, values=pitch),
        confidence=Track(frames=ticks, values=confidence),
        centroid_hz=Track(frames=ticks, values=centroid),
        brightness=Track(frames=ticks, values=brightness),
        flux=Track(frames=ticks, values=flux),
        harmonicity=Track(frames=ticks, values=harmonicity),
        noisiness=Track(frames=ticks, values=noisiness),
        bands=bands,
        energy={k: Track(frames=ticks, values=v) for k, v in energy.items()},
    )


def _refine_pitch(window: np.ndarray, hz: float, group: int) -> float:
    """Fit the difference minimum at full rate around the grouped period."""
    center = round(48000 / hz)
    lags = range(center - group - 1, center + group + 2)
    reference = window[: -lags[-1]]
    distances = []
    for lag in lags:
        delta = reference - window[lag : lag + len(reference)]
        distances.append(float(delta @ delta))
    i = 1 + int(np.argmin(distances[1:-1]))
    left, minimum, right = distances[i - 1 : i + 2]
    # An exact period needs no interpolation. The finite window can give
    # unequal distances on either side even when the center error is zero.
    if minimum <= np.finfo(float).eps * (left + right):
        return 48000 / lags[i]
    curvature = left + right - 2 * minimum
    if curvature <= 0 or minimum > min(left, right):
        return hz
    return 48000 / (lags[i] + 0.5 * (left - right) / curvature)
