"""Prepare spectral instruments and run spectral and scanned modular voices."""

from __future__ import annotations

import math

import numpy as np
from ufor import audio_effects, modular
from ufor.synth import SynthInstrumentScore

from . import spectral_transform
from .instruments import patch


def analyze(samples: np.ndarray, sample_rate: int = 48000) -> list[list[float]]:
    """Measure bin magnitude, frequency and phase in consecutive mono windows."""
    data = np.asarray(samples, dtype=np.float64)
    if sample_rate <= 0 or data.ndim != 1 or not np.isfinite(data).all():
        raise ValueError("Expected finite mono audio and a positive sample rate")
    if len(data) < _SIZE + _HOP:
        raise ValueError("Spectral analysis needs at least two overlapping windows")
    windows = np.lib.stride_tricks.sliding_window_view(data, _SIZE)[::_HOP]
    spectrum = np.fft.rfft(windows * spectral_transform.WINDOW)
    phase = np.angle(spectrum)
    magnitude = np.abs(spectrum)
    expected = math.tau * np.arange(_BINS) * _HOP / _SIZE
    step = np.diff(phase, axis=0)
    step += math.tau * np.rint((expected - step) / math.tau)
    step = np.where(magnitude[:-1] > 0, step, expected)
    frequency = np.clip(step * (sample_rate / (math.tau * _HOP)), 0, sample_rate / 2)
    frames = np.stack((magnitude[1:], frequency, phase[1:]), axis=2)
    return frames.reshape(len(frames), -1).tolist()


def spectral_instrument(
    samples: np.ndarray,
    reference_hz: float,
    *,
    sample_rate: int = 48000,
    morph: np.ndarray | None = None,
) -> SynthInstrumentScore:
    """Build a playable score with a movable freeze point and optional second sound."""
    controls = {"position": 0.0}
    spectrum: dict[str, object] = {
        "name": "spectrum",
        "kind": "spectral",
        "frequency_hz": "key",
        "reference_hz": reference_hz,
        "source_rate": sample_rate,
        "frames": analyze(samples, sample_rate),
        "position": "position",
    }
    if morph is not None:
        controls["morph"] = 0.0
        spectrum["morph"] = "morph"
        spectrum["morph_frames"] = analyze(morph, sample_rate)
    modules: list[dict[str, object]] = [{"name": "key", "kind": "note_pitch"}]
    for name in controls:
        modules.append({"name": name, "kind": "control", "control": name})
    modules.append(spectrum)
    return patch("frozen", "Frozen spectrum", modules, "spectrum", controls)


def scanned_instrument() -> SynthInstrumentScore:
    """Build a struck ring with adjustable tension and damping."""
    return patch(
        "ring",
        "Scanned ring",
        [
            {"name": "key", "kind": "note_pitch"},
            {"name": "tension", "kind": "control", "control": "tension"},
            {"name": "damping", "kind": "control", "control": "damping"},
            {
                "name": "ring",
                "kind": "scanned",
                "shape": [0.75, 0.25, 0, 0, -0.75, -0.25, 0, 0],
                "tension": "tension",
                "damping": "damping",
                "frequency_hz": "key",
            },
        ],
        "ring",
        {"tension": 0.2, "damping": 0.05},
    )


def initial(m: modular.Module, rate: int) -> list[float]:
    if isinstance(m, modular.Scanned):
        # Scan phase, clock remainder, accumulated input, two shapes and edge momenta.
        return [0.0, 0.0, 0.0, *m.shape, *m.shape] + [0.0] * len(m.shape)
    # Hop cursor, initialized flag, phases and the overlap buffer.
    return [0.0] * (2 + _BINS + _SIZE)


def step(
    m: modular.Module, rate: int, state: list[float], inputs: list[float]
) -> float:
    if isinstance(m, modular.Scanned):
        return _scan(m, rate, state, inputs)
    assert isinstance(m, modular.Spectral)
    hz, position, morph, tilt, speed = inputs
    if not (
        0 < hz < rate / 2
        and 0 <= position <= 1
        and 0 <= morph <= 1
        and -1 <= tilt <= 1
        and 0 <= speed <= 2
    ):
        return math.nan
    cursor = int(state[0])
    if cursor == 0:
        ratio = hz / m.reference_hz
        scale = ratio * m.source_rate / rate
        if not math.isfinite(scale * _BINS):
            return math.nan
        bins = _frame(m.frames, position)
        if m.morph_frames is not None:
            bins += morph * (_frame(m.morph_frames, position) - bins)
        magnitude, frequency, angle = bins.T
        if state[1]:
            angle = np.asarray(state[2 : 2 + _BINS])
        indices = np.arange(_BINS)
        target = np.rint(indices * scale)
        frequency = frequency * ratio * speed
        valid = (target < _BINS) & (frequency < rate / 2)
        gain = magnitude * (1 + tilt * (2 * indices / (_BINS - 1) - 1))
        spectrum = np.zeros(_BINS, dtype=np.complex128)
        mapped = target[valid].astype(int)
        # Translate about the window centre so adjacent bins reinforce.
        signs = 1 - 2 * ((mapped - indices[valid]) % 2)
        np.add.at(spectrum, mapped, gain[valid] * signs * np.exp(1j * angle[valid]))
        window = np.fft.irfft(spectrum) * (spectral_transform.WINDOW / 2)
        overlap = np.asarray(state[-_SIZE:])
        overlap[:-_HOP] = overlap[_HOP:]
        overlap[-_HOP:] = 0.0
        overlap += window
        phase = (angle + frequency * (math.tau * _HOP / rate)) % math.tau
        if not (np.isfinite(phase).all() and np.isfinite(overlap).all()):
            return math.nan
        state[1] = 1.0
        state[2 : 2 + _BINS] = phase.tolist()
        state[-_SIZE:] = overlap.tolist()
    state[0] = float((cursor + 1) % _HOP)
    return state[cursor - _SIZE]


def _frame(bank: list[list[float]], position: float) -> np.ndarray:
    index = position * (len(bank) - 1)
    left = int(index)
    data = np.asarray(bank[left])
    if index != left:
        data += (index - left) * (np.asarray(bank[left + 1]) - data)
    return data.reshape(_BINS, 3)


def _scan(
    m: modular.Scanned, rate: int, state: list[float], inputs: list[float]
) -> float:
    hz, mass, tension, damping, drive = inputs
    if not (
        0 <= hz < rate / 2
        and 0.25 <= mass <= 4
        and 0 <= tension <= 1
        and 0 <= damping <= 1
        and math.isfinite(drive)
    ):
        return math.nan
    count = len(m.shape)
    path = m.path or range(count)
    cursor = state[0] / rate * len(path)
    index = int(cursor)
    a = 3 + path[index % len(path)]
    b = 3 + path[(index + 1) % len(path)]
    t = state[1] / rate
    left = state[a] + t * (state[a + count] - state[a])
    right = state[b] + t * (state[b + count] - state[b])
    sample = left + (cursor - index) * (right - left)
    state[0] = (state[0] + hz) % rate
    state[1] += min(200, rate)
    state[2] += drive
    if not math.isfinite(state[2]):
        return math.nan
    if state[1] >= rate:
        state[1] -= rate
        state[3 : 3 + count] = state[3 + count : 3 + 2 * count]
        # Each half sweep rotates a displacement difference and its edge
        # momentum. Orthogonal updates stay bounded as mass and tension move.
        angle = math.sqrt(tension / mass) * 0.25
        c, s = math.cos(angle), math.sin(angle)
        for i in range(count):
            state[3 + count + i] += state[2] * ((i == 0) - 1 / count)
            state[3 + 2 * count + i] *= 1 - damping
        state[2] = 0.0
        for order in (range(count), reversed(range(count))):
            for i in order:
                a = 3 + count + i
                b = 3 + count + (i + 1) % count
                edge = 3 + 2 * count + i
                difference = (state[a] - state[b]) / math.sqrt(2)
                delta = ((c - 1) * difference + s * state[edge]) / math.sqrt(2)
                state[edge] = c * state[edge] - s * difference
                state[a] += delta
                state[b] -= delta
                if not math.isfinite(state[a]) or not math.isfinite(state[b]):
                    return math.nan
    return sample


_SIZE = audio_effects.SPECTRAL_FREEZE_WINDOW_FRAMES
_HOP = audio_effects.SPECTRAL_FREEZE_HOP_FRAMES
_BINS = _SIZE // 2 + 1
