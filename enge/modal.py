"""Measure well-separated resonances in a mono recording of a single strike."""

from math import cos, exp, hypot, log, sin, tau
from typing import Literal

import numpy as np
from ufor.samples.processing import ModalBankSettings, ModalMode

from . import _native

TARGETS = (
    ("modal_bank", "transpose_cents"),
    ("modal_bank", "damping"),
    ("modal_bank", "mix"),
)


def fit_modes(
    strike: np.ndarray, sample_rate: int = 48000, maximum_modes: int = 8
) -> list[ModalMode]:
    """Fit the strongest decaying modes, starting at the attack without pre-roll.

    Use at least 150 ms. Modes closer than three analysis bins may merge.
    Silence and sustained tones need not yield any modes.
    """
    signal = np.asarray(strike, dtype=np.float64)
    if sample_rate <= 0 or not 1 <= maximum_modes <= 64:
        raise ValueError("Expected positive sample rate and 1 to 64 modes")
    if signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError("Expected a finite mono strike")
    size = min(sample_rate // 10, len(signal) // 3)
    if size < max(16, 0.05 * sample_rate):
        raise ValueError("Strike too short for modal analysis")
    hop = size // 2
    windows = np.lib.stride_tricks.sliding_window_view(signal, size)[::hop]
    # Suppress sidelobes of strong resonances below the peak selection floor.
    taper = np.blackman(size)
    spectrum = np.abs(np.fft.rfft(windows[0] * taper, n=4 * size))
    peaks = (
        np.flatnonzero(
            (spectrum[1:-1] > spectrum[:-2])
            & (spectrum[1:-1] >= spectrum[2:])
            & (spectrum[1:-1] > spectrum.max() * 0.01)
        )
        + 1
    )
    time = np.arange(size) / sample_rate
    modes = []
    for index in peaks[np.argsort(-spectrum[peaks])]:
        if index < 12 or index > 2 * size - 12:
            continue
        left, center, right = np.log(spectrum[index - 1 : index + 2])
        offset = 0.5 * (left - right) / (left - 2 * center + right)
        frequency = (index + offset) * sample_rate / (4 * size)
        if any(abs(m.frequency_hz - frequency) < 3 * sample_rate / size for m in modes):
            continue
        # Equal windows shift the amplitude intercept but preserve the decay slope.
        kernel = taper * np.exp(-2j * np.pi * frequency * time)
        amplitudes = np.hypot(windows @ kernel.real, windows @ kernel.imag)
        stop = np.flatnonzero(amplitudes <= amplitudes[0] * 0.01)
        usable = int(stop[0]) if stop.size else len(windows)
        if usable < 3:
            continue
        starts = np.arange(usable) * hop / sample_rate
        levels = np.log(amplitudes[:usable])
        slope, intercept = np.polyfit(starts, levels, 1)
        if slope * starts[-1] > -0.1 or np.std(levels - slope * starts) > 0.25:
            continue
        gain = 2 * np.exp(intercept) / np.dot(taper, np.exp(slope * time))
        modes.append(
            ModalMode(
                frequency_hz=frequency, gain=gain, decay_seconds=-np.log(1000) / slope
            )
        )
        if len(modes) == maximum_modes:
            break
    return modes


def render_voice(
    bank: ModalBankSettings,
    state: list[list[float]],
    excitation: np.ndarray,
    values: dict[tuple[str, str], np.ndarray],
    sample_rate: int,
    active: int,
    backend: Literal["numpy", "native"],
) -> tuple[np.ndarray, bool]:
    """Keep a voice ringing over the silent frames after the excitation ends."""
    controls = np.empty((len(excitation), 3))
    for i, target in enumerate(TARGETS):
        controls[:, i] = values.get(target, getattr(bank, target[1]))
    if backend == "native":
        audio, memory, drained = _native.render_modal(
            bank.model_dump_json(),
            sample_rate,
            np.asarray(state),
            excitation,
            controls,
            active,
        )
        state[:] = memory.tolist()
        return audio, drained
    result = np.zeros_like(excitation)
    for i, dry in enumerate(excitation):
        cents, damping, mix = controls[i]
        wet, drained = process(
            bank, state, dry, sample_rate, float(cents), float(damping), i >= active
        )
        if drained:
            return result, True
        result[i] = dry * (1 - mix) + wet * mix
    return result, False


def process(
    bank: ModalBankSettings,
    states: list[list[float]],
    dry: np.ndarray,
    sample_rate: int,
    cents: float,
    damping: float,
    ended: bool,
) -> tuple[np.ndarray, bool]:
    """Excite independent channel resonators and return the wet frame."""
    wet = np.zeros_like(dry)
    ratio = 2 ** (cents / 1200)
    loss = -log(1000) * 100**damping / sample_rate
    drained = ended
    for i, mode in enumerate(bank.modes):
        radius = exp(loss / mode.decay_seconds)
        if radius >= 1:
            raise ValueError("Unrepresentable modal decay")
        hz = mode.frequency_hz * ratio
        if hz >= sample_rate / 2:
            a = b = gain = 0.0
        else:
            angle = tau * (hz / sample_rate)
            a, b, gain = radius * cos(angle), radius * sin(angle), mode.gain
        for channel, sample in enumerate(dry):
            memory = states[channel * len(bank.modes) + i]
            x, y = memory
            x, y = a * x - b * y + gain * float(sample), b * x + a * y
            magnitude = hypot(x, y)
            if magnitude < bank.state_floor:
                x = y = 0.0
            memory[:] = [x, y]
            drained &= magnitude < bank.tail_threshold
            wet[channel] += x
    return wet, drained
