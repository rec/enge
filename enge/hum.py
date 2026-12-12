"""Track and subtract drifting mains hum from 48 kHz recordings."""

from typing import Literal

import numpy as np


def remove_hum(
    audio: np.ndarray,
    start_frame: int,
    stop_frame: int,
    *,
    mains_hz: Literal[50, 60],
    harmonics: int = 6,
) -> np.ndarray:
    """Learn a harmonic template from a noise-only interval and subtract it.

    Choose a pause of at least half a second. The selected interval sets
    the level of each harmonic independently on every channel. Tracking
    follows slow drift within 2 Hz of the nominal mains frequency.
    """
    if (
        audio.ndim != 2
        or not audio.size
        or audio.dtype.kind != "f"
        or not np.isfinite(audio).all()
    ):
        raise ValueError("Expected finite audio shaped (frames, channels)")
    if (
        mains_hz not in (50, 60)
        or type(harmonics) is not int
        or not 1 <= harmonics <= 12
    ):
        raise ValueError("Choose 50 or 60 Hz and 1 to 12 harmonics")
    if (
        not 0 <= start_frame < stop_frame <= len(audio)
        or stop_frame - start_frame < 24000
    ):
        raise ValueError("Select at least half a second of noise")
    numbers = np.arange(1, harmonics + 1)
    centers, values = _measure(audio, int(mains_hz) * numbers)
    marked = (centers >= start_frame + _SIZE // 2) & (
        centers <= stop_frame - _SIZE // 2
    )
    reference = values[marked]
    levels = np.median(np.abs(reference), axis=0)
    # Exclude harmonics without a stable level or phase advance in the pause.
    change = np.angle(reference[1:] * reference[:-1].conj())
    stable = (
        (levels > max(1e-12, levels.max() * 0.01))
        & (np.std(np.abs(reference), axis=0) < levels * 0.25)
        & (np.std(change, axis=0) < 0.15)
        & (
            np.abs(np.median(change, axis=0))
            < numbers[:, None] * 2 * np.pi * 2 * _HOP / 48000
        )
    )
    if not stable.any():
        raise ValueError("No stable mains components in the selection")
    levels = np.where(stable, levels, 0)
    seed = int(np.flatnonzero(marked)[len(reference) // 2])
    phase = _track(values, levels, numbers, seed)
    # Remove drift before averaging complex amplitudes in the pause.
    rotation = np.exp(-1j * phase[marked, None, None] * numbers[:, None])
    template = np.mean(reference * rotation, axis=0)
    template[~stable] = 0
    output = audio.astype(float, copy=True)
    # Continue the first and last measured rates to the recording edges.
    knots = np.r_[0, centers, len(audio)]
    drift = np.r_[
        phase[0] - (phase[1] - phase[0]) * centers[0] / _HOP,
        phase,
        phase[-1] + (phase[-1] - phase[-2]) * (len(audio) - centers[-1]) / _HOP,
    ]
    for k, harmonic in enumerate(numbers):
        if not stable[k].any():
            continue
        # A louder crossing note must never increase the amount subtracted.
        activity = np.minimum(
            1, np.abs(values[:, k]) / np.maximum(levels[k] * 0.5, 1e-12)
        )
        for start in range(0, len(audio), 48000):
            frames = np.arange(start, min(start + 48000, len(audio)))
            angle = 2 * np.pi * mains_hz * frames / 48000 + np.interp(
                frames, knots, drift
            )
            carrier = np.exp(1j * harmonic * angle)
            for channel, amplitude in enumerate(template[k]):
                gain = np.interp(frames, centers, activity[:, channel])
                output[start : start + len(frames), channel] -= (
                    gain * (carrier * amplitude).real
                )
    # Windowed measurements straddle splices. Preserve runs of digital silence.
    silence = (audio[:-1] == 0) & (audio[1:] == 0)
    output[:-1][silence] = 0
    output[1:][silence] = 0
    return output


def _measure(
    audio: np.ndarray, frequencies: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    # Both mains frequencies lie exactly on the 5 Hz analysis grid.
    window = np.hanning(_SIZE)
    windows = np.lib.stride_tricks.sliding_window_view(audio, _SIZE, axis=0)[::_HOP]
    starts = np.arange(len(windows)) * _HOP
    values = np.empty((len(windows), len(frequencies), audio.shape[1]), complex)
    for i in range(0, len(windows), 32):
        batch = np.fft.rfft(windows[i : i + 32] * window)
        values[i : i + 32] = batch[:, :, frequencies // 5].transpose(0, 2, 1)
    values *= (2 / window.sum()) * np.exp(
        -2j * np.pi * starts[:, None] * frequencies / 48000
    )[:, :, None]
    return starts + _SIZE // 2, values


def _track(
    values: np.ndarray, levels: np.ndarray, numbers: np.ndarray, seed: int
) -> np.ndarray:
    phase = np.zeros(len(values))
    magnitude = np.abs(values)
    usable = (levels > 0) & (magnitude > levels * 0.6) & (magnitude < levels * 1.5)
    # A strong note contaminates overlapping windows before the level gate
    # trips. Hold the last clean step across half a window on either side.
    radius = _SIZE // (2 * _HOP)
    padded = np.pad(usable, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    usable = np.lib.stride_tricks.sliding_window_view(
        padded, 2 * radius + 1, axis=0
    ).all(axis=-1)
    limit = 2 * np.pi * 2 * _HOP / 48000
    for direction in (1, -1):
        step = 0.0
        previous = seed
        last_lock = seed
        for i in range(
            seed + direction, len(values) if direction > 0 else -1, direction
        ):
            change = np.angle(values[i] * values[previous].conj())
            error = (
                np.angle(np.exp(1j * (change - numbers[:, None] * step)))
                / numbers[:, None]
            )
            eligible = usable[i] & usable[previous] & (np.abs(step + error) <= limit)
            # Prefer the upper harmonics when a bass note crosses the fundamental.
            if eligible[1:].any():
                eligible[0] = False
            locked = eligible.any()
            if locked:
                step += float(np.median(error[eligible]))
            phase[i] = phase[previous] + step
            if locked:
                # Spread any phase correction across the masked interval,
                # preserving a continuous carrier when tracking resumes.
                residual = (
                    values[i]
                    * values[seed].conj()
                    * np.exp(-1j * numbers[:, None] * phase[i])
                )
                offsets = np.angle(residual) / numbers[:, None]
                correction = np.median(offsets[eligible])
                distance = abs(i - last_lock)
                if distance > 1:
                    steps = np.arange(1, distance)
                    phase[last_lock + direction * steps] += (
                        correction * steps / distance
                    )
                phase[i] += correction
                last_lock = i
            previous = i
    return phase


_SIZE = 9600
_HOP = 1200
