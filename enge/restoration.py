"""Non-destructive repair of 48 kHz recordings, indexed in source frames."""

from collections.abc import Iterator, Sequence
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from ufor.audio_effects import SPECTRAL_FREEZE_HOP_FRAMES

from .alignment import Alignment
from .spectral_denoiser import subtraction_gain
from .spectral_transform import WINDOW


class Span(BaseModel, frozen=True):
    """A selection on one zero-based channel, excluding the stop frame."""

    channel: int = Field(ge=0)
    start: int = Field(ge=0)
    stop: int

    model_config = ConfigDict(strict=True, extra="forbid")

    @model_validator(mode="after")
    def ascending(self) -> Self:
        if self.stop <= self.start:
            raise ValueError("A selection must contain at least one frame")
        return self


def find_pops(audio: np.ndarray, *, threshold: float = 0.08) -> list[Span]:
    """Suggest clicks and pops by peak second difference above local activity.

    Threshold is an absolute floor in sample units. Follow quieter ringing
    near each peak and group the two edges of a pop up to 2 ms apart.
    """
    _check_audio(audio)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Expected a finite positive threshold")
    spans = []
    for channel, samples in enumerate(audio.T):
        start = stop = 0
        previous_peak = 0
        for offset in range(1, len(samples) - 1, 512):
            block = samples[offset - 1 : offset + 513]
            residual = np.abs(np.diff(block, n=2))
            background = np.median(residual)
            strong = max(threshold, 12 * background)
            weak = max(threshold / 16, 5 * background)
            for index in np.flatnonzero(residual >= strong):
                frame = offset + int(index)
                # A drum attack may be much louder than its surrounding block.
                left = max(0, frame - 49)
                nearby = np.abs(np.diff(samples[left : frame + 50], n=2))
                center = frame - left - 1
                # Check both shoulders separately so a quiet lead-in cannot
                # mask the sustained energy immediately after an attack.
                local = max(
                    (
                        np.median(s)
                        for s in (nearby[:center], nearby[center + 1 :])
                        if len(s) >= 16
                    ),
                    default=background,
                )
                if residual[index] < 8 * local:
                    continue
                # Follow contiguous ringing, but only bridge quiet gaps between
                # strong edges. Isolated weak peaks may belong to the programme.
                floor = max(weak, 5 * local)
                a = b = center
                while a and nearby[a - 1] >= floor:
                    a -= 1
                while b + 1 < len(nearby) and nearby[b + 1] >= floor:
                    b += 1
                if stop and frame - previous_peak > 96 and left + a + 1 > stop:
                    spans.append(Span(channel=channel, start=start, stop=stop))
                    stop = 0
                if not stop:
                    start = left + a + 1
                previous_peak = frame
                stop = max(stop, left + b + 2)
        if stop:
            spans.append(Span(channel=channel, start=start, stop=stop))
    return spans


def find_crackle(audio: np.ndarray, *, threshold: float = 0.005) -> list[Span]:
    """Suggest irregular clusters of short impulses on each channel.

    Threshold is the minimum jump in sample units. Require a return to the
    local slope within four samples and quiet shoulders on both sides.
    """
    _check_audio(audio)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Expected a finite positive threshold")
    spans = []
    for channel, samples in enumerate(audio.T):
        candidates = []
        for offset in range(8, len(samples) - 8, 1024):
            stop = min(offset + 1024, len(samples) - 8)
            slopes = np.diff(samples[offset - 8 : stop + 8])
            curvature = np.abs(np.diff(slopes))
            floor = max(threshold, 8 * np.median(curvature))
            # A jump changes the slope just before the first damaged sample.
            for index in np.flatnonzero(curvature[6 : 6 + stop - offset] >= floor):
                start = offset + int(index)
                if candidates and start <= candidates[-1].stop:
                    continue
                i = int(index) + 7
                jump = slopes[i] - slopes[i - 1]
                for width in range(1, 5):
                    j = i + width
                    returning = slopes[j] - slopes[j + 1]
                    if abs(jump + returning) > abs(jump) / 3:
                        continue
                    # Reject ringing attacks and bursts of broadband percussion.
                    shoulder = max(
                        curvature[i - 7 : i - 1].max(), curvature[j + 1 : j + 4].max()
                    )
                    if shoulder < abs(jump) / 4:
                        candidates.append(
                            Span(channel=channel, start=start, stop=start + width)
                        )
                    break
        # Require three events in 50 ms. Leave regularly spaced attacks alone.
        selected = set()
        for i in range(2, len(candidates)):
            a, b, c = (s.start for s in candidates[i - 2 : i + 1])
            if c - a <= 2400 and abs((c - b) - (b - a)) > max(2, (c - a) * 0.03):
                selected.update((i - 2, i - 1, i))
        spans.extend(candidates[i] for i in sorted(selected))
    return spans


class Losses(BaseModel, frozen=True):
    """Editable candidates on the original timeline."""

    clipping: list[Span] = Field(default_factory=list)
    dropouts: list[Span] = Field(default_factory=list)


def find_losses(audio: np.ndarray, *, minimum_peak: float = 0.98) -> Losses:
    """Locate high flat extrema and digital silence of four frames or more."""
    return LossScanner(minimum_peak).feed(audio, final=True)


class LossScanner:
    """Defer each channel's last run until its right neighbor is known."""

    def __init__(self, minimum_peak: float = 0.98) -> None:
        if not np.isfinite(minimum_peak) or minimum_peak <= 0:
            raise ValueError("Expected a finite positive peak threshold")
        self.minimum_peak = minimum_peak
        self.frame = 0
        self.pending: list[tuple[int, float, float]] = []

    def feed(self, audio: np.ndarray, *, final: bool = False) -> Losses:
        """Return completed source selections. Mark the last block final."""
        _check_audio(audio)
        if self.pending and len(self.pending) != audio.shape[1]:
            raise ValueError("Channel count changed during loss detection")
        losses = Losses()
        trailing = []
        for channel, samples in enumerate(audio.T):
            # Represent a pending run by a pair, even for one pending sample.
            # Use its actual start to test the length when the run closes.
            origin = self.frame
            start, left = origin, 0.0
            if self.pending:
                start, level, left = self.pending[channel]
                samples = np.concatenate(([level, level], samples))
                origin -= 2
            equal = samples[1:] == samples[:-1]
            edges = np.flatnonzero(np.diff(equal, prepend=False, append=False))
            last = len(samples) - 1
            for a, b in edges.reshape(-1, 2):
                first, end = int(a), int(b) + 1
                if end == len(samples) and not final:
                    last = first
                    break
                self._record(
                    losses,
                    channel,
                    origin + first if first else start,
                    origin + end,
                    samples[first],
                    samples[first - 1] if first else left,
                    samples[end] if end < len(samples) else 0,
                )
            if last:
                start, left = origin + last, float(samples[last - 1])
            trailing.append((start, float(samples[-1]), left))
        self.frame = 0 if final else self.frame + len(audio)
        self.pending = [] if final else trailing
        return losses

    def _record(
        self,
        losses: Losses,
        channel: int,
        start: int,
        stop: int,
        level: float,
        left: float,
        right: float,
    ) -> None:
        if level == 0 and stop - start >= 4:
            losses.dropouts.append(Span(channel=channel, start=start, stop=stop))
        elif stop - start >= 2 and abs(level) >= self.minimum_peak:
            sign = np.sign(level)
            if max(sign * left, sign * right) <= abs(level):
                losses.clipping.append(Span(channel=channel, start=start, stop=stop))


def repair_losses(
    audio: np.ndarray, losses: Losses, *, aligned: np.ndarray | None = None
) -> tuple[np.ndarray, list[Span]]:
    """Estimate short clipped peaks and missing samples on a copy.

    For longer or uncertain spans, use a level-matched alternate only if
    both shoulders agree. Return unchanged selections for review. Estimated
    peaks may exceed full scale.
    """
    if aligned is not None:
        _check_audio(aligned)
        if aligned.shape != audio.shape:
            raise ValueError("Expected an aligned transfer of the same shape")
    return _repair(audio, losses.dropouts, losses.clipping, aligned, 0, len(audio))


def repair_pops(
    audio: np.ndarray,
    spans: Sequence[Span],
    *,
    start_frame: int = 0,
    stop_frame: int | None = None,
) -> tuple[np.ndarray, list[Span]]:
    """Return a repaired copy and selections left unchanged for review.

    Fit predictors only to unselected neighbors. Decline gaps longer than
    2 ms, insufficient context and incompatible forward/backward estimates.
    For a preview or resume, pass the full source and selections with the
    requested output range. Review lists cover intersecting selections.
    """
    if stop_frame is None:
        stop_frame = len(audio)
    return _repair(audio, spans, (), None, start_frame, stop_frame)


def _repair(
    audio: np.ndarray,
    gaps: Sequence[Span],
    clipping: Sequence[Span],
    aligned: np.ndarray | None,
    start_frame: int,
    stop_frame: int,
) -> tuple[np.ndarray, list[Span]]:
    if not 0 <= start_frame < stop_frame <= len(audio):
        raise ValueError("Invalid output range")
    region = audio[start_frame:stop_frame]
    _check_audio(region)
    output = region.astype(float, copy=True)
    review = []
    clipped = set(clipping)
    ordered = sorted([*gaps, *clipping], key=lambda s: (s.channel, s.start))
    for i, span in enumerate(ordered):
        channel, start, stop = span.channel, span.start, span.stop
        if channel >= audio.shape[1] or stop > len(audio):
            raise ValueError("Selection outside the recording")
        left, right = max(0, start - 256), stop + 256
        if i and ordered[i - 1].channel == channel:
            left = max(left, ordered[i - 1].stop)
        if i + 1 < len(ordered) and ordered[i + 1].channel == channel:
            right = min(right, ordered[i + 1].start)
        if left > start or right < stop:
            raise ValueError("Overlapping selections on the same channel")
        if stop <= start_frame or start >= stop_frame:
            continue
        before = np.asarray(audio[left:start, channel], dtype=float)
        after = np.asarray(audio[stop:right, channel][::-1], dtype=float)
        if not (np.isfinite(before).all() and np.isfinite(after).all()):
            raise ValueError("Expected finite prediction context")
        length = stop - start
        if span in clipped:
            prediction = _peak(before, audio[start:stop, channel], after)
        else:
            prediction = _predict_gap(before, after, length)
        if prediction is None and aligned is not None:
            donor = aligned[:, channel]
            if _matches(before, donor[left:start]) and _matches(
                after, donor[stop:right][::-1]
            ):
                candidate = donor[start:stop]
                minimum = abs(audio[start, channel]) if span in clipped else 0.98
                defects = find_losses(candidate[:, None], minimum_peak=minimum or 0.98)
                if (
                    np.any(candidate)
                    and not np.array_equal(candidate, audio[start:stop, channel])
                    and not defects.clipping
                    and not defects.dropouts
                ):
                    prediction = candidate
        if prediction is None:
            review.append(span)
            continue
        a, b = max(start, start_frame), min(stop, stop_frame)
        output[a - start_frame : b - start_frame, channel] = prediction[
            a - start : b - start
        ]
    return output, review


class NoiseProfile(BaseModel, frozen=True):
    """Mean spectral power per channel and the source selection at 48 kHz."""

    start_frame: int = Field(ge=0)
    stop_frame: int
    power: list[list[float]]
    windows_used: list[int]

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    @model_validator(mode="after")
    def valid_spectrum(self) -> Self:
        if self.stop_frame - self.start_frame < len(WINDOW):
            raise ValueError("Noise selection must cover an analysis window")
        if not self.windows_used or min(self.windows_used) < 1:
            raise ValueError("No clean noise windows for at least one channel")
        if len(self.power) != len(self.windows_used) or any(
            len(p) != len(WINDOW) // 2 + 1 or min(p) < 0 for p in self.power
        ):
            raise ValueError("Expected one nonnegative spectrum per channel")
        return self


def learn_noise(audio: np.ndarray, start_frame: int, stop_frame: int) -> NoiseProfile:
    """Learn stationary noise from a pause, omitting impulsive windows."""
    length = stop_frame - start_frame
    if start_frame < 0 or stop_frame > len(audio) or length < len(WINDOW):
        raise ValueError("Select at least 1024 frames of noise")
    selection = audio[start_frame:stop_frame]
    _check_audio(selection)
    power = np.zeros((audio.shape[1], len(WINDOW) // 2 + 1))
    count = np.zeros(audio.shape[1], dtype=int)
    windows = np.lib.stride_tricks.sliding_window_view(selection, len(WINDOW), axis=0)[
        ::SPECTRAL_FREEZE_HOP_FRAMES
    ]
    for start in range(0, len(windows), 128):
        batch = windows[start : start + 128]
        residual = np.abs(np.diff(batch, n=2, axis=-1))
        clean = residual.max(axis=-1) <= 10 * np.median(residual, axis=-1)
        spectrum = np.fft.rfft(batch * WINDOW)
        power += np.sum(np.abs(spectrum) ** 2, axis=0, where=clean[:, :, None])
        count += clean.sum(axis=0)
    if not count.all():
        raise ValueError("Select a quieter interval without clicks")
    return NoiseProfile(
        start_frame=start_frame,
        stop_frame=stop_frame,
        power=(power / count[:, None]).tolist(),
        windows_used=count.tolist(),
    )


def reduce_noise(
    audio: np.ndarray,
    profile: NoiseProfile,
    *,
    maximum_cut_db: float = 9,
    start_frame: int = 0,
    stop_frame: int | None = None,
) -> np.ndarray:
    """Attenuate learned noise, smoothing gains over adjacent hops and bins."""
    if stop_frame is None:
        stop_frame = len(audio)
    if not 0 <= start_frame < stop_frame <= len(audio):
        raise ValueError("Invalid output range")
    if not np.isfinite(maximum_cut_db) or maximum_cut_db < 0:
        raise ValueError("Expected a finite nonnegative cut in dB")
    size, hop = len(WINDOW), SPECTRAL_FREEZE_HOP_FRAMES
    _check_audio(audio[max(0, start_frame - size - hop) : stop_frame + size + hop])
    if len(profile.power) != audio.shape[1]:
        raise ValueError("Noise profile channel count does not match the recording")
    if maximum_cut_db == 0:
        return audio[start_frame:stop_frame].copy()
    floor = 10 ** (-maximum_cut_db / 20)
    noise = np.asarray(profile.power)
    output = np.zeros((stop_frame - start_frame, audio.shape[1]))
    for origin, spectrum in _spectra(audio, start_frame, stop_frame):
        power = np.abs(spectrum) ** 2
        gain = subtraction_gain(power, noise, floor)
        gain = (gain[:-2] + 2 * gain[1:-1] + gain[2:]) / 4
        gain[:, :, 1:-1] = (gain[:, :, :-2] + 2 * gain[:, :, 1:-1] + gain[:, :, 2:]) / 4
        _add_windows(output, origin - start_frame, spectrum[1:-1] * gain)
    return output


def repair_band(
    audio: np.ndarray,
    span: Span,
    low_hz: float,
    high_hz: float,
    *,
    reference_channel: int | None = None,
    fade_frames: int = 96,
) -> np.ndarray:
    """Replace one frequency region within a selection on a 48 kHz copy.

    Interpolate from clean audio on both sides or supply a time- and
    level-matched channel. Both fades lie inside the selected span.
    """
    _check_audio(audio)
    start, stop, channel = span.start, span.stop, span.channel
    if stop > len(audio) or channel >= audio.shape[1]:
        raise ValueError("Selection outside the recording")
    if not 0 <= low_hz < high_hz <= 24000 or not 0 <= 2 * fade_frames <= stop - start:
        raise ValueError("Invalid frequency range or fades longer than the selection")
    size, hop = len(WINDOW), SPECTRAL_FREEZE_HOP_FRAMES
    frequencies = np.fft.rfftfreq(size, 1 / 48000)
    band = (frequencies >= low_hz) & (frequencies <= high_hz)
    if not band.any():
        raise ValueError("Select at least one spectral bin")
    if reference_channel is None:
        # Anchor both estimates to clean windows on the same hop grid.
        left = start // hop * hop - size
        right = (stop + hop - 1) // hop * hop
        if left < hop or right + size + hop > len(audio):
            raise ValueError("Need clean audio on both sides or a reference channel")
        anchors = np.stack(
            [
                audio[i : i + size, channel]
                for i in (left - hop, left, right, right + hop)
            ]
        )
        previous, before, after, following = np.fft.rfft(anchors * WINDOW)[:, band]
        forward = np.angle(before * previous.conj()) / hop
        backward = np.angle(following * after.conj()) / hop
    elif not 0 <= reference_channel < audio.shape[1] or reference_channel == channel:
        raise ValueError("Choose a different aligned reference channel")
    delta = np.zeros((stop - start, 1))
    for origin, spectrum in _spectra(audio, start, stop):
        current = spectrum[1:-1, channel, :]
        if reference_channel is None:
            frames = origin + hop * np.arange(len(current))[:, None]
            weight = (frames - left) / (right - left)
            replacement = (1 - weight) * before * np.exp(1j * forward * (frames - left))
            replacement += weight * after * np.exp(1j * backward * (frames - right))
        else:
            replacement = spectrum[1:-1, reference_channel, :][:, band]
        change = np.zeros_like(current)
        change[:, band] = replacement - current[:, band]
        _add_windows(delta, origin - start, change[:, None, :])
    if fade_frames:
        fade = np.sin(np.arange(fade_frames) * (np.pi / (2 * fade_frames))) ** 2
        delta[:fade_frames, 0] *= fade
        delta[-fade_frames:, 0] *= fade[::-1]
    output = audio.astype(float, copy=True)
    output[start:stop, channel] += delta[:, 0]
    return output


def _spectra(
    audio: np.ndarray, start_frame: int, stop_frame: int
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield overlapping batches with one extra context hop on either side."""
    size, hop = len(WINDOW), SPECTRAL_FREEZE_HOP_FRAMES
    # Keep the hop grid fixed to the original even during a partial preview.
    first = start_frame // hop * hop - size + hop
    for origin in range(first, stop_frame, 128 * hop):
        left = origin - hop
        right = min(origin + 128 * hop, stop_frame + hop - 1) + size
        source = audio[max(0, left) : right]
        padded = np.pad(source, ((max(0, -left), max(0, right - len(audio))), (0, 0)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0)[::hop]
        yield origin, np.fft.rfft(windows * WINDOW)


def _add_windows(output: np.ndarray, origin: int, spectra: np.ndarray) -> None:
    rendered = np.fft.irfft(spectra) * (WINDOW / 2)
    for i, block in enumerate(rendered):
        frame = origin + i * SPECTRAL_FREEZE_HOP_FRAMES
        a, b = max(frame, 0), min(frame + len(WINDOW), len(output))
        output[a:b] += block[:, a - frame : b - frame].T


def recover_mono(
    audio: np.ndarray,
    alignment: Alignment,
    *,
    confirmed_mono: bool,
    groove: Literal["sum", "difference"],
    damage: Sequence[Span] = (),
) -> np.ndarray:
    """Fold a confirmed mono disc onto the left channel's timeline and level.

    Estimate alignment with left as reference. Supply damage in the original
    stereo coordinates. Crossfade over 1 ms around each marked defect.
    """
    _check_audio(audio)
    if confirmed_mono is not True or audio.shape[1] != 2:
        raise ValueError("Confirm a mono disc transferred to two channels")
    if groove not in ("sum", "difference") or alignment.inverted != (
        groove == "difference"
    ):
        raise ValueError("Groove selection must match the measured polarity")
    left = audio[:, 0]
    right = alignment.align(audio[:, 1])
    delay = alignment.delay_frames
    margin = 32 if delay != round(delay) else 0
    first = max(0, margin - round(delay))
    stop = min(len(audio), len(audio) - margin - round(delay))
    if first >= stop:
        raise ValueError("No overlapping groove audio")
    weight = np.full(len(audio), 0.5)
    fade = np.arange(48) / 48
    for span in damage:
        if span.channel > 1 or span.stop > len(audio):
            raise ValueError("Damage selection outside the stereo recording")
        shift = round(delay) if span.channel else 0
        pad = margin if span.channel else 0
        a = max(0, span.start - shift - pad)
        b = min(len(audio), span.stop - shift + pad)
        if a >= b:
            continue
        # A damaged left wall adds right weight. Opposing marks cancel.
        amount = 0.5 if span.channel == 0 else -0.5
        weight[a:b] += amount
        weight[max(a - 48, 0) : a] += amount * fade[max(48 - a, 0) :]
        weight[b : b + 48] += amount * fade[::-1][: len(audio) - b]
    np.clip(weight, 0, 1, out=weight)
    weight[:first] = 0
    weight[stop:] = 0
    return (left * (1 - weight) + right * weight)[:, None]


def _check_audio(audio: np.ndarray) -> None:
    if (
        audio.ndim != 2
        or not audio.size
        or audio.dtype.kind != "f"
        or not np.isfinite(audio).all()
    ):
        raise ValueError(
            "Expected finite floating-point audio shaped (frames, channels)"
        )


def _matches(original: np.ndarray, alternate: np.ndarray) -> bool:
    if len(original) < 64 or np.std(original) == 0:
        return False
    return bool(np.mean((original - alternate) ** 2) <= 0.01 * np.var(original))


def _peak(before: np.ndarray, flat: np.ndarray, after: np.ndarray) -> np.ndarray | None:
    if len(flat) > 48 or min(len(before), len(after)) < 3:
        return None
    # Cubic Hermite bridge with one-sided slope estimates at each end.
    width = len(flat) + 1
    t = np.arange(1, width) / width
    peak = np.zeros(len(flat))
    for side, u in ((before, t), (after, 1 - t)):
        a, b, c = side[-3:]
        slope = (3 * c - 4 * b + a) / 2
        if slope * flat[0] <= 0:
            return None
        peak += (1 - u) ** 2 * ((1 + 2 * u) * c + u * width * slope)
    if np.any(peak * np.sign(flat) < np.abs(flat)) or np.max(np.abs(peak)) > 2 * abs(
        flat[0]
    ):
        return None
    return peak


def _predict_gap(
    before: np.ndarray, after: np.ndarray, length: int
) -> np.ndarray | None:
    if length > 96 or min(len(before), len(after)) < (16 if length <= 4 else 64):
        return None
    forward = _predict(before, length)
    backward = _predict(after, length)
    if forward is None or backward is None:
        return None
    backward = backward[::-1]
    scale = max(np.std(before), np.std(after), 1e-8)
    if np.mean((forward - backward) ** 2) > (0.5 * scale) ** 2:
        return None
    weight = np.arange(1, length + 1) / (length + 1)
    return forward + weight * (backward - forward)


def _predict(context: np.ndarray, length: int) -> np.ndarray | None:
    order = min(24, len(context) // 3)
    windows = np.lib.stride_tricks.sliding_window_view(context, order + 1)
    coefficients = np.linalg.lstsq(windows[:, :-1], windows[:, -1], rcond=1e-6)[0]
    # Two poor predictors can agree merely because both converge to silence.
    error = windows[:, :-1] @ coefficients - windows[:, -1]
    if np.mean(error**2) > 0.1 * np.var(context) + 1e-16:
        return None
    samples = np.empty(order + length)
    samples[:order] = context[-order:]
    for i in range(length):
        samples[i + order] = samples[i : i + order] @ coefficients
    prediction = samples[order:]
    if not np.all(np.abs(prediction) <= 2 * np.max(np.abs(context))):
        return None
    return prediction
