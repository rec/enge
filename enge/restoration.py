"""Non-destructive repair of 48 kHz recordings, indexed in source frames."""

from collections.abc import Sequence
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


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
        triggered = False
        for offset in range(1, len(samples) - 1, 512):
            block = samples[offset - 1 : offset + 513]
            residual = np.abs(np.diff(block, n=2))
            background = np.median(residual)
            strong = max(threshold, 12 * background)
            weak = max(threshold / 16, 5 * background)
            for index in np.flatnonzero(residual >= weak):
                frame = offset + int(index)
                if frame - stop > 96 or not stop:
                    if triggered:
                        spans.append(Span(channel=channel, start=start, stop=stop))
                    start = frame
                    triggered = False
                stop = frame + 1
                triggered = triggered or residual[index] >= strong
        if triggered:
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
    if not 0 <= start_frame < stop_frame <= len(audio):
        raise ValueError("Invalid output range")
    region = audio[start_frame:stop_frame]
    _check_audio(region)
    output = region.astype(float, copy=True)
    review = []
    ordered = sorted(spans, key=lambda s: (s.channel, s.start))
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
        if length > 96 or min(len(before), len(after)) < (16 if length <= 4 else 64):
            review.append(span)
            continue
        forward = _predict(before, length)
        backward = _predict(after, length)
        if forward is None or backward is None:
            review.append(span)
            continue
        backward = backward[::-1]
        scale = max(np.std(before), np.std(after), 1e-8)
        if np.mean((forward - backward) ** 2) > (0.5 * scale) ** 2:
            review.append(span)
            continue
        weight = np.arange(1, length + 1) / (length + 1)
        prediction = forward + weight * (backward - forward)
        a, b = max(start, start_frame), min(stop, stop_frame)
        output[a - start_frame : b - start_frame, channel] = prediction[
            a - start : b - start
        ]
    return output, review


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
