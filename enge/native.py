"""Prepare exact envelope boundaries and owned buffers for the native kernel."""

from collections.abc import Iterator
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise
from math import ceil
from typing import Literal

import numpy as np
from envelfo.runtime import envelfo_at, resolved_envelope
from ufor.approach import ExponentialApproach
from ufor.envelfo import EnvelfoState, Envelope, EnvelopeState
from ufor.envelope import segment_progress
from ufor.oscillator import Oscillator
from ufor.samples.processing import ChannelRoute, PanLaw
from ufor.segments import IndefiniteSegment, Segment

from . import _native


def channel_routes(
    inputs: list[str],
    outputs: list[str],
    routes: list[ChannelRoute],
    spatial: tuple[PanLaw, float, float] | None = None,
) -> list[list[float]]:
    """Prepare a route matrix in native input and output channel order."""
    return _native.prepare_channel_routes(
        inputs, outputs, [(r.input, r.output, r.gain) for r in routes], spatial
    )


@lru_cache
def prepare_oscillator(oscillator: Oscillator) -> _native.PreparedOscillator:
    """Reuse the portable declaration across repeat voice starts and blocks."""
    return _native.PreparedOscillator(oscillator.model_dump_json())


def render(
    oscillator: Oscillator,
    states: np.ndarray,
    frequencies: np.ndarray,
    sample_rate: int,
    gain: float,
    gains: np.ndarray,
    spans: np.ndarray,
    routes: list[list[float]],
    frames: int,
    filters: tuple[list[int], np.ndarray, np.ndarray] | None = None,
    filter_after_amplitude: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return owned audio and next-state buffers without changing the inputs."""
    waveform, duty = prepare_oscillator(oscillator).shape()
    return _native.render(
        waveform,
        duty,
        sample_rate,
        gain,
        np.ascontiguousarray(frequencies, dtype=np.float64),
        states,
        np.ascontiguousarray(gains, dtype=np.float64),
        spans,
        np.asarray(routes, dtype=np.float64),
        frames,
        filters,
        filter_after_amplitude,
    )


def envelope_spans(
    envelope: Envelope,
    state: EnvelfoState,
    start: int,
    frames: int,
    sample_rate: int,
    *,
    backend: Literal["numpy", "native"] = "numpy",
) -> np.ndarray:
    """Resolve half-open integer spans without rounding rational boundaries.

    Rows contain first, last, entry, delta, progress origin, signed denominator,
    local index origin, and curve. Rust evaluates each segment per sample.
    Later rows overwrite earlier rows, including the release's terminal level.
    """
    envelope = resolved_envelope(envelope, state)
    if not frames:
        return np.empty((0, 8))
    runtime = state.runtime
    assert isinstance(runtime, EnvelopeState)
    position = runtime.position
    if backend == "native" and runtime.phase != "idle":
        return _native.prepare_envelope_spans(
            envelope.model_dump_json(),
            (
                runtime.segment_index,
                runtime.start_value,
                (
                    position.at.as_integer_ratio(),
                    position.coordinate.as_integer_ratio(),
                    (
                        Fraction(0)
                        if position.paused
                        else position.direction * position.rate
                    ).as_integer_ratio(),
                ),
                runtime.phase == "release",
            ),
            start,
            frames,
            sample_rate,
        )
    if backend == "numpy" and position.direction == -1:
        return np.array(
            [
                [
                    i,
                    i + 1,
                    0
                    if (
                        v := envelfo_at(
                            envelope, state, Fraction(start + i, sample_rate)
                        )
                    ).status
                    == "complete"
                    else v.value,
                    0,
                    0,
                    1,
                    i,
                    0,
                ]
                for i in range(frames)
            ],
            dtype=np.float64,
        )
    if backend == "native" or position.paused or not position.rate:
        value = envelfo_at(envelope, state, Fraction(start, sample_rate))
        return np.array(
            [
                [
                    0,
                    frames,
                    0 if value.status == "complete" else value.value,
                    0,
                    0,
                    1,
                    0,
                    0,
                ]
            ],
            dtype=np.float64,
        )
    parts = envelope.release if runtime.phase == "release" else envelope.segments
    indefinite = any(
        isinstance(s, IndefiniteSegment)
        for s in [*envelope.segments, *envelope.release]
    )
    parts = parts[runtime.segment_index :]
    total = sum((s.duration for s in parts if isinstance(s, Segment)), Fraction(0))
    scale = Fraction(1) if indefinite else total
    speed = position.rate * scale
    if not speed:
        value = envelfo_at(envelope, state, Fraction(start, sample_rate))
        return np.array(
            [
                [
                    0,
                    frames,
                    0 if value.status == "complete" else value.value,
                    0,
                    0,
                    1,
                    0,
                    0,
                ]
            ],
            dtype=np.float64,
        )
    elapsed = (
        position.coordinate * scale / speed + Fraction(start, sample_rate) - position.at
    )
    scaled = [
        s.model_copy(update={"duration": s.duration / speed})
        if isinstance(s, Segment)
        else s
        for s in parts
    ]
    return np.asarray(
        _spans(
            runtime.start_value,
            scaled,
            elapsed,
            frames,
            sample_rate,
            0,
            runtime.phase == "release",
        ),
        dtype=np.float64,
    )


def segment_spans(
    segment: Segment,
    entry: float,
    elapsed: Fraction,
    frames: int,
    sample_rate: int,
) -> Iterator[tuple[int, int, float, float, float, float, float]]:
    """Prepare moving spans for one finite segment's local phase."""
    duration = segment.duration
    first = max(0, ceil(-elapsed * sample_rate))
    last = min(frames, ceil((duration - elapsed) * sample_rate))
    if not duration or first >= last:
        return
    delta = segment.to - entry
    table = segment.progress_table
    if table is None:
        yield (
            first,
            last,
            entry,
            delta,
            float(elapsed / duration),
            float(duration * sample_rate),
            segment.curve,
        )
        return
    if last - first == 1:
        position = (elapsed + Fraction(first, sample_rate)) / duration
        yield (
            first,
            last,
            entry + delta * segment_progress(float(position), segment),
            0,
            0,
            1,
            0,
        )
        return
    step = duration / (len(table) - 1)
    for i, (a, b) in enumerate(pairwise(table)):
        origin = elapsed - i * step
        left = max(first, ceil(-origin * sample_rate))
        right = min(last, ceil((step - origin) * sample_rate))
        if left < right:
            start = entry + delta * a
            target = entry + delta * b
            yield (
                left,
                right,
                start,
                target - start,
                float(origin / step),
                float(step * sample_rate),
                0,
            )


def _spans(
    initial: float,
    segments: list[Segment | IndefiniteSegment | ExponentialApproach],
    elapsed: Fraction,
    frames: int,
    sample_rate: int,
    offset: int,
    silence_after: bool,
) -> list[list[float]]:
    terminal = initial
    for segment in segments:
        if isinstance(segment, ExponentialApproach):
            raise ValueError("Captured envelope must be resolved before sampling")
        if isinstance(segment, IndefiniteSegment):
            break
        terminal = segment.to
    spans: list[list[float]] = [[offset, offset + frames, terminal, 0, 0, 1, offset, 0]]
    boundary = Fraction(0)
    entry = initial
    for segment in segments:
        if isinstance(segment, ExponentialApproach):
            raise ValueError("Captured envelope must be resolved before sampling")
        if isinstance(segment, IndefiniteSegment):
            first = min(frames, max(0, ceil((boundary - elapsed) * sample_rate)))
            spans.append([first + offset, offset + frames, entry, 0, 0, 1, offset, 0])
            return spans
        if boundary == 0 and segment.duration > 0 and elapsed < 0:
            first = min(frames, ceil(-elapsed * sample_rate))
            spans.append([offset, first + offset, entry, 0, 0, 1, offset, 0])
        spans.extend(
            [
                first + offset,
                last + offset,
                level,
                delta,
                origin,
                duration,
                offset,
                curve,
            ]
            for first, last, level, delta, origin, duration, curve in segment_spans(
                segment, entry, elapsed - boundary, frames, sample_rate
            )
        )
        boundary += segment.duration
        entry = segment.to
    if silence_after:
        first = max(0, ceil((boundary - elapsed) * sample_rate)) if boundary else 0
        spans.append(
            [min(first, frames) + offset, frames + offset, 0, 0, 0, 1, offset, 0]
        )
    return spans
