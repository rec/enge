"""Prepare 48 kHz loops for beat-locked playback and chromatic pad layouts."""

from fractions import Fraction
from itertools import pairwise

import numpy as np
from ufor.control import TempoMap
from ufor.samples import instrument, playback
from ufor.samples.enums import PlaybackMode
from ufor.samples.processing import ChannelRoute
from ufor.samples.window import SourceWindowControls

from . import _native


def suggest_markers(audio: np.ndarray) -> list[int]:
    """Return editable frame boundaries including zero and the exclusive end."""
    _check_audio(audio)
    level = np.max(np.abs(audio), axis=1)
    # Compare each millisecond with the preceding 20 ms, across all channels.
    peaks = np.maximum.reduceat(level, np.arange(0, len(level), 48))
    running = np.cumsum(np.pad(peaks, (21, 0)))
    background = (running[20:-1] - running[:-21]) / 20
    candidates = np.flatnonzero(peaks > np.maximum(3 * background, peaks.max() * 0.04))
    markers = [0]
    for block in candidates:
        start = int(block * 48)
        if start - markers[-1] < 1440:
            continue
        onset = np.argmax(level[start : start + 48] >= peaks[block] * 0.1)
        markers.append(start + int(onset))
    return [*markers, len(level)]


def stretch_loop(
    audio: np.ndarray,
    markers: list[int],
    beats: list[Fraction],
    tempo: TempoMap,
    *,
    pitch: float = 1.0,
    attack_frames: int = 480,
) -> tuple[np.ndarray, list[int]]:
    """Place each marker at an elapsed beat, preserving the initial attack.

    The pitch ratio applies to the sustained part. Set attack_frames to zero
    to transpose entire slices. Supply the returned boundaries to slice_body.
    """
    _check_audio(audio)
    _check_markers(markers)
    if markers[-1] != len(audio) or len(beats) != len(markers) or beats[0] != 0:
        raise ValueError("Provide one beat per boundary covering the whole loop")
    if not np.isfinite(pitch) or pitch <= 0 or attack_frames < 0:
        raise ValueError("Expected positive pitch and nonnegative attack length")
    target = []
    for beat in beats:
        if (time := tempo.time_for_elapsed_beat(beat)) is None:
            raise ValueError("Tempo map stops before the requested beat")
        target.append(round(time * 48000))
    _check_markers(target)
    result = []
    for (start, end), (left, right) in zip(
        pairwise(markers), pairwise(target), strict=True
    ):
        source = audio[start:end]
        length = right - left
        if length == len(source) and pitch == 1:
            result.append(source)
            continue
        if min(length, len(source)) <= attack_frames:
            raise ValueError("Attack must leave audio to stretch in each slice")
        result.append(
            stretch_tail(source[attack_frames:], length, pitch, source, attack_frames)
        )
    return np.concatenate(result), target


def stretch_tail(
    tail: np.ndarray, length: int, pitch: float, prefix: np.ndarray, attack_frames: int
) -> np.ndarray:
    """Keep the rendered attack and crossfade its continuation into the tail."""
    if not hasattr(_native, "rubberband_stretch"):
        raise RuntimeError("Build enge with Rubber Band to stretch slices")
    stretched = _native.rubberband_stretch(
        np.ascontiguousarray(tail, dtype=np.float64),
        (length - attack_frames) / len(tail),
        pitch,
    )
    blend = min(96, attack_frames, len(prefix) - attack_frames, len(stretched))
    if not attack_frames:
        return stretched
    fade = np.linspace(0, 1, blend)[:, None]
    continuation = prefix[attack_frames : attack_frames + blend]
    stretched[:blend] = continuation * (1 - fade) + stretched[:blend] * fade
    return np.concatenate((prefix[:attack_frames], stretched))


def slice_body(
    asset: str, markers: list[int], channels: list[ChannelRoute], first_key: int = 36
) -> instrument.SampleInstrument:
    """Map successive intervals of one asset to consecutive one-shot keys."""
    _check_markers(markers)
    if not 0 <= first_key <= 129 - len(markers):
        raise ValueError("Slice keys must fit within MIDI keys 0 through 127")
    slices = []
    slots = []
    for key, (start, end) in enumerate(pairwise(markers), first_key):
        name = f"pad-{key}"
        slices.append(
            playback.Slice(name=name, asset=asset, start_frame=start, end_frame=end)
        )
        slots.append(
            instrument.SampleSlot(
                name=name,
                slice=name,
                channels=channels,
                mapping=playback.Mapping(
                    lowest_key=key, highest_key=key, pitch_tracking=False
                ),
                playback=playback.SlotPlayback(mode=PlaybackMode.one_shot),
                source_window=SourceWindowControls(),
            )
        )
    return instrument.SampleInstrument(
        slices=slices, slots=slots, settings=instrument.SampleSettings()
    )


def _check_audio(audio: np.ndarray) -> None:
    if audio.ndim != 2 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Expected finite audio in frames by channels")


def _check_markers(markers: list[int]) -> None:
    if len(markers) < 2 or markers[0] != 0 or any(a >= b for a, b in pairwise(markers)):
        raise ValueError("Frame boundaries must start at zero and increase")
