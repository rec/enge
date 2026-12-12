"""Export an audio derivative and source-indexed restoration evidence."""

import csv
import wave
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from .restoration import Span


class Recording(BaseModel, frozen=True):
    """SHA-256 of interleaved little-endian float64 samples, before encoding."""

    sample_rate: int = Field(gt=0)
    channels: list[str]
    frames: int
    samples_sha256: str

    @classmethod
    def measure(
        cls, audio: np.ndarray, channels: list[str], sample_rate: int = 48000
    ) -> Self:
        if (
            audio.ndim != 2
            or not audio.size
            or audio.dtype.kind != "f"
            or audio.shape[1] != len(channels)
            or not all(channels)
            or len(set(channels)) != len(channels)
        ):
            raise ValueError("Provide floating-point audio with unique channel names")
        digest = sha256()
        for start in range(0, len(audio), 65536):
            block = np.ascontiguousarray(audio[start : start + 65536], dtype="<f8")
            if not np.isfinite(block).all():
                raise ValueError("Expected finite audio")
            digest.update(memoryview(block))
        return cls(
            sample_rate=sample_rate,
            channels=channels,
            frames=len(audio),
            samples_sha256=digest.hexdigest(),
        )


class Edit(BaseModel, frozen=True):
    """One applied operation, with selections in original source coordinates."""

    operation: str = Field(min_length=1)
    spans: list[Span] = Field(min_length=1)
    settings: dict[str, JsonValue] = Field(default_factory=dict)
    seed: int | None = None
    reconstructed: bool = False
    reference: str | None = None
    profile_selection: list[Span] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Observation(BaseModel, frozen=True):
    """A measured property of the original, independent of any reconstruction."""

    span: Span
    measurement: str = Field(min_length=1)
    value: float
    unit: str = Field(min_length=1)

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ProcessingRecord(BaseModel, frozen=True):
    original: Recording
    references: dict[str, Recording]
    derivative: Recording
    wav_sha256: str
    export_gain: float
    versions: dict[str, str]
    calibration: dict[str, JsonValue]
    observations: list[Observation]
    edits: list[Edit]
    review: list[Span]

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def export_restoration(
    directory: Path,
    original: np.ndarray,
    repaired: np.ndarray,
    *,
    channels: list[str],
    edits: list[Edit],
    observations: list[Observation],
    review: list[Span] | None = None,
    references: dict[str, Recording] | None = None,
    output_channels: list[str] | None = None,
    calibration: dict[str, JsonValue] | None = None,
    export_gain: float = 1,
) -> ProcessingRecord:
    """Write a new directory of 48 kHz audio, JSON provenance and CSV observations.

    Supply the actual operations in application order. The derivative sample
    hash identifies the unscaled result before PCM quantization.
    """
    source = Recording.measure(original, channels)
    result = Recording.measure(
        repaired, channels if output_channels is None else output_channels
    )
    references = references or {}
    review = review or []
    selections = [review, [o.span for o in observations]]
    for edit in edits:
        if edit.reference is not None and edit.reference not in references:
            raise ValueError("Missing reference recording for edit")
        selections.extend([edit.spans, edit.profile_selection])
    for group in selections:
        if any(s.stop > source.frames or s.channel >= len(channels) for s in group):
            raise ValueError("Selection outside the original recording")
    if not np.isfinite(export_gain) or export_gain <= 0:
        raise ValueError("Expected a finite positive export gain")
    if max(float(repaired.max()), -float(repaired.min())) * export_gain > 1:
        raise ValueError("Reduce export_gain to avoid clipping")
    if repaired.size * 4 > 2**32 - 37:
        raise ValueError("Derivative exceeds the PCM32 WAV size limit")
    versions = {
        "python": python_version(),
        "numpy": np.__version__,
        "enge": version("enge"),
        "ufor": version("ufor"),
    }
    directory.mkdir()
    path = directory / "derivative.wav"
    with path.open("xb") as file, wave.open(file, "wb") as stream:
        stream.setnchannels(len(result.channels))
        stream.setsampwidth(4)
        stream.setframerate(result.sample_rate)
        stream.setnframes(result.frames)
        for start in range(0, len(repaired), 65536):
            block = repaired[start : start + 65536].astype(float, copy=False)
            pcm = np.rint(block * export_gain * (2**31 - 1)).astype("<i4")
            stream.writeframesraw(pcm.tobytes())
    with path.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    record = ProcessingRecord(
        original=source,
        derivative=result,
        references=references,
        wav_sha256=digest,
        versions=versions,
        export_gain=export_gain,
        calibration=calibration or {},
        observations=observations,
        edits=edits,
        review=review,
    )
    with (directory / "measurements.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["channel", "start_frame", "stop_frame", "measurement", "value", "unit"]
        )
        for row in observations:
            span = row.span
            writer.writerow(
                [
                    channels[span.channel],
                    span.start,
                    span.stop,
                    row.measurement,
                    row.value,
                    row.unit,
                ]
            )
    with (directory / "record.json").open("x") as file:
        file.write(record.model_dump_json(indent=2))
    return record
