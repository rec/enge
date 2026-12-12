"""Export aligned stereo Broadcast WAV files for DAW import."""

import re
from collections.abc import Callable, Iterable
from contextlib import ExitStack, closing
from datetime import datetime
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from typing import IO, Literal

import numpy as np
from ufor.library import Library
from ufor.samples.instrument import SampleInstrumentScore

from . import _native
from ._pcm import write_pcm24
from .render import StemManifest, _manifest, _prepare_stems


class BroadcastManifest(StemManifest, frozen=True):
    origin: int
    time_reference: int
    peaks: dict[str, float]


def render_bwf(
    library: Library | Path | _native.PreparedScoreLibrary,
    selector: str,
    destination: Path,
    outputs: list[str],
    *,
    start: int = 0,
    end: int | None = None,
    cue: str | None = None,
    tail_frames: int = 0,
    origin: int = 0,
    block_size: int = 4096,
    backend: Literal["numpy", "native"] = "native",
    load_samples: Callable[[str, SampleInstrumentScore], dict[str, np.ndarray]]
    | None = None,
) -> BroadcastManifest:
    """Render an arrangement to a new directory of aligned Broadcast WAV files."""
    if type(start) is not int or (end is not None and type(end) is not int):
        raise ValueError("Arrangement bounds must be integer frames")
    if len(set(outputs)) != len(outputs):
        raise ValueError("Select each output only once")
    plan, blocks = _prepare_stems(
        library,
        selector,
        outputs,
        start,
        end,
        cue,
        tail_frames,
        block_size,
        backend,
        load_samples,
    )
    with closing(blocks):
        metadata = _manifest(plan, {n: n for n in outputs}, cue, tail_frames)
        return write_bwf(blocks, destination, metadata, origin=origin)


def write_bwf(
    blocks: Iterable[dict[str, np.ndarray]],
    destination: Path,
    manifest: StemManifest,
    *,
    origin: int = 0,
) -> BroadcastManifest:
    """Write synchronous left/right blocks including the manifest's rendered tail."""
    if destination.exists():
        raise FileExistsError(destination)
    if type(origin) is not int:
        raise ValueError("Origin must be an integer frame")
    rate = manifest.sample_rate
    if not 0 < rate * 6 < 2**32:
        raise ValueError("Invalid WAV sample rate")
    if (
        manifest.musical_end <= manifest.start
        or manifest.tail_frames < 0
        or manifest.end != manifest.musical_end + manifest.tail_frames
    ):
        raise ValueError("Inconsistent musical interval and tail")
    reference = origin + manifest.start
    if not 0 <= reference < 2**64:
        raise ValueError("Time reference must fit an unsigned 64-bit integer")
    frames = manifest.end - manifest.start
    if frames * 6 >= 2**32:
        raise ValueError("Export exceeds the RIFF size limit")
    names = {f.output for f in manifest.files}
    if (
        not names
        or len(names) != len(manifest.files)
        or any(not n.strip() or "\0" in n for n in names)
    ):
        raise ValueError("Provide unique nonempty output names without NUL")
    if len(set(manifest.summing_set)) != len(
        manifest.summing_set
    ) or not names.issuperset(manifest.summing_set):
        raise ValueError("Invalid summing set")
    if any(
        f.channels != ["left", "right"]
        or f.start != manifest.start
        or f.frames != frames
        for f in manifest.files
    ):
        raise ValueError(
            "All stems must share the manifest interval and left, right layout"
        )
    points = [
        (c.name, c.start - manifest.start)
        for c in manifest.cues
        if manifest.start <= c.start < manifest.musical_end
    ]
    markers = _markers(sorted(points, key=lambda p: p[1]))
    used: set[str] = set()
    tracks = [
        f.model_copy(update={"path": _filename(f.output, used)}) for f in manifest.files
    ]
    created = datetime.now()
    headers = {
        f.output: _header(
            f"{f.role} | left/right | {f.output}",
            rate,
            frames,
            reference,
            created,
            markers,
        )
        for f in tracks
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        folder = Path(temp)
        with ExitStack() as stack:
            files: dict[str, IO[bytes]] = {
                f.output: stack.enter_context((folder / f.path).open("xb"))
                for f in tracks
            }
            for name, stream in files.items():
                stream.write(headers[name])
            peaks = _write_blocks(files, blocks, frames)
        result = BroadcastManifest(
            **manifest.model_dump(
                exclude={"files", "origin", "time_reference", "peaks"}
            ),
            files=tracks,
            origin=origin,
            time_reference=reference,
            peaks=peaks,
        )
        (folder / "manifest.json").write_text(
            result.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        folder.rename(destination)
    return result


def _write_blocks(
    files: dict[str, IO[bytes]], blocks: Iterable[dict[str, np.ndarray]], frames: int
) -> dict[str, float]:
    written = 0
    peaks = dict.fromkeys(files, 0.0)
    for batch in blocks:
        if batch.keys() != files.keys():
            raise ValueError("Every block must supply all and only the selected tracks")
        if any(a.ndim != 2 or a.dtype.kind != "f" for a in batch.values()):
            raise ValueError("Expected stereo floating-point blocks")
        lengths = {len(a) for a in batch.values()}
        if len(lengths) != 1:
            raise ValueError("Track blocks must have equal frame counts")
        written += lengths.pop()
        if written > frames:
            raise ValueError("Audio exceeds declared frame count")
        for name, audio in batch.items():
            peak = write_pcm24(files[name], name, audio)
            peaks[name] = max(peaks[name], peak)
    if written != frames:
        raise ValueError(f"Expected {frames} frames, received {written}")
    return peaks


def _filename(name: str, used: set[str]) -> str:
    # A fixed prefix also avoids Windows device names such as CON and COM1.
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", name)[:100]
    base = f"track-{stem}"
    candidate = base
    index = 1
    while candidate.lower() in used:
        index += 1
        candidate = f"{base}-{index}"
    used.add(candidate.lower())
    return f"{candidate}.wav"


def _chunk(tag: bytes, data: bytes) -> bytes:
    return pack("<4sI", tag, len(data)) + data + bytes(len(data) % 2)


def _markers(points: list[tuple[str, int]]) -> bytes:
    if not points:
        return b""
    cues = bytearray(pack("<I", len(points)))
    labels = bytearray(b"adtl")
    for number, (name, offset) in enumerate(points, 1):
        cues.extend(pack("<II4sIII", number, offset, b"data", 0, 0, offset))
        label = pack("<I", number) + name.encode() + b"\0"
        labels.extend(_chunk(b"labl", label))
    return _chunk(b"cue ", bytes(cues)) + _chunk(b"LIST", bytes(labels))


def _header(
    description: str,
    sample_rate: int,
    frames: int,
    reference: int,
    created: datetime,
    markers: bytes,
) -> bytes:
    # EBU Tech 3285 version 0. TimeReference is low word first.
    bext = pack(
        "<256s32s32s10s8sQH254x",
        description.encode("ascii", "replace"),
        b"enge",
        b"",
        created.strftime("%Y-%m-%d").encode(),
        created.strftime("%H:%M:%S").encode(),
        reference,
        0,
    )
    fmt = pack("<HHIIHH", 1, 2, sample_rate, sample_rate * 6, 6, 24)
    body = b"WAVE" + _chunk(b"fmt ", fmt) + _chunk(b"bext", bext) + markers
    data_size = frames * 6
    size = len(body) + 8 + data_size
    if size >= 2**32:
        raise ValueError("Export exceeds the RIFF size limit")
    return pack("<4sI", b"RIFF", size) + body + pack("<4sI", b"data", data_size)
