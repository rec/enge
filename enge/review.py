"""Disk-backed waveform, spectrum and candidate review for 48 kHz recordings."""

from collections import OrderedDict
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel

from .restoration import LossScanner, Span
from .spectral_transform import WINDOW


class Candidate(BaseModel, frozen=True):
    """A possible defect, not evidence of an edit."""

    span: Span
    kind: Literal["clipping", "dropout", "spectral_change", "repeat"]
    previous_start: int | None = None
    note: str = ""
    rejected: bool = False


class ReviewIndex(BaseModel, frozen=True):
    """Read selected time ranges without loading the complete index."""

    frames: int
    channels: int
    widths: list[int]

    def read(self, directory: Path, width: int, start: int, stop: int) -> np.ndarray:
        """Return tiles by channel with minimum, maximum and FFT magnitudes."""
        if width not in self.widths or not 0 <= start < stop <= self.frames:
            raise ValueError(
                "Select an indexed width and an interval inside the recording"
            )
        first = start // width
        count = (stop - 1) // width + 1 - first
        size = self.channels * (len(WINDOW) // 2 + 3)
        with (directory / f"{width}.bin").open("rb") as file:
            file.seek(_DTYPE.itemsize * size * first)
            data = np.fromfile(file, dtype=_DTYPE, count=count * size)
        return data.reshape(count, self.channels, size // self.channels)


def index_recording(directory: Path, blocks: Iterable[np.ndarray]) -> ReviewIndex:
    """Consume consecutive floating-point blocks once. Write to a new directory."""
    directory.mkdir()
    widths = [len(WINDOW) * 8**i for i in range(4)]
    pending: list[list[np.ndarray]] = [[] for _ in widths]
    scanner = LossScanner()
    previous: np.ndarray | None = None
    history: list[OrderedDict[bytes, int]] = []
    frames = 0
    with ExitStack() as stack:
        files = [
            stack.enter_context((directory / f"{w}.bin").open("xb")) for w in widths
        ]
        log = stack.enter_context((directory / "candidates.jsonl").open("x"))
        for audio, final in _windows(blocks):
            losses = scanner.feed(audio, final=final)
            candidates = [Candidate(kind="clipping", span=s) for s in losses.clipping]
            candidates.extend(
                Candidate(kind="dropout", span=s) for s in losses.dropouts
            )
            if not history:
                history = [OrderedDict() for _ in audio.T]
            spectrum = np.abs(
                np.fft.rfft(audio.T * WINDOW[: len(audio)], n=len(WINDOW))
            )
            if len(audio) == len(WINDOW):
                norms = np.linalg.norm(spectrum, axis=1)
                shape = spectrum / np.maximum(norms[:, None], 1e-12)
                for channel, samples in enumerate(audio.T):
                    if norms[channel] < 1e-6:
                        continue
                    span = Span(channel=channel, start=frames, stop=frames + len(audio))
                    if (
                        previous is not None
                        and previous[channel].any()
                        and (previous[channel] @ shape[channel] < 0.25)
                    ):
                        candidates.append(Candidate(kind="spectral_change", span=span))
                    recent = history[channel]
                    while recent and frames - next(iter(recent.values())) > 60 * 48000:
                        recent.popitem(last=False)
                    digest = sha256(samples.tobytes()).digest()
                    if (earlier := recent.pop(digest, None)) is not None:
                        candidates.append(
                            Candidate(kind="repeat", span=span, previous_start=earlier)
                        )
                    recent[digest] = frames
                shape[norms < 1e-6] = 0
                previous = shape
            for candidate in candidates:
                print(candidate.model_dump_json(), file=log)
            tile = np.column_stack((audio.min(axis=0), audio.max(axis=0), spectrum))
            for level, file in enumerate(files):
                file.write(tile.astype(_DTYPE, copy=False).tobytes())
                if level == len(files) - 1:
                    break
                group = pending[level]
                group.append(tile)
                if len(group) < 8 and not final:
                    break
                # Preserve brief peaks even in the final partial group.
                tile = np.max(group, axis=0)
                tile[:, 0] = np.min([t[:, 0] for t in group], axis=0)
                group.clear()
            frames += len(audio)
    if not frames:
        raise ValueError("Provide at least one audio block")
    index = ReviewIndex(frames=frames, channels=len(history), widths=widths)
    (directory / "index.json").write_text(index.model_dump_json())
    return index


def read_candidates(path: Path) -> Iterator[Candidate]:
    """Read the initial candidates or an annotated export in source coordinates."""
    with path.open() as file:
        for line in file:
            yield Candidate.model_validate_json(line)


def export_review(path: Path, candidates: Iterable[Candidate]) -> None:
    """Save decisions separately without overwriting the initial observations."""
    with path.open("x") as file:
        for candidate in candidates:
            print(candidate.model_dump_json(), file=file)


def _windows(blocks: Iterable[np.ndarray]) -> Iterator[tuple[np.ndarray, bool]]:
    buffer: np.ndarray | None = None
    used = 0
    for block in blocks:
        if block.ndim != 2 or not block.size or block.dtype.kind != "f":
            raise ValueError("Expected floating-point blocks shaped (frames, channels)")
        if buffer is None:
            buffer = np.empty((len(WINDOW), block.shape[1]))
        if block.shape[1] != buffer.shape[1]:
            raise ValueError("Channel count changed during review")
        while len(block):
            if used == len(buffer):
                yield buffer, False
                used = 0
            count = min(len(block), len(buffer) - used)
            buffer[used : used + count] = block[:count]
            used += count
            block = block[count:]
    if buffer is not None:
        yield buffer[:used], True


_DTYPE = np.dtype("<f4")
