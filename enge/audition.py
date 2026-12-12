"""Host-driven, sample-synchronous comparison of aligned recordings at 48 kHz."""

from collections.abc import Sequence
from pathlib import Path
from random import Random
from secrets import randbits
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from .processing_record import Recording


class Trial(BaseModel, frozen=True):
    """Private assignment for one trial, in playback order."""

    original: Literal["A", "B"]
    answer: Literal["A", "B"]


class AnswerKey(BaseModel, frozen=True):
    """Keep this record away from the listener until responses are final."""

    original: Recording
    repaired: Recording
    start_frame: int
    stop_frame: int
    original_gain: float
    repaired_gain: float
    seed: int
    trials: list[Trial]

    model_config = ConfigDict(allow_inf_nan=False)

    def export(self, path: Path, responses: Sequence[Literal["A", "B"]]) -> int:
        """Save trial assignments and responses together and return correct count."""
        results = Results(key=self, responses=list(responses))
        if len(results.responses) != len(self.trials):
            raise ValueError("Provide one response per trial")
        with path.open("x") as file:
            file.write(results.model_dump_json(indent=2))
        return sum(
            t.answer == r for t, r in zip(self.trials, results.responses, strict=True)
        )


class Results(BaseModel, frozen=True):
    key: AnswerKey
    responses: list[Literal["A", "B"]]


class BlindTrial:
    """Play A, B or X at a host-supplied offset from the loop start."""

    def __init__(self, a: np.ndarray, b: np.ndarray, x: np.ndarray) -> None:
        self._cues = {"A": a, "B": b, "X": x}

    def read(self, cue: Literal["A", "B", "X"], offset: int, frames: int) -> np.ndarray:
        return _read(self._cues[cue], offset, frames)


class Audition:
    """Compare matching frame ranges. Keep advancing the offset when switching."""

    def __init__(
        self,
        original: np.ndarray,
        repaired: np.ndarray,
        *,
        start_frame: int = 0,
        stop_frame: int | None = None,
    ) -> None:
        if stop_frame is None:
            stop_frame = len(original)
        if (
            original.ndim != 2
            or not original.size
            or original.shape != repaired.shape
            or not 0 <= start_frame < stop_frame <= len(original)
        ):
            raise ValueError("Choose a shared loop on aligned arrays of the same shape")
        self._original = original[start_frame:stop_frame].astype(float, copy=True)
        self._repaired = repaired[start_frame:stop_frame].astype(float, copy=True)
        if (
            not np.isfinite(self._original).all()
            or not np.isfinite(self._repaired).all()
        ):
            raise ValueError("Expected finite audio")
        self.start_frame = start_frame
        self.stop_frame = stop_frame

    def read(
        self,
        cue: Literal["original", "repaired", "difference"],
        offset: int,
        frames: int,
    ) -> np.ndarray:
        """Read an unscaled preview, wrapping at the exclusive loop end."""
        if cue == "original":
            return _read(self._original, offset, frames)
        if cue == "repaired":
            return _read(self._repaired, offset, frames)
        if cue == "difference":
            return _read(self._original, offset, frames) - _read(
                self._repaired, offset, frames
            )
        raise ValueError("Choose original, repaired or difference")

    def abx(
        self, count: int, *, seed: int | None = None
    ) -> tuple[list[BlindTrial], AnswerKey]:
        """Randomize A/B and X independently. Match linked RMS by attenuation."""
        if count < 1:
            raise ValueError("Expected at least one trial")
        if seed is None:
            seed = randbits(64)
        generator = Random(seed)
        levels = [
            float(np.sqrt(np.mean(a**2))) for a in (self._original, self._repaired)
        ]
        if min(levels) == 0:
            raise ValueError("Cannot match a silent loop")
        original_gain, repaired_gain = (min(levels) / v for v in levels)
        original = self._original * original_gain
        repaired = self._repaired * repaired_gain
        assignments = []
        playback = []
        for _ in range(count):
            trial = Trial(
                original=generator.choice(("A", "B")),
                answer=generator.choice(("A", "B")),
            )
            assignments.append(trial)
            a, b = (
                (original, repaired) if trial.original == "A" else (repaired, original)
            )
            playback.append(BlindTrial(a, b, a if trial.answer == "A" else b))
        channels = [str(i) for i in range(original.shape[1])]
        key = AnswerKey(
            original=Recording.measure(self._original, channels),
            repaired=Recording.measure(self._repaired, channels),
            start_frame=self.start_frame,
            stop_frame=self.stop_frame,
            original_gain=original_gain,
            repaired_gain=repaired_gain,
            seed=seed,
            trials=assignments,
        )
        return playback, key


def _read(audio: np.ndarray, offset: int, frames: int) -> np.ndarray:
    if offset < 0 or frames < 0:
        raise ValueError("Expected nonnegative playback offset and length")
    return audio[(offset % len(audio) + np.arange(frames)) % len(audio)]
