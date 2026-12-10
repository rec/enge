"""NumPy reference state for bounded, frame-timed loop recording and playback."""

from enum import StrEnum, auto
from math import isfinite

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from ufor.audio_effects import LooperCommand


class LooperMode(StrEnum):
    idle = auto()
    recording = auto()
    playing = auto()


class ScheduledLoopCommand(BaseModel, frozen=True):
    frame: int = Field(ge=0)
    command: LooperCommand


class LooperState(BaseModel):
    samples: list[list[float]]
    mode: LooperMode = LooperMode.idle
    length: int = Field(default=0, ge=0)
    cursor: int = Field(default=0, ge=0)
    pending: list[ScheduledLoopCommand] = Field(default_factory=list)

    def enqueue(self, frame: int, command: LooperCommand, capacity: int) -> None:
        if len(self.pending) >= capacity:
            raise ValueError("Looper command capacity exhausted")
        self.pending.append(ScheduledLoopCommand(frame=frame, command=command))

    def record(self, *, input_ended: bool) -> None:
        if input_ended:
            raise ValueError("Looper recording requires live input")
        self.mode = LooperMode.recording
        self.length = 0
        self.cursor = 0

    def play(self) -> None:
        if self.length == 0:
            raise ValueError("Looper playback requires a recording")
        self.mode = LooperMode.playing
        self.cursor = 0

    def stop(self) -> None:
        self.mode = LooperMode.idle
        self.cursor = 0

    def process(
        self, source: np.ndarray, frame: int, *, input_ended: bool
    ) -> tuple[np.ndarray, bool]:
        while self.pending and self.pending[0].frame <= frame:
            command = self.pending.pop(0).command
            match command:
                case LooperCommand.record:
                    self.record(input_ended=input_ended)
                case LooperCommand.play:
                    self.play()
                case LooperCommand.stop:
                    self.stop()
        if self.mode == LooperMode.playing:
            audio = np.asarray(self.samples[self.cursor])
            self.cursor = (self.cursor + 1) % self.length
            return audio, False
        if input_ended:
            self.stop()
            return source, not self.pending
        if self.mode == LooperMode.recording and self.length < len(self.samples):
            self.samples[self.length] = source.tolist()
            self.length += 1
        return source, False

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def recording_frames(seconds: float, sample_rate: int) -> int:
    span = seconds * sample_rate
    if not isfinite(span) or not 1 <= (frames := round(span)) < 2**53:
        raise ValueError(
            "Looper recording capacity must be a positive exact frame count"
        )
    return frames


def validate_state(
    state: LooperState, frames: int, channels: int, capacity: int, frame: int
) -> None:
    if (
        len(state.samples) != frames
        or any(len(row) != channels for row in state.samples)
        or state.length > frames
        or (
            state.cursor >= state.length
            if state.mode == LooperMode.playing
            else state.cursor != 0
        )
        or len(state.pending) > capacity
    ):
        raise ValueError("Invalid looper snapshot")
    for action in state.pending:
        if action.frame < frame:
            raise ValueError("Invalid looper command ordering")
        frame = action.frame
