"""Play a mono sample slice with a wrapping grain launch cursor."""

from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from ufor import audio_effects
from ufor.samples.source import GranularSource

from . import _native

TARGETS = (
    ("granular", "position"),
    ("granular", "freeze"),
    ("granular", "duration_seconds"),
    ("granular", "density_hz"),
)


class Grain(BaseModel):
    position: float = Field(ge=0)
    age: int = Field(ge=0)
    length: int = Field(ge=2)
    gain: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def active(self) -> Self:
        if self.age >= self.length:
            raise ValueError("Grain has already ended")
        return self

    model_config = ConfigDict(allow_inf_nan=False)


class GrainVoice(BaseModel):
    """Snapshot of one note. Phase one schedules a grain on the first frame."""

    cursor: float = Field(default=0, ge=0)
    phase: float = Field(default=1, ge=0, le=1)
    grains: list[Grain] = Field(default_factory=list, max_length=4096)

    def render(
        self,
        source: GranularSource,
        recording: tuple[np.ndarray, int],
        sample_rate: int,
        ratios: np.ndarray,
        values: dict[tuple[str, str], np.ndarray],
        capacity: int,
        backend: Literal["numpy", "native"],
    ) -> np.ndarray:
        """Render while other voices leave this many slots, including active grains."""
        audio, native_rate = recording
        span = len(audio)
        if (
            self.cursor >= span
            or any(g.position >= span for g in self.grains)
            or not len(self.grains) <= capacity <= 4096
        ):
            raise ValueError("Invalid granular voice state")
        controls = np.empty((len(ratios), 5))
        controls[:, 0] = ratios
        for i, target in enumerate(TARGETS, 1):
            controls[:, i] = (
                values[target][: len(ratios)]
                if target in values
                else getattr(source, target[1])
            )
        if backend == "native":
            state = [(g.position, g.age, g.length, g.gain) for g in self.grains]
            audio, (self.cursor, self.phase, active) = _native.render_granular(
                audio,
                (native_rate, sample_rate),
                (self.cursor, self.phase, state),
                controls,
                capacity,
            )
            self.grains = [
                Grain(position=p, age=a, length=n, gain=g) for p, a, n, g in active
            ]
            return audio
        result = np.zeros(len(ratios))
        speed = native_rate / sample_rate
        for i, (pitch, position, freeze, duration, density) in enumerate(
            controls.tolist()
        ):
            result[i] = self.sample(
                audio,
                speed,
                sample_rate,
                pitch,
                position,
                freeze,
                duration,
                density,
                capacity,
            )
        return result

    def sample(
        self,
        audio: np.ndarray,
        speed: float,
        sample_rate: int,
        pitch: float,
        position: float,
        freeze: float,
        duration: float,
        density: float,
        capacity: int,
    ) -> float:
        span = len(audio)
        output = 0.0
        if self.phase == 1:
            launch, self.phase = True, 0.0
        else:
            launch, self.phase = audio_effects.grain_launches(
                self.phase, density, sample_rate
            )
        if launch and len(self.grains) < capacity:
            self.grains.append(
                Grain(
                    position=(self.cursor + position * span) % span,
                    age=0,
                    length=max(2, round(duration * sample_rate)),
                    gain=audio_effects.grain_gain(density, duration),
                )
            )
        if freeze < 0.5:
            self.cursor = (self.cursor + speed) % span
        for grain in self.grains:
            left = int(grain.position)
            fraction = grain.position - left
            value = audio[left] + fraction * (audio[(left + 1) % span] - audio[left])
            output += (
                value * audio_effects.grain_window(grain.age, grain.length) * grain.gain
            )
            grain.position = (grain.position + pitch * speed) % span
            grain.age += 1
        self.grains = [g for g in self.grains if g.age < g.length]
        return output

    model_config = ConfigDict(allow_inf_nan=False)
