"""Bounded monophonic pitch tracking for effect control routes."""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

WINDOW = 512
HOP = 64


class PitchTrackerState(BaseModel):
    history: list[float] = Field(default_factory=lambda: [0.0] * WINDOW)
    write: int = Field(default=0, ge=0, lt=WINDOW)
    samples_in_group: int = Field(default=0, ge=0)
    group_value: float = 0.0
    valid_groups: int = Field(default=0, ge=0, le=WINDOW)
    level: float = Field(default=0.0, ge=0, le=1)

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class PitchTrackerSettings(BaseModel, frozen=True):
    group: int
    rate: float
    minimum_hz: float
    maximum_hz: float
    minimum_confidence: float
    minimum_lag: int
    maximum_lag: int


def prepare(
    sample_rate: int, minimum_hz: float, maximum_hz: float, minimum_confidence: float
) -> PitchTrackerSettings:
    group = (sample_rate + 11999) // 12000
    rate = sample_rate / group
    minimum_lag = int(np.floor(rate / maximum_hz))
    maximum_lag = int(np.ceil(rate / minimum_hz))
    if not 3 <= minimum_lag < maximum_lag < WINDOW // 2:
        raise ValueError("Pitch range exceeds the prepared analysis window")
    return PitchTrackerSettings(
        group=group,
        rate=rate,
        minimum_hz=minimum_hz,
        maximum_hz=maximum_hz,
        minimum_confidence=minimum_confidence,
        minimum_lag=minimum_lag,
        maximum_lag=maximum_lag,
    )


def process(
    state: PitchTrackerState, source: float, settings: PitchTrackerSettings, ended: bool
) -> float:
    if ended:
        state.level = 0.0
        return 0.0
    state.group_value += source / settings.group
    state.samples_in_group += 1
    if state.samples_in_group == settings.group:
        state.history[state.write] = state.group_value
        state.write = (state.write + 1) % WINDOW
        state.samples_in_group = 0
        state.group_value = 0.0
        state.valid_groups = min(state.valid_groups + 1, WINDOW)
        if state.valid_groups == WINDOW and state.write % HOP == 0:
            ordered = np.asarray(
                state.history[state.write :] + state.history[: state.write]
            )
            hz, _ = estimate(ordered, settings)
            state.level = (
                0.0
                if hz is None
                else float(
                    np.clip(
                        (hz - settings.minimum_hz)
                        / (settings.maximum_hz - settings.minimum_hz),
                        0.0,
                        1.0,
                    )
                )
            )
    return state.level


def estimate(
    window: np.ndarray, settings: PitchTrackerSettings
) -> tuple[float | None, float]:
    """Return Hz and periodicity for WINDOW samples at the grouped rate."""
    if window.shape != (WINDOW,) or not np.isfinite(window).all():
        raise ValueError("Expected one finite pitch window")
    peak = float(np.max(np.abs(window)))
    if peak < 1e-9:
        return None, 0.0
    window = window / peak
    maximum = settings.maximum_lag + 1
    frame_count = WINDOW - maximum
    origin = window[:frame_count]
    normalized = [1.0]
    cumulative = 0.0
    for lag in range(1, maximum + 1):
        diff = origin - window[lag : lag + frame_count]
        distance = float(np.dot(diff, diff))
        cumulative += distance
        normalized.append(distance * lag / cumulative if cumulative > 0 else 1.0)
    confidence = 0.0
    for lag in range(settings.minimum_lag, settings.maximum_lag + 1):
        before, value, after = normalized[lag - 1 : lag + 2]
        confidence = max(confidence, 1.0 - value)
        if 1.0 - value >= settings.minimum_confidence and before > value <= after:
            offset = 0.5 * (before - after) / (before - 2 * value + after)
            hz = settings.rate / (lag + offset)
            return float(hz), float(1.0 - value)
    return None, float(confidence)
