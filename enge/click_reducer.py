"""NumPy reference for a bounded isolated-click reducer."""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class ClickReducerState(BaseModel):
    previous: list[float]
    center: list[float]
    available: int = Field(default=0, ge=0, le=2)

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def process(
    state: ClickReducerState, source: np.ndarray, threshold: float, ended: bool
) -> tuple[np.ndarray, np.ndarray, bool]:
    dry = wet = np.asarray(state.center)
    if state.available == 2 and not ended:
        previous = np.asarray(state.previous)
        above = (dry - previous > threshold) & (dry - source > threshold)
        below = (previous - dry > threshold) & (source - dry > threshold)
        agree = np.abs(previous - source) <= threshold / 4
        wet = np.where((above | below) & agree, previous / 2 + source / 2, dry)
    drained = ended and state.available == 0
    state.previous = state.center
    state.center = source.tolist()
    state.available = 0 if ended else min(state.available + 1, 2)
    return dry, wet, drained
