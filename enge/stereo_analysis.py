"""Bounded stereo metering and phase-scope points for host audio."""

import numpy as np
from pydantic import BaseModel


class StereoAnalysis(BaseModel, frozen=True):
    """Uncentered phase correlation, linked peak and stereo scope points."""

    correlation: float | None
    linked_peak: float
    phase_points: list[list[float]]


def analyze_stereo(samples: np.ndarray) -> StereoAnalysis:
    """Measure the last 1,024 stereo frames with up to 128 scope points."""
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError("Stereo analysis requires left and right channels")
    window = np.asarray(samples[-1024:], dtype=np.float64)
    if not np.all(np.isfinite(window)):
        raise ValueError("Stereo analysis requires finite audio")
    peaks = np.max(np.abs(window), axis=0, initial=0.0)
    correlation = None
    if np.all(peaks > 0):
        left, right = (window / peaks).T
        correlation = float(
            np.clip(
                np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)),
                -1.0,
                1.0,
            )
        )
    points = window
    if len(points) > 128:
        indices = np.linspace(0, len(points) - 1, 128, dtype=np.intp)
        points = points[indices]
    return StereoAnalysis(
        correlation=correlation,
        linked_peak=float(np.max(peaks)),
        phase_points=points.tolist(),
    )
