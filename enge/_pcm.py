"""Interleaved stereo PCM for offline exports."""

from typing import IO

import numpy as np


def write_pcm24(stream: IO[bytes], name: str, block: np.ndarray) -> float:
    """Write signed little-endian samples and return the unquantised peak."""
    if block.ndim != 2 or block.shape[1] != 2:
        raise ValueError("PCM input must be finite stereo audio")
    peak = 0.0
    for start in range(0, len(block), 16384):
        chunk = block[start : start + 16384].astype(np.float64, copy=False)
        level = float(np.max(np.abs(chunk)))
        if not np.isfinite(level):
            raise ValueError("PCM input must be finite stereo audio")
        peak = max(peak, level)
        if level > 1:
            raise ValueError(f"Audio exceeds PCM headroom: peak {level} in {name}")
        scaled = np.rint(chunk * (2**23 - 1))
        pcm = scaled.astype("<i4", order="C")
        stream.write(pcm.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
    return peak
