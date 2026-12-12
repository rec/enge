# Review a long recording

Pass consecutive 48 kHz floating-point blocks with one column per channel.
Choose a new directory. Allow about 800 MB per hour of stereo plus the
candidate log. The recording is read once.

```pycon
>>> from pathlib import Path
>>> from tempfile import TemporaryDirectory
>>> import numpy as np
>>> from enge.review import index_recording, read_candidates, export_review
>>> session = TemporaryDirectory()
>>> folder = Path(session.name) / "take"
>>> audio = np.random.default_rng(42).normal(0, 0.1, (48000, 2))
>>> audio[3000:3010, 0] = 0
>>> index = index_recording(folder, np.array_split(audio, 5))
>>> tiles = index.read(folder, index.widths[0], 0, 48000)
>>> low, high = tiles[:, 0, 0], tiles[:, 0, 1]
>>> spectrum = tiles[:, 0, 2:]

```

Choose a larger width for a longer view. Each row covers a time interval
aligned to a multiple of that width. The first two columns per channel
show the waveform range. The rest show peak spectral magnitudes from
0 to 24 kHz in 46.875 Hz steps. Reopen with
`ReviewIndex.model_validate_json((folder / "index.json").read_text())`
from `enge.review`.

## Review before repairing

The log flags possible clipping, dropouts, abrupt spectral changes and
exact repeats of non-silent 1,024-frame windows on the same grid in the
previous minute. A flag alone cannot establish that a recording was edited.
Listen around each span and check repeats against `previous_start`.

```pycon
>>> candidates = read_candidates(folder / "candidates.jsonl")
>>> gap = next(candidates)
>>> gap.span.start, gap.span.stop
(3000, 3010)
>>> decision = gap.model_copy(update={"rejected": True, "note": "Intentional mute"})
>>> export_review(folder / "decisions.jsonl", [decision])

```

Pass accepted dropout and clipping spans to [repair](restoration.md).
Frames start at zero and the stop frame is excluded.
