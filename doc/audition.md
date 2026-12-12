# Compare two recordings

Use aligned 48 kHz arrays with the same shape. Choose a loop and send the
returned blocks to your player. Advance the offset by the number of frames
played, even when switching cues. The offset wraps automatically.

```pycon
>>> import numpy as np
>>> from enge.audition import Audition
>>> original = np.random.default_rng(42).normal(0, 0.02, (48000, 2))
>>> repaired = original.copy()
>>> repaired[12000] = (original[11999] + original[12001]) / 2
>>> loop = Audition(original, repaired, start_frame=11000, stop_frame=16000)
>>> first = loop.read("original", 0, 512)
>>> second = loop.read("repaired", 512, 512)
>>> removed = loop.read("difference", 0, 5000)

```

The difference is the original minus the repair, at the original levels.

## Blind listening

Keep the key with the operator. Give the player only the trial objects.
Each trial randomly assigns the recordings to A and B. X repeats one of
them. The louder loop is attenuated to match the quieter loop's RMS across
all channels. Avoid silent loops.

```pycon
>>> trials, key = loop.abx(12)
>>> a = trials[0].read("A", 0, 512)
>>> b = trials[0].read("B", 0, 512)
>>> x = trials[0].read("X", 0, 512)

```

Collect one `"A"` or `"B"` response per trial in order.
`key.export(path, responses)` writes a new JSON file and returns the
number correct. To repeat the order, pass `seed=key.seed` to `abx`.

## Compare independent recorders

Choose a mono channel from each take. Measure only passages with shared
sound. A positive delay means the second take arrives later.

```pycon
>>> from enge.alignment import track_alignment
>>> left = original[:, 0]
>>> other = np.roll(left, 7) * -0.5
>>> track = track_alignment(left, other, intervals=[(0, 16000), (20000, 48000)])
>>> track.windows[0].match.delay_frames
7.0
>>> clock = track.fit()
>>> aligned = clock.align(other)
>>> difference = left - aligned

```

Plot each window's start against its match's `delay_seconds`. Missing
matches indicate silence or uncertain timing. If the delay jumps, check
for missing audio and fit each side separately. The fit requires three
matches of consistent polarity within a quarter frame of a straight line.

Keep the originals for intentional room delay. Pass `timing_only=True` to
preserve level and polarity when correcting timing. Save
`clock.model_dump_json()` to trace reference frame **n** to frame
`offset + n * rate_ratio` in the second take.
