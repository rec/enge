# Play your first note

Source builds need Python 3.13 or later, Rust 1.87 or later, CMake 3.22 or
later and a C++20 compiler. On Linux, install the ALSA development headers
and pkg-config first.

From the enge checkout, install the dependencies and start Python.

```sh
uv sync --frozen --no-editable
uv run --no-sync python -I
```

## Make a one-second sound

The sample preset includes its own audio. Trigger A4 at frame zero and release
it halfway through the second. Use the same trigger ID for both events.

```pycon
>>> from enge import sample_instrument
>>> from enge.presets import Patch
>>> from ufor.events import Release, Trigger
>>> score, audio = Patch(engine="sample").prepare_score(48000)
>>> instrument = sample_instrument.prepare(score, audio)
>>> events = [
...     Trigger(tick=0, ordinal=0, part="main", trigger_id="a", key=69, pitch_hz=440),
...     Release(tick=24000, ordinal=1, part="main", trigger_id="a"),
... ]
>>> trace = sample_instrument.prepare_trace(instrument, events, seed=0)
>>> player = sample_instrument.OfflineSampler(instrument)
>>> sound = player.advance(list(trace.actions), 0, 48000)
>>> sound.shape
(48000, 2)

```

Each row is one frame. The columns are left and right. To use your own
sampler score, supply a dictionary of decoded float64 arrays keyed by
asset name. Match each asset's declared frame count and channel order.
Keep mono samples two-dimensional, with shape `(frames, 1)`.

## Save the result

Install the `flac` command and put it on your PATH. Array rendering works
without it. The following example writes a 24-bit file in the current folder.

```python
from pathlib import Path
from enge.render import write_flac

write_flac([sound], Path("note.flac"))
```

If the peak exceeds 1, lower the instrument gain and render again. Export
leaves any existing destination intact on failure.
