# Export an arrangement

Choose the arrangement's library selector and the name of its stereo
output. This example exports the second minute of a 48 kHz arrangement
with synth parts.

```python
from pathlib import Path
from enge.render import render_arrangement

render_arrangement(
    Path("library.toml"), "music:/song.toml", "stereo",
    Path("excerpt.flac"), start=60 * 48000, end=120 * 48000,
)
```

The first frame is included and the end frame is excluded. Notes already
sounding at the start keep their place. Omit both bounds for a whole song
with a declared end. Install `flac` before exporting.

## Include samples

Pass `load_samples=` with a function that accepts the owning score's library
identity and the resolved sampler score. Resolve asset paths relative to
that owner, verify the file hashes and return [decoded arrays by asset
name](first-note.md).

## Check the score

Use stored sequences, one audio sample rate and static track and bus gains.
Event times must fall exactly on the target instrument's clock. For Yamaha
parts, choose `backend="numpy"`.

Flatten nested arrangements first. External events, automation, parameter
overrides and output normalization are unsupported. Avoid sampler parts
that require a host tempo map or random or shuffled takes. Leave headroom
when mixing tracks and allow temporary disk space for the source audio.
