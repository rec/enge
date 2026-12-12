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

## Export synchronized stems

Map the arrangement's public stereo outputs to distinct files.

```python
from pathlib import Path
from enge.render import render_stems

reports = render_stems(
    Path("library.toml"), "music:/song.toml",
    {"band": Path("band.flac"), "vocal": Path("vocal.flac"),
     "stereo": Path("mix.flac")},
)
```

Use the same sample rate and channel order for all outputs. If the outputs
end at different frames, pass an explicit `end` within every output.
Each report gives the file's peak and the whole job's note count and time.
All encoders finish before files are published. Each file is replaced
individually.

Track outputs omit downstream route and bus gains. To make stems sum to
the mix, include those gains in the exported signal paths.

## Automate gain

Place uFor gain scores in `control_clips` at the audio sample rate.
Target a clip, bus or route. For a track fader, target its route to a bus.
The declared gain applies outside the control clip. An excerpt that starts
mid-ramp picks up the gain at that frame.

## Include samples

Pass `load_samples=` with a function that accepts the owning score's library
identity and the resolved sampler score. Resolve asset paths relative to
that owner, verify the file hashes and return [decoded arrays by asset
name](first-note.md).

## Check the score

Use stored sequences and one audio sample rate.
Event times must fall exactly on the target instrument's clock. For Yamaha
parts, choose `backend="numpy"`.

Flatten nested arrangements first. External events, instrument parameter
automation, parameter overrides and output normalization are unsupported.
Avoid sampler parts that require a host tempo map or random or shuffled takes.
Leave headroom when mixing tracks and allow temporary disk space for the
source audio.
