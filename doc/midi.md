# Render a MIDI file

For a ready-made example, run this from the enge checkout with `flac` on
your PATH. It writes `bwv-578.flac` in the current folder.

```sh
uv run --no-sync python scripts/bach.py
```

## Use your own score library

Suppose your uFor library is named `music`. Its `keys.toml` binding sends
MIDI to a part named `keys` played by the stereo synth in `piano.toml`.
Replace these selectors and the part name with yours.

```python
from pathlib import Path
from enge.midi import read_midi
from enge.performance import MidiConverter
from enge.render import render_midi
from enge.score_library import materialize_instrument, prepare_library

library = prepare_library(Path("library.toml"))
keys = MidiConverter.from_library(
    source="file", library=library, selector="music:/keys.toml"
)
song = read_midi(Path("song.mid"), converters=[keys])
piano = materialize_instrument(library, "music:/piano.toml")
render_midi(song, {"keys": (piano, {})}, Path("song.flac"))
```

Supply one instrument per **part name**, even when a part receives several
channels. Use a distinct source name for each converter. For a sampler,
replace the empty dictionary with [decoded assets](first-note.md).

Use a synchronous PPQN file (type 0 or 1). The default output rate is
48 kHz. Match the instrument rate and use channels `left` and `right`.
If a release is cut short, increase `tail_frames` from the default quarter
second. At 48 kHz, `tail_frames=96000` allows two seconds.

Call `keys.restart()` before reading another file, even after a failed read.
