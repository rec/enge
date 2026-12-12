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
with a declared end. Install `flac` for FLAC export.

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

## Print a chorus

Give the arrangement a named cue. At 48 kHz this one covers seconds
10 through 18. Put the table in the arrangement score.

```toml
[[body.cues]]
name = "chorus"
start = 480000
end = 864000
```

For a song with public outputs for two contributions, their shared return
and both mixes, render the five files in one job.

```python
from pathlib import Path
from enge.render import StemManifest, render_stems

outputs = ["vocal", "backing", "echo", "pre", "mastered"]
manifest = Path("chorus.json")
reports = render_stems(
    Path("library.toml"), "music:/song.toml",
    {n: Path(f"{n}.flac") for n in outputs},
    cue="chorus", manifest=manifest,
)
delivery = StemManifest.model_validate_json(manifest.read_text())
print(delivery.summing_set)
```

Each file starts at arrangement frame 480000 and contains 384000 frames.
An exact excerpt includes the preceding verse's delay repeats and the
lookahead needed at the end. Use either a cue or frame bounds.

To let the chorus ring out, add `tail_frames=96000`. This releases held
notes at the cut, holds the last mix settings and adds two seconds to
every file. The next section cannot trigger new notes. A lookahead
processor can therefore change the sound just before the cut.

## Export to a DAW

Use the same chorus and five outputs to write a folder of stereo 24-bit
Broadcast WAV files. Set the song's origin to one hour on a 48 kHz DAW
timeline and include two seconds of decay.

```python
from pathlib import Path
from enge.interchange import render_bwf

session = render_bwf(
    Path("library.toml"), "music:/song.toml", Path("chorus"),
    ["vocal", "backing", "echo", "pre", "mastered"],
    cue="chorus", origin=3600 * 48000, tail_frames=96000,
)
print(session.time_reference, session.summing_set)
```

Choose a new folder. Import the files at their recorded time references.
All five should start at 01:00:10 and last ten seconds, including the
tail. If the DAW ignores the time reference, place each item at
`session.start` frames from the song's origin. The origin defaults to
zero. Play the files in `session.summing_set` at unity and mute the
two references. Omit `tail_frames` for the exact eight-second excerpt.

Move the folder as a unit. Its `manifest.json` contains the renderer's
output names, routes, roles, relative paths and complete cue ranges,
plus the project origin, file time reference and peaks before quantisation.
Only cue starts in the musical interval become WAV markers. A cue at
second 12 appears two seconds into the file. The next verse's markers
stay out of the tail. The broadcast description is limited to 256 ASCII
bytes. Use the manifest for the original spelling of long or non-ASCII names.

If you already have rendered blocks and their `StemManifest`, pass both
to `write_bwf`. Each block maps every output name to a floating-point
array with one row per frame and columns for left and right. Supply the
entire declared interval, including any tail. The writer chooses fresh
filenames from the output names and leaves the original paths alone.

```python
from enge.interchange import write_bwf

write_bwf(blocks, Path("chorus-copy"), delivery, origin=3600 * 48000)
```

If a peak exceeds full scale or a file exceeds the RIFF size limit,
the export fails before publishing the folder. Reduce the gain before
export or choose a shorter range. See the
[REAPER round-trip check](../plan/interchange.md#4-verify-the-exchange).

## Route tracks and returns

Attach a uFor `effects` graph to a track. Give it instrument scope, the
track name as owner and a stereo main input. Overlapping clips share
that insert. A `pre_effect` tap gives the direct signal without sampler
returns. The default `post_effect` tap includes returns, processing and
stereo balance. An `InstrumentStream` sidechain can select either tap on
another track or bus. Its source runs even when you omit its output.

Route each track to a bus for the main mix. For a shared delay, add
another route from each participating track to a bus with
`is_return = true` and a wet delay graph. Use instrument scope with
the bus name as owner. Route the return to the main mix once.

Set `body.master` to the final bus name. An insert there uses master
scope and omits the owner. For a bus called `main`, bind the pre-master
output to `{ bus = "main", tap = "pre_effect" }` and the mastered output
to `{ bus = "main" }`. Both include delay compensation.

Give each route into the master a unique name. For example, to print
the vocal after its route gain, name the route `vocal-out` and bind the
vocal output to `{ bus = "main", route = "vocal-out" }`. Leave output
gains at unity. The manifest lists one such output per incoming route
in `summing_set`. If any are missing, the list is empty. Sum these files
to reconstruct the pre-master within PCM rounding error. A nonlinear
group counts as one contribution. Keep its input tracks for remixing.

The optional JSON manifest records relative paths, roles, channels,
frame ranges and the musical end. It is published after all FLAC files.

## Automate the mix

Place uFor gain scores in `control_clips` at the audio sample rate.
Target a clip, bus or route. For a track fader, target its route to a bus.
The declared gain applies outside the control clip. An excerpt that starts
mid-ramp picks up the gain at that frame.

Automate a send with the gain of its route to the return. For stereo
balance, use quantity `pan`, unit `normalized` and target
`{ kind = "pan", name = "vocal" }`. At zero both channels pass unchanged.
Moving towards −1 attenuates the right channel linearly. Moving towards
1 attenuates the left. Convert mono sources to stereo in the instrument
with equal-power channel gains before applying stereo balance.

For an insert, use quantity `effect` with the processor parameter's unit.
For example, use `db` with target
`{ kind = "effect", name = "vocal", processor = "trim", parameter = "gain_db" }`.
Use part scope and one lane per target. The declared value resumes
when the control clip ends. See the [complete test score](../test/test_arrangement_effects.py).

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
