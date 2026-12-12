# Take an arrangement into a DAW

Export the chorus, import the files into an empty REAPER project and
place them at their recorded positions. The vocal, backing and delay
return should line up with the full song. Leave all three faders at
unity and compare their sum with the pre-master reference.

Start with aligned Broadcast WAV files. The first round trip should
establish where the audio goes, which files belong in the mix and
whether the samples survive export and import.

[Export to a DAW](../doc/arrangements.md#export-to-a-daw) describes the
implemented workflow. `render_bwf` uses the renderer's cue ranges,
tails, output roles and summing set. `write_bwf` accepts rendered
blocks with their stem manifest. The [file tests](../test/test_interchange.py)
and [arrangement comparison](../test/test_render.py) cover the automated
checks below. The REAPER round trip remains a manual qualification.

## 1. Use one render for every destination

Keep [FLAC export](../doc/arrangements.md) working. Feed the WAV writer
from the same compensated blocks and use the same output descriptions
as the [arrangement renderer](arrangement-renderer.md). Start with a
stereo pair per file, one sample rate for the job and 24-bit PCM.
Report clipping before publication. Keep the gain relationship between
files intact.

Use the renderer's manifest for track names, channel order, output roles
and cue ranges. Retain the original names even when filenames must be
shortened or made safe on another platform. Resolve collisions before
writing. Include only relative paths so the folder can move as a unit.

## 2. Establish the time origin

Use integer sample frames throughout. Set the project origin explicitly,
defaulting to zero. Write the Broadcast WAV time reference for the first
sample in each file as the origin plus its arrangement start frame.
Reject a result outside the representable range. Keep compensated
processor latency out of that calculation.

For a 48 kHz session with a one-hour origin, export the chorus from
10 to 18 seconds with two seconds of ring-out.

| Quantity | Frames |
| --- | ---: |
| Project origin | 172800000 |
| Chorus start in the arrangement | 480000 |
| File time reference | 173280000 |
| Musical end relative to the file | 384000 |
| File length including ring-out | 480000 |

A DAW session with the same origin should place the file ten seconds
into the project. Provide the placement in frames in the manifest for
hosts that ignore embedded timing. A silent lead-in belongs to the file.

## 3. Carry labels with the audio

Write named cue points at file-relative sample offsets. For example, a
marker at arrangement second 12 lands at frame 96000 in the chorus file.
Use the WAV cue and associated label chunks for these points. Preserve
complete named ranges in the manifest, including ranges that cross the
file boundaries.

Include a marker on the first frame and exclude one at the exclusive
end. Keep the musical end distinct from the tail cutoff. A ring-out
must not acquire the next verse's markers. Include the track name and
role in the file description and identify left and right consistently.

## 4. Verify the exchange

First check the files independently of a DAW. Read back the audio and
metadata, compare the time references and cue offsets with the table
and check the decoded samples against the quantised render. Include a
time reference exceeding 32 bits and distinct left and right impulses.
Reject an oversized file before writing if the writer cannot represent
its length.

Then qualify the workflow in REAPER.

1. Import a full-song reference and the chorus stems in a project with
   the same rate and origin. Place each item by its source time reference.
   Record the imported start frames and which labels appear.
2. Disable automatic fades and any gain or pan changes. Check the first
   transient and the delay repeat against the full song using an exact
   excerpt. Compare the entire ring-out export with its own reference
   because lookahead can affect the end of the phrase.
3. Sum only the contributions listed in the manifest. Invert the
   pre-master reference and measure the residual against the expected
   PCM rounding error. Keep dry alternates and the mastered mix muted.
4. Export one unchanged track over its original bounds without dither
   or resampling. Read it back and report sample differences, placement
   changes and any metadata lost by the host separately.

Record the DAW version and import settings with the result. Keep this
manual check separate from automated file tests. If editors need to
move the underlying clips, follow up with an OpenTimelineIO cut list
covering source offsets, trims and placement. Keep processed audio
available for edits that depend on enge effects.
