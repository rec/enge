# Render an arrangement with effects

See [Export an arrangement](../doc/arrangements.md) for the score fields
and rendering calls. The [regression tests](../test/test_arrangement_effects.py)
compare cue exports with full renders and reconstruct the pre-master.

Send the last word of a verse to a delay. Export just the chorus. The
first repeat should land in exactly the same place and at the same level
as it does when you play the whole song. Export the vocal, backing and
delay return separately and you should be able to rebuild the mix.

[Arrangement export](../doc/arrangements.md) already renders public stereo
outputs together and follows gain changes on clips, buses and routes.
[Live playback](../doc/live.md#put-an-effect-on-one-instrument) already
provides instrument effects, automation and taps on either side of an
insert. Bring those facilities together in [the renderer](../enge/render.py).

## 1. Print one instrument through its effects

Start with a vocal and a backing track. Declare the vocal insert and its
named outputs in uFor. Resolve the graph once for each independent
instrument instance. Use the same effect preparation, tap selection and
latency compensation as live playback.

Keep the instrument's source clock separate from the arrangement clock.
Render notes in source order. Place the resulting clips on the arrangement
timeline before processing a shared track insert. Two overlapping clips
feeding one compressor must drive one detector. A repeated clip must
encounter the state left by the previous pass through that insert.

Expose the dry and processed signals separately. Follow the live tap
rules for sampler returns. Align both taps with the backing track, even
when only the dry tap is requested. Keep the existing FLAC workflow and
check unchanged arrangements against their current renders.

## 2. Automate the mix

Add one operation at a time to uFor's arrangement controls. Resolve
targets and validate units, ranges and conflicting writes before rendering.

| Operation | First example |
| --- | --- |
| Pan | Move the backing from left to centre over the verse. |
| Insert parameter | Open the vocal filter over the first bar of the chorus. |
| Send gain | Feed just the last word of each verse to a shared delay. |

Use the existing control clip timing and restore the declared setting
outside the clip. Start with automatable effect parameters. Reject graph
edits presented as parameter changes. Specify a pan law for mono sources
and a separate balance rule for stereo tracks before exposing either.

Start with post-fader sends. Mix all sends to a return before processing
it once. Muting the send stops new input and lets existing repeats decay.
When selecting outputs, follow audio, control and sidechain dependencies
backwards. A kick that ducks the bass still runs during a bass-only export.
Reject routing cycles during preparation.

## 3. Export a cue

Give each cue a unique name and a half-open arrangement frame range.
At 48 kHz a chorus from 10 to 18 seconds covers [480000, 864000).
Every file in that export has 384000 frames. Frame zero in each file
corresponds to arrangement frame 480000.

For an exact excerpt, run from the start of the arrangement and discard
the prefix after latency compensation. Supply any lookahead needed for
the last requested sample. A later optimisation can resume from a complete
checkpoint if the same samples result.

Offer a separate ring-out export. End the musical input at the cue end,
release held notes, freeze mix settings at their last included values and
process a requested number of extra frames on every path. Exclude the
following section. Record the musical end and the common file end
separately. Never trim silence independently on each stem. With lookahead,
the last part of this render can already differ from the exact excerpt
before the cue ends.

## 4. Specify which files sum to the mix

Choose a set of non-overlapping contributions at the input to the master.
Include each route gain, pan and shared return exactly once. Where several
tracks share a nonlinear bus, print that bus as one contribution. Its
individual inputs remain useful for remixing.

Publish a manifest with the sample rate, cue bounds, tail length and one
entry per file giving its relative path, output name, tap or bus, channel
order, first arrangement frame, frame count and role. Identify the
summing set explicitly. Keep alternate taps, the pre-master reference and
the mastered mix outside it. Publish the manifest only after every file
has been written successfully. Use it for [DAW interchange](interchange.md).

## Acceptance tests

- Compare the chorus with the corresponding slice of the full render,
  including a mid-ramp start, a delayed repeat and a lookahead processor.
- Compare a solo bass export with the bass stem from the full job while
  the kick drives its compressor. Repeat with different block sizes.
- Sum the designated stems before encoding and compare with the pre-master
  within floating-point tolerance. Check decoded files separately with
  allowance for quantisation. Include a nonlinear master in the fixture.
- Put a loud note exactly at the cue end. Check that ring-out contains
  the previous note's decay and none of the new attack.
- Reject an unknown cue or missing sidechain before creating output files.
