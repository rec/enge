# Record and replay gestures

See the [recording guide](../doc/gestures.md) for the implemented
`Recorder` and `Take` workflow. The [regression tests](../test/test_gestures.py)
cover capture, edits, replay and checkpoint recovery.

Hold a chord, open a filter with a pedal and bend the last note as you
release the chord. Record the phrase once. Play it back, replace just the
pedal movement and listen again with the original notes and bend.

[Live MIDI input](../enge/midi.py) assigns the host's frame to the messages
in each drain. [MidiConverter](../enge/performance.py) resolves bindings
and pairs notes. Start recording at the point where the host has merged
those events with its own controls and decided when enge will play them.
This captures the timing the player heard. It cannot recover differences
in arrival time within one drain.

## 1. Capture one take

Keep the device clock, transport, arming and count-in in the host. Give
the recorder the sample rate, the take's origin on the transport and an
ordered stream of accepted events. Keep file writes off the audio thread.

- Save notes and releases with their trigger identities. Preserve the
  distinction between channel pressure and pressure on a particular key.
- Record bound controllers, pitch bend, pedals and host knobs against
  their resolved targets. Keep the scope of each target, including the
  trigger identity for a per-note change.
- Store integer frames relative to the take and an ordinal for events
  sharing a frame. Assign that order once across all sources before
  splitting the take into lanes. Preserve the starting control values.
- Mark a take incomplete if events are lost. Report the first affected
  frame. Keep the usable prefix available for inspection.

Use uFor performance events for the portable take wherever they already
express the action. Keep one ordered performance and expose lanes as
editable views of it. Start with recording from rest. Punching into a
playing phrase needs the earlier events described below.

## 2. Replay exactly

Feed the recorded events through the usual performance path with no
quantisation, smoothing or thinning. Convert frames to destination ticks
exactly. Report an unrepresentable event with its frame and target.
Start with playback at the recording rate.

Split blocks at the required event positions. An event at a block's end
belongs to the next block. Include the next unread event, held notes,
pedals and active control state in [checkpoint recovery](../doc/live.md#resume-at-a-checkpoint).
A seek can replay from the beginning until a suitable checkpoint exists.

## 3. Edit a lane

Keep the original take available. Make each edit produce a new selection
that can be auditioned alongside the original.

| Edit | What happens |
| --- | --- |
| Replace | Substitute the armed lanes and leave all other events in place. |
| Overdub | Merge new events in time order, playing the new take last on ties. Give new notes distinct identities. |
| Punch | Replace only the armed lanes inside a half-open frame range. |
| Loop | Record each pass as a separate take and choose the pass to play. |

Start punching with continuous controls. Replay the original up to the
punch point. At punch-out restore the value the original lane would have
reached there, then resume its events. Test a ramp crossing both edges.
For note edits, keep each trigger, its expression and release together.
Define ownership by the trigger frame so a release just outside the edit
cannot leave a stuck note. Retain pedal state across loop boundaries.

## 4. Turn movements into curves

Make interpolation and smoothing explicit edits. Use held values for
switches and pedals with discrete bindings. Offer linear interpolation
for continuous controls and share curve evaluation with enveLFO.
Simplify a curve only within a chosen maximum error in the target's
units. Preserve endpoints, discontinuities and same-frame ordering.
Check the reconstructed curve over the entire interval.

Use the same target mapping for [controls extracted from audio](../doc/analysis.md#drive-an-instrument-from-a-recording)
and recorded knobs. Preserve gaps in an extracted track until the author
chooses how to fill them. Try both sources with a [scene morph](morphing.md).

## Acceptance tests

Capture a phrase with repeated keys, sustain, pressure and a host knob.
Compare event order and rendered audio with offline replay at several
block sizes. Restore halfway through the bend and compare the remaining
samples. Repeat with a punch ending at a loop boundary. Check that the
untouched lanes are identical, every note releases and a lost input
event is reported even if no further event arrives.
