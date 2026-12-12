# Record and replay gestures

Record a phrase once and try a different pedal movement over the same
notes. A `Take` keeps the notes, releases, pressure and control changes
in one ordered list of uFor performance events. You can save the take
as JSON, edit a single lane and play either version.

## Record on the host clock

Start from rest. Give the recorder the audio rate and the transport frame
where the take begins. This 48 kHz example starts two seconds into a song.
The host supplies an initial expression value before the first note.

```pycon
>>> from enge.gestures import Lane, Recorder, Take
>>> from ufor.events import ControlChange, Trigger, Release
>>> def expression(frame, value):
...     return ControlChange(tick=frame, ordinal=0, part="main",
...                          scope="part", control="expression", value=value)
>>> recorder = Recorder(48000, origin=96000)
>>> recorder.record([
...     expression(96000, 0.5),
...     Trigger(tick=96000, ordinal=1, part="main", trigger_id="a",
...             key=69, pitch_hz=440),
...     expression(120000, 1),
...     Release(tick=132000, ordinal=0, part="main", trigger_id="a"),
... ])
>>> take = recorder.finish(144000)
>>> take.frames
48000
>>> [(e.tick, e.ordinal, e.kind) for e in take.events]
[(0, 0, 'control_change'), (0, 1, 'trigger'), (24000, 2, 'control_change'), (36000, 3, 'release')]

```

Pass successive batches in playback order. Calls at the same frame
append to that frame. The recorder assigns consecutive ordinals across
all sources. The end frame is exclusive. Keep transport, count-in and
file writes in the host. Record on a control thread where Python can
allocate memory.

For a [live MIDI input](../enge/midi.py), call
`parts = recorder.drain(source, frame=frame)` in place of
`source.drain(frame=frame)`. It records the bound events and returns the
usual batches by part. All messages in a drain share the host frame.
If the host merges several sources or filters events before playback,
pass the final accepted events to `record` instead. Record each event once.

A failed drain stops capture and raises the input error. If the host
detects a loss elsewhere, call `recorder.report_loss(frame)` immediately.
Finish the take to inspect its prefix. A non-null `loss_frame` gives the
first reported loss relative to the take. Check it before playback,
especially if a key was down. Editing an incomplete take is disabled.

## Save and play

```pycon
>>> saved = take.model_dump_json()
>>> replay = Take.model_validate_json(saved)
>>> replay.loss_frame is None
True
>>> from enge import synth
>>> from enge.presets import Patch
>>> score, _ = Patch(engine="synth").prepare_score(replay.sample_rate)
>>> trace = synth.prepare_trace(score, replay.events, seed=10)
>>> player = synth.OfflineSynth(synth.prepare(score), "native")
>>> audio = player.advance(list(trace.actions), 0, replay.frames)
>>> audio.shape
(48000, 2)

```

Keep the original score, sample rate, seed and any tempo map with the
session. The take contains the performance. To save it on disk, use
`path.write_text(saved)` and `Take.model_validate_json(path.read_text())`
with a `pathlib.Path`.

Use `take.block(start, end)` to read events in a half-open interval.
Ticks stay relative to the take. An event at the end belongs to the next
block. For a different event clock, `take.at_rate(ticks_per_second)`
requires every event to land exactly on a tick.

Prepare the whole trace before splitting its actions into playback
blocks. To resume, restore the [engine checkpoint](live.md#resume-at-a-checkpoint)
and supply actions from that frame, including events on the boundary.
The frame also identifies the next block of recorded controls. Without
a checkpoint, replay the prefix to rebuild voice and pedal state.

## Punch a control lane

Use another take at the same rate. The edit aligns frame zero of both
takes, even when they were recorded on different passes. Replace just
the middle half of the phrase. At punch-out the original expression
returns to 1.

```pycon
>>> lane = Lane(part="main", control="expression")
>>> second = Recorder(48000)
>>> second.record([expression(0, 0.25), expression(18000, 0.75)])
>>> alternate = second.finish(48000)
>>> edited = take.edit(alternate, lanes=[lane], start=12000, end=36000)
>>> [(e.tick, e.value) for e in edited.lane(lane)]
[(0, 0.5), (12000, 0.25), (18000, 0.75), (36000, 1.0)]

```

Record starting values so the editor can restore held controls at both
boundaries. Omit the bounds for a whole-lane replacement. Set
`overdub=True` to keep both performances, with new events last on ties.
Omit `part` for an instrument control. Supply both `part` and
`trigger_id` for a per-note control.

Use `note_parts=["main"]` to edit notes. The attack determines which
notes belong to the punch. Their releases and trigger controls follow
them across its edges. Record through the releases and allow room for
them in the destination. Use distinct trigger IDs within each part.
The editor renames colliding notes on overdub. Key pressure belongs to
a key in a part and follows the edit interval.

For loop recording, keep counting frames across wraps. Call
`passes = take.passes(48000)` to get one take per second. Select a pass
by index. Each inherits held controls, including pedals. A pass can
extend beyond the loop to keep a late release. The last pass can be short.

## Shape continuous controls

Replay holds each value until the next event. Leave switches and sustain
pedals that way. To print a continuous movement, choose the spacing in
frames. At 48 kHz, 48 frames gives one update per millisecond.

```pycon
>>> ramp = take.curve(lane, step_frames=48)
>>> ramp.lane(lane)[250].value
0.75

```

For a dense recording, `simplify(take.lane(lane), tolerance=0.01)`
from `enge.gestures` returns the retained linear knots. The tolerance
bounds the error in normalised control units before sampling or smoothing.
Pass the same tolerance to `curve` to simplify before printing. Choose
the spacing to fit the instrument's event capacity. For rate limiting,
pass a uFor `Slew` as `slew=` with rise and fall in control units per second.

You can also record [controls extracted from audio](analysis.md#drive-an-instrument-from-a-recording).
Choose a gap value when mapping the track and align its frames with the
recorder's origin. For a [scene morph](morphing.md), pass
`record_positions(morph, take.events)` to the scene player and keep
those axis changes separate from the instrument's note trace.
