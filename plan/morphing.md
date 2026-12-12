# Morph between scenes

See [Morph between scenes](../doc/morphing.md) for the working pedal,
XY pad and wet returns. Authored pedal curves and whole-instrument changes
remain deferred.

Hold a key on the [noise instrument](../conformance/noise-instrument.json).
Move a pedal to open the filter and reduce the level as the sound gets
brighter. Stop halfway, play another note and move back. Both notes
should follow the pedal without restarting their envelopes.

## 1. Connect two scenes to one control

Start with two settings of the same instrument. Let the player choose
which controls to capture in scene A and scene B. Leave tuning, routing
and any other unselected settings under their usual controls.

Store the selected targets, endpoint values and interpolation rules in
uFor. Resolve each target by owner, scope and name during preparation.
Require both scenes to cover the same selected targets. Report missing
targets, incompatible units and conflicting writers before playback.

Use one instrument control in the range 0 to 1. At zero apply A exactly
and at one apply B exactly. Evaluate each intermediate value from the
two saved endpoints so that reversing the pedal introduces no drift.
Start with the noise instrument's `color` control and an
[insert gain](../doc/live.md#put-an-effect-on-one-instrument). The example
declares `color` per trigger. Send its value to each active trigger and
apply the gain once to the whole instrument.

## 2. Choose how each parameter moves

Interpolate in the units of the destination. A filter controlled through
a normalised knob follows that knob's mapping. Apply the frequency rule
only when the target itself is a frequency.

| Target | Scene A | Midpoint | Scene B | Rule |
| --- | --- | --- | --- | --- |
| Gain | −12 dB | −6 dB | 0 dB | Linear in dB |
| Pitch offset | 0 cents | 600 cents | 1200 cents | Linear in cents |
| Filter cutoff | 200 Hz | 800 Hz | 3200 Hz | Logarithmic in Hz |
| Mono pan | Left | Centre | Right | Equal power |
| Normalised control | 0 | 0.5 | 1 | Linear |

Require positive endpoints for logarithmic interpolation. Treat mute as
a separate fade to silence. Leave switches and processor choices out of
the first version. Add an authored response curve on the pedal later,
before calculating the individual parameter values.

## 3. Play and record the movement

Let a pedal, an enveLFO envelope or LFO, or a [recorded gesture](gestures.md)
supply the same position. Record the position once so changing either
scene also changes the replay. Offer a separate operation to print the
resulting parameter lanes for detailed editing.

Apply all changes for one position at the same audible frame. A new
voice starts at the current position. Existing voices retain oscillator
phase, envelope progress and release state. Keep modulation such as
vibrato running on top of the interpolated base pitch. Reject a second
absolute assignment to that pitch for the same interval.

## 4. Move between different effects

Start with a delay and a reverb on parallel wet returns. Prepare both
graphs before playback, compensate for their different latencies and
keep a single dry path. Crossfade the sends so a repeat already in the
delay can still be heard after the pedal reaches the reverb end.

For a one-way change, stop feeding the outgoing graph and render its
[tail](../doc/effects.md#keep-the-tail) to the agreed cutoff. For a
reversible pedal, keep both graphs alive so reversing direction during
the decay picks up the existing state. Budget for both processors.
Defer arbitrary whole-instrument changes until note ownership across
the transition is defined.

## Acceptance tests

- Compare both endpoints with direct settings from the same initial
  state. Check the midpoint values above and sweep repeatedly in both
  directions. Verify that controls outside the scenes never change.
- Replay a pedal sweep at different block sizes. Restore halfway through
  the sweep and compare the remaining audio, including a released note.
- Send one impulse into the delay, switch to reverb and reverse during
  the first repeat. Check the repeat timing and that the dry impulse
  occurs once at the expected level.
- Once two scenes work, try four corners on an XY pad. Interpolate each
  axis in the target's units and require every edge to reproduce the
  corresponding two-scene morph.
