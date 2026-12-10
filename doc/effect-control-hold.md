# Sample and hold for effect controls

An enveLFO Patch can supply a held control value to an audio effect.
Connect a generator to a Patch `latch`, expose the latch as a named Patch
output, and route that output to the effect parameter. A repeating LFO
marker can trigger the latch's `capture` input.

The latch samples on activation and again on the delivery frame of each
capture. An authored delay moves the capture even if the source changes
after the marker. In the gain profile, a unipolar held value maps linearly
to −12 dB through 0 dB. A checkpoint retains both the captured value and
any capture awaiting delivery. For random held controls, the Patch
`sample_hold` generator draws on the `sample` action instead.

## Capturing an audio detector

Set `sample_and_hold=true` on a `Follower` and route its named level
through the existing follower binding. Issue `CaptureAction` at each
sample clock tick and `CaptureReleaseAction` when live tracking should
resume. The follower sees the aligned audio sample at that frame. If
capture and release share a frame, their ordinals determine the final
operation.

The detector continues tracking independently of the held value. Ending the
detector input does not clear a hold. Once the detector decays, the held
level remains available to downstream processors without extending their
tails. Checkpoints retain the decaying detector level, the captured value,
and any capture still moving through upstream alignment.
