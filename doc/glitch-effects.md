# Buffer repeat, dropouts, and slice rearrangement

Use the stutter mode of [CapturedBuffer](captured-buffer.md) to repeat
recent audio with its fixed 64-frame seam. Capture and release actions
define when the repeats appear on the prepared graph's frame clock.

To reorder slices, capture a fixed window in scrub mode. For a window of
N samples, position at sample k is `k / (N - 1)`. To play L samples
starting at k, set the start position with an immediate action, then
submit a higher-ordinal action on that frame to reach the last sample
in `L - 1` frames. Use an immediate position action alone for a
single-sample slice. Change the start positions to choose the order.
The host can schedule those events on its frame or converted beat grid.

For exact scheduled dropouts, use a linear Crossfader with the effect
output on its first port and a zero matrix on its second. Set position
to 1 at the drop and back to 0 at the resume. The captured reader and
its position ramp continue through the silent interval.

The captured window, running position and pending capture and release
commands are retained when resuming from a checkpoint. Bound every
source index to the captured window. Place explicit fades around
position changes when the slices should join smoothly.
