# Remaining work

## Per-instrument effects and post-effect taps

1. Attach a prepared effect graph to an individual instrument. Keep
   `pre_effect` connected to its dry signal and expose the processed signal
   through `post_effect`. Preserve the existing mix for instruments without
   an attachment.
2. Check channel layouts and latency alignment when dry and processed
   signals meet. Verify that ending the instrument input lets its effect
   tail drain and that an explicit stop ends playback.
3. Compare NumPy, native offline and native live output across block sizes.
   Restore a checkpoint during a tail and check the remaining audio.
   Include the new paths in the callback allocation audit.

## Additional work beyond the prompt

None.
