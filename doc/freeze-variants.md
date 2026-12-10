# Amplitude, pitch, shimmer and resonator freeze

Each profile holds a different property of the input. All captures use
frame-timed actions, continue across input changes, and survive checkpoints.

- **Amplitude freeze** uses a peak follower's sample-and-hold mode.
  Bind the held level to a gain parameter. The carrier keeps playing at
  the last captured gain while the detector continues tracking for the
  next capture or release.
- **Pitch freeze** uses a pitch tracker in sample-and-hold mode. Route
  its normalized frequency into a filter's cutoff or another frequency
  parameter. A capture holds the last estimate, including the configured
  fallback when the estimator has low confidence.
- **Shimmer freeze** sets `octave_up=true` on a spectral freeze node.
  During the hold, each bin is mapped to twice its original index and
  its phase increment is doubled. Bins mapped above Nyquist are omitted.
  DC stays at DC. The unheld signal uses the normal windowed reconstruction.
  The held effect can feed a reverb or be mixed with latency-aligned dry.
- **Resonator freeze** puts a tuned resonant stage before spectral freeze.
  The mode or bank shapes the excitation before capture. The spectral hold
  sustains that selected ringing spectrum after the excitation ends.
  Releasing restores the current resonator output and lets the pending
  overlap finish.
