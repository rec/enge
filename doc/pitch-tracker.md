# Pitch tracking for effect controls

Connect a mono audio port to `PitchTracker` and bind its level through a
`FollowerBinding`. The output is a ratio. Zero represents the lower end of
the configured frequency range, and one represents the upper end. A route
can map that ratio back into hertz for a filter cutoff or use it to shape a
different audio parameter.

The tracker averages consecutive input frames in groups of
`ceil(sample_rate / 12000)`. It compares overlapping periods across the last
512 averages every 64 groups. It uses the earliest local minimum in the
normalized squared difference whose confidence, one minus that difference,
meets the authored threshold. A three-point quadratic fit refines the
period. The defaults are 55–1,800 Hz and a confidence threshold of 0.85.

The tracker outputs zero before it has a full analysis window, for weak or
unvoiced signals, and once its input ends. A route can map this value to the
desired fallback. It adds zero frames of graph latency. At 48 kHz it first
analyzes after 2,048 input frames and then updates every 256 frames.

Enable `sample_and_hold` to capture the tracker output at a specified
frame and retain it across detector changes. A filter driven by this held
frequency is the pitch-freeze profile. Release restores current tracking.
Checkpoints preserve the history, partial group and held value.
