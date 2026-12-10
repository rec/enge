# Stereo metering and phase scope

Call `enge.stereo_analysis.analyze_stereo` with the left and right audio frames
the host receives. The function measures up to the last 1,024 frames. To keep
the observation window fixed across short callback blocks, supply the recent
1,024 frames from host-owned history.

Correlation is the dot product divided by the product of the channel norms.
It is +1 for proportional signals with the same polarity, −1 for reversed
polarity, zero for orthogonal signals, and undefined when either channel is
silent. DC contributes to this uncentered measurement. The stereo-linked peak
is the greatest absolute sample value on either channel in the same window,
matching the channel-link rule of the peak detector.

The scope reports at most 128 uniformly spaced left/right sample pairs in
chronological order. Plot left horizontally and right vertically. The first
and last points correspond to the ends of the observation window. The host can
read the same result after a checkpoint by supplying the same audio window.
The host owns the history and timing and runs the analyzer after audio
processing.
