# Ring and amplitude modulation

Use uFor's `ring_modulator_graph` to multiply carrier and modulator
streams channel by channel. The layouts must match. Depth 0 selects the
carrier and depth 1 selects the product. Depth between the endpoints
linearly mixes those two signals, and ordinary mix actions can automate
it. Supply a cutoff to remove DC from the modulator with the one-pole
highpass before multiplication.

For a generated modulator, `sine_ring_graph` uses an elapsed sine and
polarity matrix with the existing linear crossfader. The gain at depth d
is `1 - d + d * sine(phase)`, so full depth swings from −1 to +1.
The sine starts from the authored phase and advances at the authored
frequency in Hz. All channels use the same phase. The prepared
`tremolo_graph` uses a unipolar gain that swings from `1 - d` to 1.

The graphs add zero intrinsic latency. End of the carrier ends a
two-stream ring modulator. End of the modulator supplies silence to
that branch, allowing a prepared DC-removal tail to reach the multiplier.
The generated profile retains oscillator phase in the shared graph
checkpoint.
