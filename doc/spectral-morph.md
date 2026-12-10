# Spectral morph

Connect the two signals to the `carrier` and `modulator` ports of
`SpectralMorph`. Both ports use the same named channel layout. The graph
aligns the paths before analysis. The processor adds 1,024 frames of
latency, including in bypass.

At each 256-frame hop, the current `morph` value blends the magnitude of
each aligned pair of FFT bins. Zero preserves the carrier. One uses the
modulator magnitude. The carrier supplies phase when its bin magnitude
exceeds 10⁻¹². Otherwise a nonzero modulator bin supplies phase. This
preserves the carrier's polarity and timing where it has energy, and lets
frequencies present only in the modulator enter the result.

The dry path is the delayed carrier. Both inputs can end independently.
Analysis advances until both input windows have drained, and then the
remaining overlap plays out. The transform keeps two 1,024-frame input
histories and one 1,024-frame overlap ring per channel. A checkpoint
includes those histories, the independent input endings, and automation.

The regression measures the gain of opposite-polarity tones in both
channels, the modulator-only continuation after carrier end, and silence
during bypass after the carrier has ended. It also checks native live
replay and exchange of an offline checkpoint across different partitions.
