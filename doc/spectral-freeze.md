# Spectral freeze

`SpectralFreeze` preserves named audio channels with a fixed 1,024-frame
latency in its dry and wet paths. The processor analyzes a periodic
square-root Hann window every 256 frames, then uses the same window and
half gain for synthesis. The four overlapping windows reconstruct the
unfrozen input. Startup treats samples before frame zero as silence.

Use the existing `FreezeAction` to capture or release. The first hop whose
window ends after the aligned action frame observes the new request. Capture
retains the independent magnitudes and phases of each channel. During hold,
each bin advances by the phase difference measured across the capture hop.
Without an earlier magnitude, the bin uses its center frequency. On release,
new live windows overlap the remaining held windows.

The held spectrum survives input end until release or graph stop. The
unfrozen transform pads its last input windows with silence and drains all
scheduled synthesis audio. Mix and bypass remain latency compensated and do
not reset capture or halt analysis.

Rust prepares the real FFT plans, scratch, input and overlap rings, dry path
and phase storage before processing. The NumPy backend independently computes
the same windowed transform. Portable snapshots retain the partially filled
input, scheduled overlap audio, last analysis, held phase and clock state.

The allocation-audited run with the shared spectral and composition
contract passed 3,923 enge tests with 29 optional Rubber Band skips. The
145 focused catalogue tests cover perfect reconstruction, capture and
release, wet/dry alignment, cross-backend checkpoints and native replay,
along with the prepared modulation and spatial profiles.
Another 143 affected tests passed with the sampler callback changes
through `5912881`.

## CPU timing

The benchmark harness can alternate live analysis and hold while processing
a complete source-to-output graph:

```sh
uv run --no-sync python scripts/benchmark_live.py --capture spectral-freeze --seconds '2 s' --voices 16 --effect-actions 64 --block-frames 64
```

Three ordinary runs rendered two seconds at 48 kHz. Times are in
microseconds. Median, p99 and maximum exclude the first callback.

| Frames | Median | p99 | Maximum | First | Budget | Misses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 392.7 | 491.0 | 608.2 | 867.0 | 1,333.3 | 0 / 1,500 |
| 256 | 885.0 | 1,023.1 | 1,094.2 | 1,114.4 | 5,333.3 | 0 / 375 |
| 1,024 | 2,959.6 | 3,054.5 | 3,087.2 | 3,303.0 | 21,333.3 | 0 / 93 |

These are local measurements of this graph without a hardware audio device.

## Additional work beyond the prompt

None.
