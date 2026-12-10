# Equalizer and tilt

`Equalizer` processes the input through its named bands in declaration order.
The NumPy renderer and the shared native effects runtime use the same RBJ
peaking and shelving coefficient definitions as the sampler. Each channel has
independent two-value state for each band. The channel layout stays the same and
the processor adds zero frames of intrinsic latency.

Author a graph with one or more of these band profiles.

- Graphic EQ uses a fixed set of peaking centers and widths. Automate each
  band's `<band>-gain_db` parameter.
- Parametric EQ also automates `<band>-frequency_hz` and the authored width
  parameter, either `<band>-resonance` or `<band>-bandwidth_octaves`.
- Shelving EQ uses the same controls with `low_shelf` or `high_shelf`
  response. The authored gain applies at the corresponding frequency limit
  and transitions through half the gain in dB at the band center.

Use two shelves at a common pivot for tilt. For a 12 dB upward tilt, give
the low shelf −6 dB and the high shelf +6 dB. The steady-state pivot gain
is unity and the responses at DC and Nyquist differ by 12 dB. To sweep the
tilt, send both gain actions at the same frame and give them equal ramp
durations. Gain, frequency and width updates take effect on the frame
resolved by the ordinary graph automation and alignment rules.

Prepared and resolved frequencies must remain strictly below Nyquist.
Width must be positive, and each set of controls must give finite coefficients
with both poles inside the unit circle. The native renderer caches the
current coefficients per band.
Mix and bypass keep the filter state warm. After input ends, the renderer
feeds silence through the cascade until all band states fall below the
authored tail threshold. Checkpoints retain the states and current
automation so playback resumes across different block sizes.

The focused equalizer, filter-bank, sampler-bus and regression suite passed
93 tests. The detached native audit recorded zero Rust heap operations
across 6,975 successful and 12 failed callbacks. It includes a
phase-independent measurement of the shelf tilt and peaking gains, replay
across different block sizes, and rejection and recovery when automation
reaches Nyquist.

## CPU timing

The ordinary build rendered two seconds at 48 kHz with three automated
bands, 16 synth voices and 64 actions per callback. The other active
local workload was one test worker. Times are in microseconds.

| Frames | Median | p99 | Maximum | First | Budget | Misses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 364.0 | 428.2 | 474.1 | 1,201.5 | 1,333.3 | 0 / 1,500 |
| 256 | 854.2 | 940.6 | 962.8 | 1,090.5 | 5,333.3 | 0 / 375 |
| 1,024 | 2,839.7 | 2,906.6 | 2,915.0 | 3,175.6 | 21,333.3 | 0 / 93 |

Use `scripts/benchmark_live.py --equalizer --seconds '2 s' --voices 16
--effect-actions 64` with the listed `--block-frames` to reproduce the graph.
The benchmark runs without hardware audio.
