# Audio-derived envelope followers

`Follower` consumes one named audio input and measures its maximum absolute
channel amplitude. Initial level is zero. Attack defaults to 10 ms and release
to 100 ms. Each frame uses attack when peak exceeds level, otherwise release:
`level += (peak-level) * (1-exp(-1/(sample_rate*seconds)))`.
Zero seconds follows immediately. Both backends evaluate the exponential factor
with `expm1` to retain precision for slow response times. Attack and release
accept actions, ramps and other acyclic modulation sources.

A dedicated effect-only binding names the analysis processor. It exposes raw
linear amplitude, which may exceed one. The source's declared domain must cover
that output; observations outside the domain fail explicitly. Mapping amplitude
to gain, cutoff or another parameter uses ordinary declared routes. The analysis
cannot feed an audio port or become the graph audio output. There is no wet/dry
or bypass setting on a follower.

Audio and control edges share the graph's dependency ordering and cycle checks.
An analysis observation reaches its consumers in the same frame. Consumers
align earlier audio and control paths to their latest required arrival. Each
route's mapped contribution has its own prepared delay, retaining independent
additive and multiplicative terms until the target is resolved. Parameter bases
and enveLFO contributions follow the same arrival timing. Oversampled processor
controls then receive their existing internal compensation.

Generator contributions reuse the shared control renderer and native generator
bank. Their prepared execution projection uses one scalar target per route;
the original portable definition retains authored targets, units and bounds.
Target-domain validation happens after all aligned contributions are combined.
Each node resolves immediately before DSP, replacing the previous whole-graph
pre-DSP resolution pass.

Input end supplies zero peak. Release continues until level falls below the
declared tail threshold, then level becomes zero and analysis ends. Values below
the state floor become zero earlier. Defaults are 1e-12 and 1e-30 respectively.
A consumer retains its normal tail rules after its aligned audio and required
analysis paths end. Stop remains immediate.

Portable snapshots retain level, route/base delay rings, pending end-marker
distances and ordinary automation/processor state. NumPy and native offline
rendering exchange this state. Native opaque snapshots preserve the same DSP
state together with generator clocks and prepared graph identity. Malformed
levels and delay layouts are rejected before replacing native state.

## Auto-wah and envelope filters

Connect a `Follower` to the input you want to measure and a resonant `Filter`
to the input you want to color. Use the same input for a self-triggered envelope
filter or a named host input for sidechain control. Bind the follower's output
and route it to the filter stage's `<stage>-cutoff_hz` parameter in Hz.

For a bandpass sweep from 400 to 2,400 Hz, set the filter base cutoff to
400 Hz and Q to 2. Add 0 Hz at follower level 0 and 2,000 Hz at level 1.
Declare a cutoff range covering both endpoints. A 5 ms attack opens the
filter on a transient and a 10 ms release returns it toward 400 Hz. Use a
source range that covers the detector's actual peak amplitude. For audio
above unity, widen that range and use a flat mapping above level 1 if the
sweep should stay within 2,400 Hz.

This composition has zero intrinsic latency. When the sidechain ends, the
filter continues processing main audio while the cutoff returns to its base.
Ordinary filter mix and bypass controls remain available during that release.

For a moving notch, use the same cutoff route with the `notch` response.
The wet output removes the bandpass component at the current cutoff and Q.
The sidechain regression verifies this complement as the detector opens,
ends, and releases across an offline or native live checkpoint. For
suppression keyed to energy around a band, use the band detector and
maximum cut of [DynamicEQ](dynamic-eq.md).

## Delay and drive control

A follower can also drive `base_delay_seconds` on a `ModulatedDelay` or
`drive` on a `Waveshaper`. Use a route in seconds for delay and in ratio
for drive. A zero built-in delay depth leaves the delay motion entirely
under follower control. Choose the active delay range inside the prepared
maximum. The shaper receives the control at its existing oversampling
stage, including the shaper's internal alignment.

The regression maps detector levels from 0 to 1 into 3 to 5 ms of moving
delay, or drive ratios from 2 to 2.75. In both graphs the detector can end
while the signal continues. Independent interpolated reads and oversampled
waveshaping oracles verify the result in NumPy, native offline and native live.

## Filter-bank vocoder

uFor's `vocoder_graph` uses separate carrier and modulator inputs. Each
declared band center specifies a matching bandpass on both inputs. A linked
follower measures the modulator band and drives a linear blend between
silence and the matching carrier band. The mixer sums the resulting bands
in the carrier's original channel layout.

The graph has no intrinsic latency. Modulator input end releases its band
levels through the filter and follower tails, while the carrier retains its
own filter state. A two-band regression checks the independently calculated
band signals, staggered input endings and exact native live replay.

## Verification

Regressions use one-second 48 kHz WAVs and analytical attack/release curves.
They cover linked negative-channel peaks, instantaneous response, independent
input endings, mixed follower/enveLFO add/multiply routes, delayed analysis or
audio paths, portable/opaque replay, malformed-state rejection, source-domain
failure, complete failed-block silence and restore recovery.
The auto-wah regression compares the cutoff against a closed-form attack and
release curve, then verifies NumPy and native offline snapshot exchange and
native live replay. The five focused tests pass with callback allocation
auditing enabled.

The ordinary full suite passes 3,293 tests with 29 optional Rubber Band skips.
All four focused follower regressions pass; the related 60-test control/runtime
migration run also passes. Ruff, formatting, type checking, pyupgrade, Rust
formatting and Clippy pass. The pinned follower schema `df1ed1f` passed all
1,524 uFor tests. The later gate/expander schema is separate work.

The 114-test instrumented audit covers follower, persistent effects, shared
enveLFO, mixer, matrix and live input/routing paths. It records zero allocations,
reallocations or frees in 5,138 successful callbacks and 15 failed callbacks.
Preparation, Python bridging, host admission and snapshot conversion remain
outside this native callback guarantee.

After restoring the ordinary build and finishing all test jobs, three sequential
CPU runs used two seconds of 48 kHz audio, 16 voices and 64 effect actions per
callback, including attack automation. Times are microseconds. Median/p99/maximum
exclude the first block; misses include it.

| Frames | Median | p99 | Maximum | First | Budget | Misses |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 315.9 | 377.5 | 415.5 | 629.2 | 1,333.3 | 0 / 1,500 |
| 256 | 829.1 | 926.8 | 984.2 | 1,104.8 | 5,333.3 | 0 / 375 |
| 1,024 | 2,890.4 | 2,968.2 | 2,992.6 | 3,135.8 | 21,333.3 | 0 / 93 |

Reproduce with `scripts/benchmark_live.py --follower --seconds '2 s' --voices 16`
`--effect-actions 64` and the listed `--block-frames`. These finite measurements
qualify the tested development-machine CPU paths, not an audio device or another
platform.

## Additional work beyond the prompt

None.
