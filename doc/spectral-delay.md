# Spectral delay

`SpectralDelay` applies a separate prepared hop delay and feedback gain
to each authored group of real FFT bins. Each band ends at an exclusive
`upper_bin`, starting from bin 0 and ending at bin 513. Up to 64 hops of
delay per band are supported with a 256-frame hop. Feedback is at most 0.95
and requires a positive delay. Zero-delay bins pass the current window.

The renderer emits the stored coefficient, then feeds back that coefficient
and adds the current input. It retains both real and imaginary parts, so a
uniform setting over every bin acts like a delay line with a period that is
an integer number of hops. The windowed transform adds 1,024 frames of
alignment latency to wet and dry. Individual band delays are musical timing
within that graph.

The buffer clears stored magnitudes below 1e-12. Following input end, the
renderer schedules every remaining audible spectrum and drains the overlap
output. Warm bypass continues delay processing, and checkpoints retain all
hop histories and the input and overlap rings.

The two focused regressions passed with zero Rust heap operations in 148
callbacks. They compare stereo renderings against a time-domain feedback
echo and an independent bin-mask FFT reference at the 64-hop maximum.
They also exchange NumPy and native checkpoints and replay from a native
live checkpoint.

The combined catalogue qualification passed 48 tests with the rectifier
revision of uFor. It recorded zero Rust heap operations across 2,596
successful and six failed callbacks.

The worst prepared delay history can be exercised with
`scripts/benchmark_live.py --spectral-delay`. It reserves 64 hops for
every bin and uses 0.95 feedback in every band.

The ordinary timing runs rendered two seconds at 48 kHz, with 16 voices
and 64 effect actions per callback. Times are in microseconds.

| Frames | Run | Median | p99 | Warm max | First | Budget | Misses |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | Initial | 370.1 | 3,347.5 | 9,488.4 | 627.4 | 1,333.3 | 49 / 1,500 |
| 256 | Initial | 1,215.1 | 7,180.9 | 9,809.1 | 1,921.7 | 5,333.3 | 6 / 375 |
| 1,024 | Initial | 4,581.7 | 16,878.1 | 18,468.1 | 15,950.0 | 21,333.3 | 0 / 93 |
| 64 | Repeat | 349.4 | 372.9 | 474.0 | 597.4 | 1,333.3 | 0 / 1,500 |
| 256 | Repeat | 853.3 | 875.6 | 901.4 | 1,098.2 | 5,333.3 | 0 / 375 |
| 1,024 | Repeat | 2,869.5 | 2,983.0 | 3,029.0 | 3,130.2 | 21,333.3 | 0 / 93 |

The cause of the initial misses remains undetermined. These measurements
used the synthetic callback driver on macOS.
