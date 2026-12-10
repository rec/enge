# Spectral blur

`SpectralBlur` smears spectral magnitude over time and frequency while
preserving named channels. Each channel uses a periodic square-root Hann
window of 1,024 samples, a 256-frame hop and overlap-add resynthesis. The
audible and dry paths both have 1,024 frames of alignment latency.

Set `time_hops` to an integer from 1 to 8. This includes the current
analysis window. Set `frequency_radius_bins` to an integer from 0 to 8.
Frequency averaging uses fewer neighbors at the two edges of the real FFT.
The defaults are 4 analysis windows and a radius of 2 bins.

The renderer averages linear magnitudes and uses the phase of the current
window. Bins at or below 2⁻⁴⁰ of the current peak magnitude in that channel
use a deterministic bin-center phase. The input passes through with only
the transform latency when no time or frequency averaging is selected.

Input end supplies silence for the remaining overlapping input windows
and up to `time_hops - 1` additional hops. Scheduled synthesis can finish
after those frames. Bypass keeps the transform warm, and snapshot restore
retains the input, overlap and magnitude histories. The fixed blur settings
are part of the prepared graph identity.

The focused spectral and ring-modulation run passed 17 tests. It audited
1,258 successful native callbacks with zero Rust heap operations. The
spectral cases include one-second stereo WAV comparisons against a
direct FFT reference at the maximum radius and history, cross-backend
checkpoint exchange, exact native replay and the one-hop identity.

The combined blur, delay, composition and host analysis qualification
passed 48 tests. It recorded zero Rust heap operations across 2,596
successful and six failed callbacks. Run `scripts/benchmark_live.py
--spectral-blur` for the eight-hop, eight-bin-radius profile.

The ordinary build rendered two seconds at 48 kHz with 16 voices and 64
effect actions per callback. Times are in microseconds.

| Frames | Median | p99 | Warm max | First | Budget | Misses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 354.2 | 430.1 | 485.2 | 719.1 | 1,333.3 | 0 / 1,500 |
| 256 | 876.5 | 948.4 | 996.0 | 1,112.6 | 5,333.3 | 0 / 375 |
| 1,024 | 3,034.4 | 3,212.6 | 3,212.8 | 3,197.6 | 21,333.3 | 0 / 93 |
