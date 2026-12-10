# Comb, tuned banks, and vowel filters

## Feed-forward comb

Use a `TapDelay` with zero feedback and mix 0.5. Set both delay values to the
requested period in seconds. With an integer delay of N frames the wet/dry
output is half the present sample plus half the sample N frames earlier. The
nulls occur at odd multiples of half the reciprocal of the delay period.
Fractional periods use the existing linearly interpolated tap. The delayed copy
can finish after input end.

## Notch and resonator banks

For multiple notches, put the `notch` sections in one serial `Filter`, with
distinct band names and authored centers and Q. The cascade uses one section's
output as the next section's input. For example, 1,200 Hz and 3,000 Hz at Q 8
can reject two tones in the same stream while retaining frequencies away from
both notches.

For a tuned resonator bank, connect the same exciter stream to each
`ResonantDelay` and connect their wet outputs to a named `Mixer`. Set each
mode's frequency, damping and decay independently. Mixer input gains govern
each mode's contribution. For example, a two-mode bank can use 437 Hz and
1,061 Hz, damping at 3.4 kHz and 7.9 kHz, decay of 70 ms and 30 ms, and mix gains
of −3 dB and −7 dB. Each mode retains its own feedback history and drains after
the exciter ends. See [the resonant delay profile](resonant-delay.md) for phase
tuning and sample-rate limits.

## Vowel filters

Feed one named stream in parallel to three single-section bandpass filters,
then connect their outputs to a named Mixer. These are starting settings for
two fixed vowel colors at 48 kHz.

| Color | Centers in Hz | Q | Mixer gains in dB |
| --- | --- | --- | --- |
| Ah | 700, 1,220, 2,600 | 5, 8, 11 | 0, −3, −5 |
| Ee | 300, 2,200, 3,000 | 5, 8, 11 | 0, −3, −5 |

Use a broadband exciter whose spectrum has energy near the chosen centers.
Each band keeps its own history and preserves the input's named channel layout.
The bank sums the filtered waveforms, including their phase relationships.
Individual cutoff and Q values can be automated through ordinary Filter targets
within their prepared bounds. Each bank adds zero intrinsic alignment latency.
Prepared storage depends on the number of authored sections and channels, plus
the bounded delay history for each resonant mode.
