# Vinyl, tape, radio, telephone, and speaker profiles

These are prepared colorations for a named audio stream. Each preserves the
input layout except where a speaker response declares a different output.

| Profile | Prepared graph |
| --- | --- |
| Vinyl | A 25 Hz one-pole highpass, then two EQ shelves. Set the low shelf to +2 dB at 180 Hz and the high shelf to −3 dB at 4.5 kHz, both at Q 0.707. An optional host stream mixed at −24 dB supplies surface noise. |
| Tape | Use uFor's `coloration_graph` with the tape profile. It uses 20 Hz rumble removal, soft shaping, and an 8 kHz lowpass. |
| Radio | A 180 Hz highpass followed by a 4.7 kHz lowpass with the default Butterworth Q. Follow it with the soft Waveshaper at drive 2. |
| Telephone | A 300 Hz highpass and a 3.4 kHz lowpass with the default Butterworth Q. |
| Speaker | A fully wet Convolution using a prepared speaker or cabinet response. Use a matching response for each channel or declare the source-to-output kernels explicitly. |

Vinyl surface audio is an ordinary named input whose end is independent of
the program. The Mixer sums the shaped program and the surface stream at
its authored gain. The preset's sound follows the supplied recording.

The radio and tape profiles inherit the Waveshaper's 48-frame alignment
latency. The speaker profile inherits the Convolution partition latency and
the complete finite impulse-response tail. For the tape and speaker
definitions, see the linked profiles.
[Tape coloration](nonlinear-effects.md) · [Convolution](convolution-effects.md)
