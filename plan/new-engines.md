# New synth engines for enge

Start by turning a recording of a single strike into a keyboard instrument.
Hit a saucepan, measure its resonances and play a chord. Dampen one note
while the others ring. Then use the same instrument with a short burst of
noise for a softer attack or a continuous scrape for a sustained sound.

## Implementation

Start with the [playable scores](../doc/instruments.md). The measured
strike uses the noise player. The remaining keyboard instruments are
modular voices. The [coupled strings](../doc/waveguide.md) share a
soundboard in a continuous patch with two independently driven strings.
All sample data for the modular examples lives in the saved score.

The [uFor definitions](https://github.com/rec/ufor/blob/fbe9558/doc/modular.md)
specify the jacks, ranges and stored data. The [reference renderer](../enge/modular.py)
and [native renderer](../src/modular.rs) run the same patch schedule.
The [callback benchmark](../test/test_instrument_benchmark.py) compares
the live output with native offline playback and reports the slowest
block for each instrument. Run it on an idle machine after building enge.

```sh
uv run --no-sync pytest -s -n 0 -m release_qualification test/test_instrument_benchmark.py
```

### Playback measurements

On an Apple M1 Max running macOS 14.5, the allocation-audit build
rendered 188 blocks of 256 frames per take at 48 kHz. Each block had
5.33 ms to finish. The table gives median and worst elapsed times in
milliseconds. All the live recordings matched their native offline
renders and the native callbacks allocated no heap memory.

| Sound | One voice, median / worst | Eight voices, median / worst |
| --- | ---: | ---: |
| Measured strike | 0.13 / 0.30 | 0.80 / 5.09 |
| Bell | 0.16 / 4.88 | 1.21 / 22.06 |
| Four sines | 0.13 / 16.43 | 0.95 / 22.17 |
| Vector with samples | 0.13 / 6.41 | 1.05 / 6.06 |
| Pluck | 0.13 / 0.30 | 1.01 / 12.73 |
| Bow | 0.17 / 6.94 | 1.32 / 7.08 |
| Reed | 0.17 / 1.31 | 1.31 / 4.79 |
| Flute | 0.17 / 12.94 | 1.30 / 4.60 |
| Brass | 0.17 / 1.25 | 1.31 / 81.40 |
| Drawbars | 0.14 / 1.56 | 0.98 / 14.28 |
| Four partials | 0.18 / 2.19 | 1.27 / 76.77 |
| Sixteen partials | 0.41 / 2.02 | 2.94 / 123.82 |
| Vowel | 0.29 / 1.14 | 2.22 / 82.65 |
| Phase distortion | 0.14 / 0.27 | 1.01 / 103.13 |
| Stochastic | 0.10 / 0.55 | 0.70 / 67.16 |
| Frozen spectrum | 0.11 / 8.07 | 0.87 / 72.46 |
| Scanned ring | 0.10 / 1.44 | 0.71 / 66.57 |

The two coupled strings took 0.10 ms at the median and 27.22 ms at
worst. The spectral example reached 60 dB below its peak after 15 frames
with one voice and 14 with eight. The other examples took zero or one
frame. These are signal onsets in memory and exclude device latency.

Other builds and tests were running on the machine. Several instruments
missed deadlines even with one voice. Live timing qualification remains
open for those configurations. Use the benchmark on the target machine
before choosing a voice count and buffer size.

## What to build first

Start with two playable scores using existing facilities. Then tackle
one new physical model and one additive instrument. The section numbers
below are for reference. Each row has its own first deliverable.

| First playable example | What follows |
| --- | --- |
| A measured modal instrument (1) | Modular excitation and strike position |
| A four-way mix of sines (6) | Wavetable and granular sources in modular patches |
| One plucked string (2) | Bowing, wind instruments and a shared body |
| Three organ drawbars (3) | Larger partial banks, profile morphing and formants (4) |
| A movable phase breakpoint (5) | Resonant sweeps |
| A triangle with moving breakpoints (7) | Pitched and freely drifting textures |
| A frozen vowel (8) | Moving spectra and morphing |
| A vibrating ring (9) | Custom scan paths |

Take each example through live and offline playback before extending it.
The wind instruments can proceed independently of additive synthesis.
Measure the cost of the spectral and scanned models separately before
promising live polyphony.

## 1. Modal synthesis

Each resonance, or mode, has a frequency, a gain and a decay time.
The [modal tests](../test/test_modal.py) already play a noise chord with
key tracking and independent damping, and vary pressure after a sample
ends. Use those scores as the starting point.

1. Give [`fit_modes`](../enge/modal.py) a mono strike starting at the
   attack with at least 150 ms of audio. Let the musician inspect and
   edit the returned modes. If the fit returns no modes, explain why
   the recording can't supply a bank and leave the score untouched.
2. Save the modes in the noise voice's `processing.modal_bank`.
   Excite it with a short noise burst. Map key number to
   `transpose_cents` at 100 cents per key, with zero at the musician's
   chosen reference key. Route per-note pressure to damping. Play the
   saved score without loading the original recording.
3. Use a known strike with modes at 220 and 610 Hz for the regression.
   At zero damping and one octave above the reference key, check for
   440 and 1,220 Hz and the original decay times. Compare against a
   hand-written bank to distinguish analysis error from playback error.
   Add a per-note bend route to the same transposition target. Bend one
   ringing note without retriggering it or changing another note's pitch.

Compare a one-sample impulse and a longer sample through the sampler.
Then expose the bank to a modular signal for oscillator excitation and
sustained friction. The voice envelope follows the patch. Give the
example enough release to hear the decay and check that ending the
envelope silences the voice. Keep the existing bank's rule that a mode
reaching Nyquist loses its stored energy. Bend back down with silent
input and check that the mode stays silent.

Vary strike position by interpolating between sets of authored mode gains.
A single recording tells us how the object sounded at one position.
Use frequency scaling for apparent size and frequency-dependent damping
for changes of material. Supply examples for a bell, a marimba and a drum.

## 2. Digital waveguides

Begin with a plucked string. A pulse travels along the string, reflects
at the ends and loses a little energy on each trip. Use a fractional delay
so the pitch can move smoothly between whole sample periods. Start from
the [existing tuning and loss calculations](../enge/resonant.py). Check
their assumptions again as the filters and reflection points change.

Prepare enough delay memory for the lowest supported pitch. Account for
filter delay when tuning the loop. Test a slow bend, a sudden pitch change
and a long decay at both ends of the range before adding a sustained driver.
With stiffness off, measure the fundamental at 110, 220 and 440 Hz and
after a bend from 220 to 440 Hz. Report the worst settled pitch error in
cents across the supported range. With the driver off, check that a
shorter decay setting reduces the time for the fundamental to fall by 60 dB.

| Stage | What the player controls | What to listen for and measure |
| --- | --- | --- |
| Plucked string | Pick position, brightness, damping and stiffness | Plucking halfway along an ideal string suppresses even harmonics. Increasing stiffness stretches the upper partials. |
| Bowed string | Bow speed, pressure and contact position | Bring a silent string into sustained motion, reverse the bow and lift it while the string rings. |
| Single reed | Breath pressure, embouchure, reed stiffness and bore shape | Start a note with breath alone, bend it with the embouchure and let it die as the pressure falls. |
| Flute | Air speed, jet length, turbulence and bore length | Move from breath noise to a stable tone and overblow into a higher register. |
| Brass | Lip tension, air pressure and bore length | Slur between resonances at a fixed tube length. |
| Coupled instruments | Bridge coupling, body response and dampers | Strike one string, mute it and hear a second string continue. |

Give each sustained instrument its own interaction between the player
and the returning wave. Sweep the full control range, including zero
pressure, and check for runaway feedback and non-finite samples. Record a
breath and pitch gesture as score events so the test needs no controller.

For coupling, first feed a shared modal soundboard and compare the result
with the existing [sympathetic strings](../enge/sympathetic_strings.py)
return. A shared effect can demonstrate the soundboard alone. For two-way
coupling, the strings need the returning signal while they render. Decide
how to schedule that exchange before changing the voice renderer. With
coupling at zero, reproduce the isolated strings. With it enabled, measure
energy in the undriven string before mixing. Compute all
contributions from the same previous state so reversing voice order leaves
the result unchanged. Keep the body alive across individual note releases
and include it in the instrument checkpoint.

## 3. Additive synthesis

Build a note from individually tunable sine waves. Start with three organ
drawbars at one, two and four times the note frequency. Wire three sines
in a modular patch as a reference. Measure the cost of the same patch
with more partials before choosing a dedicated bank. Then allow stretched
harmonics and arbitrary frequency ratios.
Accept an authored list of partials and let the musician derive one from
a frame of the existing [partial analysis](../enge/partials.py). Keep
time-varying tracks and residual audio available through the sampler.

Give each partial a starting phase, gain, detuning and optional amplitude
and pitch envelopes. Add controls over groups of partials for odd/even
balance, spectral tilt and moving peaks. Add seeded drift for independent
movement. Morph between two profiles by matching partials by identity and
fading unmatched ones to silence. Keep phase running through the morph.

Play an organ chord that turns into a slowly drifting, inharmonic pad.
Check the drawbar levels against a sum of known sines, isolate odd and
even groups and bend through the pitch where the highest partial fades
out. Measure the live cost as both partial count and polyphony increase.

## 4. Formant synthesis

Use the additive voice to sing a vowel. Shape the harmonic levels with
peaks called formants, each with a centre frequency, bandwidth and gain.
Keep their frequencies fixed as the note changes. Interpolate between
vowel settings with a continuous control. Mix in filtered noise for
aspiration and allow the same formant shapes to colour another source.

Play a rising scale on one vowel, then hold one pitch and move from
“ah” through “ee” to “oo”. With aspiration off, compare the gain of
each harmonic with the vowel curve sampled at that harmonic's frequency.
The loudest harmonic can change even when the formant stays fixed.
Try several independently detuned voices for a choir.

## 5. Phase distortion

Add a [modular oscillator](../doc/modular.md) that reshapes the phase
of each cycle before reading a sine. Start with a movable breakpoint in
a piecewise linear phase curve. On a cycle from 0 to 1, map the breakpoint
to phase 0.5 and leave both endpoints fixed. Keep the breakpoint strictly
inside the cycle. At 0.5 this gives the original sine. Blend the original
and reshaped phases to control depth. Add further curves and a synchronized
resonant sweep for basses and bright, percussive sounds.

At zero depth the result should match the ordinary sine. Sweep the
breakpoint with an envelope, then at audio rate. Check phase continuity
at cycle boundaries and measure aliasing at high pitches before choosing
the supported modulation range.

## 6. Vector synthesis

Put four sources at the corners of a square. Use the horizontal and
vertical controls to crossfade along each axis. Start with a patch using
the existing arithmetic modules. Keep all four sources running so a
sound can disappear and return halfway through its envelope.

First use four sines at different frequencies. For each horizontal pair,
use `affine` to make gains of `1 - x` and `x`, then `product` and `sum`
to mix them. Repeat vertically with `y`. Sweep both controls from 0 to 1.
Check the gain of each tone at the corners, edges and centre. Return to
a corner and compare its phase with a continuously running reference.
At the centre each source should contribute one quarter of its signal.
Four identical inputs should stay unchanged throughout the sweep.

Adding sample-based corners is a separate step. Make the existing
[wavetable](../enge/wavetable.py) and
[granular](../enge/granular.py) sources available in modular patches.
Reuse their prepared tables, sample assets and playback state handling.
Try a sine, a scanned wavetable, a frozen grain cloud and noise. Trace a
two-dimensional path with two envelopes or drive it with a joystick.
Check that notes share the prepared audio while each keeps its own
wavetable phase, grain positions and noise sequence.

## 7. Stochastic synthesis

Start with a modular oscillator that joins a sequence of breakpoints
with straight lines. On each pass, move their heights and the intervals
between them by seeded random amounts. Let the player choose distributions,
limits and drift rates. Keep intervals positive and bound the work needed
to advance a sample. Offer a pitched mode that rescales the intervals to
one note period and a free mode that lets the period wander.

Begin with a repeating triangle at 240 Hz. With movement disabled at
48 kHz, compare successive 200-sample cycles. Turn on drift and check
that pitched mode still completes a cycle every 200 samples while its
shape changes. Let the period wander in free mode. Restore midway between
breakpoints and check the next several cycles, including random draws at
the limits. Adding another note must leave the first note's sequence intact.

## 8. Spectral synthesis

Make a playable instrument from a frozen spectrum, then from a sequence
of spectra. Reuse the windowing and reconstruction work in
[spectral freeze](../enge/spectral_freeze.py) and
[spectral morph](../enge/spectral_morph.py). Prepare the frames from
decoded audio once. Keep adjacent analysis frames so a frozen note can
use their phase differences to estimate frequency. Give each note its
own playback position, phase and overlap buffer.

Hold a vowel, move through the recording independently of pitch and
morph into a bowed string. Control the spectral envelope, the mapping
of frequencies and how phase advances between frames. Start with a
steady sine halfway between two analysis bins. Freeze it and compare
its pitch and level with the input. Transpose it an octave while holding
the frame fixed, then move through the recording at the original pitch.
Check silence, morph endpoints and the final overlapping frames after
release. Measure and report the delay from note-on to audible output.

## 9. Scanned synthesis

Set a ring of masses and springs in slow motion. Read the displacement
around the ring as one cycle of a waveform at the played pitch. Update
the physical model on its own clock and interpolate both between masses
and between successive states. Begin with a circular scan, then allow
the musician to draw a different path through the masses.

Strike the ring once and vary mass, tension and damping while holding
a chord. A stationary shape should sound like a fixed wavetable. Doubling
the scan rate should raise the note an octave without speeding up the
motion. Check that the unforced, damped model settles. Establish stable
limits for the chosen time step across the full modulation range. Reject
invalid fixed settings during preparation and exercise the extremes of
live modulation while the ring is moving.

## Delivering each instrument

Follow the [modular plan](modular.md) for the division of work. Decide
how to express the first playable example in uFor before adding a score
field. Use an ordinary patch when it can already express the instrument.
Expose reusable sources and processors as modules. Reserve a dedicated
voice definition for instruments that need their own preparation or
playing rules. Keep existing scores and their sound unchanged.

1. For new declarations, agree on units, ranges, defaults and errors in
   uFor. Include a small score and shared preparation fixtures. Use
   enveLFO for envelopes and periodic controls. Leave decoding, transport
   and device input to the host.
2. Render the example with the NumPy reference. Share the Rust rendering
   code between offline and [live playback](../doc/live.md). Prepare
   buffers and tables before playback. Measure callback time and include
   the new paths in the allocation audit. Record sample rate, block size,
   voice count and machine alongside the worst observed callback time.
   Compare it with the block duration. If playback misses the deadline,
   report the offline result separately and keep the live milestone open.
3. Exercise repeated notes, sustain, release, stealing and stop. Specify
   when excitation ends, how long the sound can ring and who owns any
   shared tail. Check that a bad control on one note leaves the rest of
   the chord intact for modular voices. Test shared bodies separately.
4. Save WAV regressions of at least one second at 48,000 samples per
   second. Compare the three rendering paths across irregular block
   sizes. Restore a checkpoint during a gesture and during a decay on
   the same backend. Compare the remaining audio with uninterrupted
   playback, including random state, delay lines and pending frames.
   Set tolerances for pitch, level, decay and backend differences before
   accepting the recordings. Use the musical checks above to catch errors
   that all three paths could share.
5. Publish the playable score with a short listening guide. Give the
   reader one control to move, what to listen for and the measured limits
   on pitch, polyphony and latency for the tested configuration.
