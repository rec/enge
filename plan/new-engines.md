# New synth engines for enge

Start by turning a recording of a single strike into a keyboard instrument.
Hit a saucepan, measure its resonances and play a chord. Dampen one note
while the others ring. Then use the same instrument with a short burst of
noise for a softer attack or a continuous scrape for a sustained sound.

Build the nine proposals below in order. Take each one through live playing
and offline rendering before moving on. The three small modular additions
in steps 5 to 7 can also proceed independently once their inputs are available.

## 1. Modal synthesis

Each resonance, or mode, has a frequency, a gain and a decay time. Start
with a hand-written bank and a single impulse on note-on. Give the bank a
reference pitch so the player can choose which key reproduces the original
sound. Transpose all the modes together, preserving their frequency ratios.
Reuse the [modal bank](../enge/modal.py) that already rings after its input
ends. Keep a separate set of ringing modes for each note.

Next, let the musician use the modes returned by `fit_modes` directly.
Show the measured values for editing and report an empty fit if the recording
has no usable resonances. Save the modes with the instrument so playback
doesn't need the recording. Keep analysis out of the audio callback.

Add a choice of excitations. Try a noise burst, a sample, an oscillator
and sustained friction. Let a modular signal drive the bank too. Vary strike
position by interpolating between sets of mode gains supplied by the author.
A single recording tells us how the object sounded at one position.
Use frequency scaling for apparent size and frequency-dependent damping
for changes of material. Supply examples for a bell, a marimba and a drum.

**First playable result.** Fit a strike with modes at 220 and 610 Hz.
Play it an octave up and check for 440 and 1,220 Hz with the original decay
times. Bend one note of a chord during the decay. Check that the attack
doesn't repeat and the other notes stay in tune. Cover silence and modes
that cross Nyquist. Extend the [modal tests](../test/test_modal.py).

## 2. Digital waveguides

Begin with a plucked string. A pulse travels along the string, reflects
at the ends and loses a little energy on each trip. Use a fractional delay
so the pitch can move smoothly between whole sample periods. Start from
the [existing tuning and loss calculations](../enge/resonant.py). Check
their assumptions again as the filters and reflection points change.

Prepare enough delay memory for the lowest supported pitch. Account for
filter delay when tuning the loop. Test a slow bend, a sudden pitch change
and a long decay at both ends of the range before adding a sustained driver.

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
return. Then feed the body's motion back into the strings. Compute all
contributions from the same previous state so reversing voice order leaves
the result unchanged. Keep the body alive across individual note releases
and include it in the instrument checkpoint.

## 3. Additive synthesis

Build a note from individually tunable sine waves. Start with organ
drawbars, then allow stretched harmonics and arbitrary frequency ratios.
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
“ah” through “ee” to “oo”. Check the harmonic spacing and spectral
envelope separately. Try several independently detuned voices for a choir.

## 5. Phase distortion

Add a [modular oscillator](../doc/modular.md) that reshapes the phase
of each cycle before reading a sine. Start with a movable breakpoint in
a piecewise linear phase curve. Add further curves and a synchronized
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

Make the existing [wavetable](../enge/wavetable.py) and
[granular](../enge/granular.py) sources available in modular patches.
Reuse their prepared tables, sample assets and playback state handling.
Try a sine, a scanned wavetable, a frozen grain cloud and noise. Record a
two-dimensional path with two envelopes or drive it with a joystick.
Check each corner in isolation. At the centre each source should contribute
one quarter of its signal, and four identical inputs should stay unchanged.

## 7. Stochastic synthesis

Start with a modular oscillator that joins a sequence of breakpoints
with straight lines. On each pass, move their heights and the intervals
between them by seeded random amounts. Let the player choose distributions,
limits and drift rates. Keep intervals positive and bound the work needed
to advance a sample. Offer a pitched mode that rescales the intervals to
one note period and a free mode that lets the period wander.

Begin with a repeating triangle, gradually disturb its shape and let the
pitch wander into noise. With movement disabled the original cycle should
repeat exactly from a fresh start. Restore midway between breakpoints and
check the next several cycles, including random draws at the limits.

## 8. Spectral synthesis

Make a playable instrument from a frozen spectrum, then from a sequence
of spectra. Reuse the windowing and reconstruction work in
[spectral freeze](../enge/spectral_freeze.py) and
[spectral morph](../enge/spectral_morph.py). Prepare the frames from
decoded audio once. Give each note its own playback position and phase.

Hold a vowel, move through the recording independently of pitch and
morph into a bowed string. Control the spectral envelope, the mapping
of frequencies and how phase advances between frames. Start with a
steady sine and verify its frequency and level across frame boundaries.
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
motion. Check that the unforced, damped model settles and reject unstable
parameter combinations during preparation.

## Delivering each instrument

Follow the [modular plan](modular.md) for the division of work. Decide
how to express the first playable example in uFor before adding a score
field. Use an ordinary patch when it can already express the instrument.
Expose reusable sources and processors as modules. Reserve a dedicated
voice definition for instruments that need their own preparation or
playing rules. Keep existing scores and their sound unchanged.

1. Agree on units, ranges, defaults, modulation and failure behaviour in
   uFor. Include a small score and shared preparation fixtures. Use
   enveLFO for envelopes and periodic controls. Leave decoding, transport
   and device input to the host.
2. Render the example with the NumPy reference. Share the Rust rendering
   code between offline and [live playback](../doc/live.md). Prepare
   buffers and tables before playback. Measure callback time and include
   the new paths in the allocation audit.
3. Exercise repeated notes, sustain, release, stealing and stop. Specify
   when excitation ends, how long the sound can ring and who owns any
   shared tail. Check that a bad control on one note leaves the rest of
   the chord intact.
4. Save WAV regressions of at least one second at 48,000 samples per
   second. Compare the three rendering paths across irregular block
   sizes. Restore a checkpoint during a gesture and during a decay on
   the same backend. Compare the remaining audio with uninterrupted
   playback, including random state, delay lines and pending frames.
5. Publish the playable score with a short listening guide. Give the
   reader one control to move, what to listen for and the measured limits
   on pitch, polyphony and latency for the tested configuration.
