# Feature proposals for enge

Start with tools people can use on any recording, then turn the results into
controls, instruments and effects. These are candidates. The current work on
per-instrument effects and taps stays in [plans.md](plans.md).

## First choices

### 1. Align and compare recordings

A drummer has a close mic and a room mic. An editor has two recorders that
slowly drift apart. A researcher has two renders that should sound identical.
Give all three a way to ask where the signals agree and where they diverge.

- Estimate delay, polarity and relative gain in successive windows. Report
  fractional frames and seconds. Plotting offset against time should reveal
  steady clock drift, a dropped block or a cut.
- Let the user select a reference channel and trusted intervals. Flag silence,
  repeated beats and competing correlation peaks as ambiguous. Preserve
  intentional room delay unless the user asks to compensate it.
- Return the original comparison, an optional aligned copy and the difference
  signal. Let users audition the difference at matched levels and export the
  time mapping back to both originals.

Start with constant delay and polarity on two arrays. Verify known offsets,
inverted copies and unrelated signals. Add drift fitting only after the
estimator can decline a poor match. Keep correction separate from estimation.

### 2. Check levels and delivery quality

Extend host-side stereo analysis to a whole mix, a live stream or a folder of
takes. Report integrated, short-term and momentary loudness, loudness range,
sample and true peaks, DC offset, sustained clipping and silence intervals.
Give the frame and channel of each problem so an editor can jump straight to it.

Start with a read-only report. Verify loudness and true peak against published
test signals and check that block size leaves the result unchanged. Keep digital
levels distinct from sound pressure. Require a calibration reference before
reporting acoustic levels.

Then offer a two-pass export. Calculate one gain for a track or album, show
whether it would breach the peak ceiling and let the user choose a lower
target or explicit limiting. Remeasure the delivered audio. The same meter
can level-match effect auditions without changing the saved mix.

### 3. Measure a room, cabinet or signal chain and play through it

Generate a swept sine with fades, a timing reference and space for the decay.
The host plays and records it. Accept a recorded reference channel when
available. Recover the impulse response by deconvolution and show arrival time,
frequency response and decay by band.

Keep the raw result. Let the user window out a late reflection, compare mic
positions or load the response directly into enge's convolution effect.
Show the noise floor and withhold decay estimates when the usable range is
too short. Test the round trip through a known delay, filter and synthetic
reflection before trying real rooms.

### 4. Automate a mix and export synchronized stems

Start with track and bus gain rides in arrangements. Preserve ramps already
in progress when rendering an excerpt. Then add pan, effect parameters and
named cue ranges. A user should be able to export a chorus and hear the same
delay repeats as at that point in the full song.

After per-instrument taps land, export dry tracks, processed tracks, shared
returns and the mix on one timeline. Keep sidechain sources active even when
their audio is absent from an export. Include a common tail cutoff and a
channel manifest. Verify that stems sum to the mix before nonlinear master
processing. Print the mastered mix separately.

## Controls that connect engines

| Proposal | First useful application |
| --- | --- |
| Record and replay gestures | Capture a MIDI performance or host knob movements as editable, frame-timed lanes. Replay the take offline with the same ordering for simultaneous events. |
| Scene morphing | Store selected settings from two patches. Move between them with one pedal, interpolating pitch in cents and gain in dB. Crossfade incompatible processors and let the old tail finish. |
| Audio-derived control tracks | Save onsets, pitch confidence, band energy and loudness as reusable curves. Use a vocal's phrasing to open a synth filter or mark syllables for review. Keep gaps where pitch is unknown. |
| Per-note expression across layers | Map pressure to sample brightness and FM index, slide to pan and bend to both pitches. Keep repeated notes distinct through sustain and release. Start with one MPE zone through middy. |
| Clocked pattern changes | Let arpeg drive several parts with shared accents, independent cycle lengths and a recorded random seed. Queue a variation for the next bar and reproduce it after a seek. |

Use uFor for portable declarations and enveLFO for shared modulation behavior.
Keep device timestamps and transport in the host. A useful first integration
test is to capture a phrase live, replay it in different block sizes and
restore halfway through a gesture.

## New instruments and extensions

1. **Playable resonant bodies.** Fit a small bank of frequencies, gains and
   decay times to a struck bell, plate or instrument body. Excite it with a
   sample attack, a noise burst or a live input. Let key position retune the
   modes and pressure damp them. Start with hand-entered modes so players can
   audition the engine before automatic fitting is ready.
2. **Slice and stretch sampler.** Suggest editable transient markers, map
   slices to keys and reuse captured sample windows. Offer beat-locked
   stretching with independent pitch through optional Rubber Band processing.
   Preserve attacks by stretching the material between them. Start offline
   with one drum loop and a tempo change.
3. **User wavetable synth.** Import a set of single cycles, align their
   phases and prepare band-limited versions. Scan between cycles with pressure
   or an envelope. Let a player extract a changing vowel from a recording
   and play chords with it. Preview the loop seam before saving.
4. **Playable granular sampler.** Give each held note its own read position,
   pitch and grain envelope over one shared recording. Use the existing
   granulator's scheduling where possible. Let a pedal freeze the source
   while fingers move independently through it. Bound total grain count.
5. **Partial and noise resynthesis.** Track stable sinusoidal components in
   a single note and retain the residual separately. Let users stretch a
   cymbal decay, retune a bell's partials or isolate a motor whine for
   inspection. Make the reconstruction error audible.
6. **Measurement source.** Extend the tone and seeded noise sources with
   calibrated digital levels, multitone bursts, band-limited noise and
   repeatable channel sequences. Export the exact stimulus with each run for
   filter testing, listening experiments and loudspeaker comparisons.

## Effects worth combining

| Effect | How it would work | What to listen for |
| --- | --- | --- |
| Frequency-selective ducking | Measure the lead in several bands and drive matching dynamic EQ bands on the backing bus. Limit maximum cut. | Speech stays clear while bass and cymbals keep their level. |
| Pitch-following resonance control | Feed the pitch tracker into narrow dynamic EQ bands at selected harmonics. Fade correction out on uncertain estimates. | A moving whistle subsides without dulling unpitched attacks. |
| Hybrid room | Use a measured response for early reflections and a tunable reverb for late decay. Match energy around the crossover in time. | The room keeps its apparent size as the tail grows longer. |
| Rhythmic spectral capture | Capture a spectrum on selected onsets, transpose held bands to a chord and send alternating bands to tempo delays. | A drum loop generates a pitched accompaniment that changes on cue. |

## Audio restoration

Start with records, tape transfers and field recordings. Let users switch
between the original, the repaired copy and the difference at the same
playback position. If the difference contains snare hits, consonants
or the ends of notes, the repair is taking too much away.

### What enge can do today

- [ClickReducer](../enge/click_reducer.py) replaces an isolated one-sample
  spike with the average of its neighbors when they agree closely. A pop
  spanning several samples can pass straight through.
- [SpectralDenoiser](../enge/spectral_denoiser.py) attenuates quiet spectral
  components using one fixed noise magnitude across frequencies. It cannot
  learn the noise spectrum of a particular record or tape.
- [High-pass and notch filters](../test/test_restoration.py) can reduce DC,
  low rumble and steady hum at known frequencies.

### Prioritize clicks, pops and surface noise on records

1. **Repair short clicks and longer pops.** Predict the waveform from clean
   audio on both sides. Mark the full damaged interval per channel, including
   any short ringing after the spike. Blend forward and backward predictions
   across short gaps. Send long or uncertain gaps for review. Let the user
   move the boundaries or mark a missed pop by hand.
2. **Reduce crackle.** Look for clusters of small impulses against the local
   background. Give crackle its own sensitivity so a quiet passage can be
   cleaned without lowering the pop threshold for the whole side. Protect
   repeated musical attacks, especially brushes, picks and piano hammers.
3. **Learn steady surface noise and tape hiss.** Estimate noise by frequency
   from a selected lead-in, pause or room-tone interval. Exclude clicks from
   the estimate. Smooth attenuation across time and frequency, cap the cut
   and listen for watery artifacts in quiet decays.
4. **Recover mono discs from stereo transfers.** Align the channels and
   match their levels. Where one groove wall is damaged, favor the cleaner
   channel with a short crossfade. Require the user to confirm a mono source
   and select the appropriate sum or difference for the groove format.

For a first offline workflow, remove isolated damage, estimate the remaining
noise from a user selection, then preview a quiet passage and a loud one
before processing the whole side. Allow each pass to be bypassed separately.

### Further repairs

- **Drifting hum and buzz.** Track a fundamental and its harmonics from a
  marked noise interval. Hold the estimate when a bass note crosses it.
- **Local spectral repair.** Mark a squeak or whistle in time and frequency.
  Interpolate from surrounding audio or an aligned second channel. Preserve
  samples outside the selected interval and its visible crossfades.
- **Clipping and dropouts.** Mark flat peaks and missing spans separately.
  Estimate short clipped peaks from their slopes. For longer gaps, offer an
  aligned alternate transfer and flag gaps with no credible replacement.
- **Tape speed and azimuth.** Estimate wow and flutter from a pilot tone or
  stable reference. Show the speed curve before resampling. Separately
  estimate interchannel delay on shared material and audition mono
  compatibility before applying a tape-head alignment correction.

### Verify and document each repair

Keep the original untouched. Export the repaired copy with the processing
record described below. Include source frame ranges, channels, noise-profile
selections and which spans were reconstructed. Distinguish observed defects
from estimated replacement audio in any forensic report.

Test on clean speech, percussion and sustained music with known defects
added. Measure missed defects, false detections and error against the clean
recording. Check local repairs leave unselected samples unchanged after
latency compensation. Put a pop across a block boundary and restore mid-pop.
Compare the result with uninterrupted rendering. Use blind listening on real
transfers to catch lost detail that synthetic tests miss.

## Analysis, research and exchange

- **Review long recordings.** Build a multiresolution waveform and
  spectrogram index in one bounded-memory pass. Link dropout, clipping,
  abrupt spectral change and repeated-audio candidates to original frame
  ranges. Let reviewers annotate, reject and export observations. A flagged
  discontinuity alone cannot establish that a recording was edited.
- **Keep a reproducible processing record.** Save input hashes, channel
  order, sample rates, calibration, software versions, settings, seeds and
  every edit's source coordinates alongside a derivative. Export measurements
  as CSV and the processing record as JSON. Leave originals untouched.
- **Run blind listening comparisons.** Prepare randomized, level-matched
  A/B/X trials with a shared loop range and synchronized switching. Keep the
  answer key separate from the playback cues. Export trial order and responses
  so a researcher can repeat the session or analyze it in a notebook.
- **Exchange edits with a DAW.** Start with aligned Broadcast WAV stems,
  time references and cue markers. Round-trip a session through REAPER and
  check the imported starts against the original frame positions. Add an
  OpenTimelineIO adapter for cut lists if users need editable clip placement.
- **Work with microphone arrays.** Extend pairwise delay measurement to a
  known mic geometry. Steer a delay-and-sum beam toward a chosen direction
  and compare it with each original channel. Use the same geometry to
  audition alternative arrays on synthetic sources.
- **Use measured spatial responses.** Import a SOFA dataset for headphone
  monitoring. Start with fixed source directions and paired convolution.
  Then interpolate moving positions and compare a virtual loudspeaker mix
  with the ordinary stereo fold-down.

## Suggested first release

Ship two small host-side tools together. Compare a pair of takes for delay
and polarity, then measure each take and the aligned difference. Return
arrays and frame-indexed observations usable in a notebook or editor.
This gives musicians a mic check, engineers a null test and researchers a
repeatable comparison before any new score or live engine work.

## Additional work beyond the prompt

None.
