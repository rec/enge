# Play a sound one partial at a time

Start with three sine waves an octave apart. Use this score with the
[offline or live synth](instruments.md).

```python
from enge import additive

score = additive.drawbars()
```

Play A3. The part controls `one`, `two` and `four` set the gains at 220,
440 and 880 Hz. Lower `one` to zero and the note sounds an octave higher.

## Change the sound as you play

Give each partial a number. Keep the same number for both ends of a
morph so the oscillator keeps running even when its gain reaches zero.

```python
from enge.additive import Tone

score = additive.instrument({
    1: Tone(ratio=1, gain=0.4),
    2: Tone(ratio=2, gain=0.25, end_gain=0),
    3: Tone(ratio=3, gain=0.1, end_ratio=3.08, drift_cents=4),
    4: Tone(ratio=4.2, gain=0, end_gain=0.15),
})
```

Hold a chord and raise `morph` from 0 to 1. The second harmonic fades out,
the third moves sharp and a new inharmonic partial appears. `odd` and
`even` adjust groups by partial number. `tilt` at 0.5 leaves the balance
unchanged. Lower it to favour the smaller numbers.

`ratio` multiplies the played frequency. Set `phase` in cycles and
`detune_cents` for a fixed offset. `drift_cents` sets the amount of
independent, seeded pitch drift. For a separate contour per partial,
pass a uFor `Envelope` to `amplitude` or `pitch`. Amplitude multiplies the
gain and a pitch value of 1 raises the partial by one semitone. Partials
fade away between 45% and 50% of the sample rate.

To start from a recording, pass at least 8,192 mono samples at 48 kHz
to the existing partial analyser. Pick a frame in the held part of the
note and supply the recorded pitch in Hz.

```python
from enge.partials import analyze

tracks, residual = analyze(recording)
tones = additive.profile(tracks, reference_hz=220, frame=4096)
score = additive.instrument(tones)
```

This takes the level and phase at that instant and numbers the tracks
from the lowest frequency upwards. Keep the residual and original tracks
for sample playback if you need the noise and changing attack.

## Sing a vowel

Play `additive.vowel()` and move `vowel` through 0, 0.5 and 1 for “ah”,
“ee” and “oo”. Turn up `aspiration` for breath noise. Three formant
filters follow the vowel while the sixteen harmonics follow the note.
For a choir, play several slightly detuned notes together.

To colour another source, feed its signal to the `input` of a `formant`
module. Set the centre with `frequency_hz` and the width with
`bandwidth_hz`. The gain at the centre is one. Mix several filters
in parallel to give the sound more than one peak.
