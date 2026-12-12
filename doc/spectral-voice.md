# Freeze a recording or scan a vibrating ring

These instruments produce a uFor synth score. Use it with
[`OfflineSynth` or the live synth](instruments.md). Each note keeps its own
position and phase.

## Play a frozen sound

Start with a short mono recording of a sustained vowel. If you have a
bowed note at the same pitch, use it for the second sound. For A3 at
48 kHz, pass the decoded samples as one-dimensional NumPy arrays.

```python
from enge.spectral_voice import spectral_instrument

score = spectral_instrument(vowel, 220, morph=bowed_note)
```

Hold A3. Move the part control `position` from 0 to 1 to travel through
the recording. Leave it still to hold one spectrum. Play A4 to double
the pitch while staying at the same point. Increase `morph` to move from
the vowel to the string. The second recording is optional. Omitting it
also removes the morph control.

Supply at least 1,280 samples per recording. Use `sample_rate` for source
audio at another rate. The saved score contains the measured spectra,
so keep recordings short. At 48 kHz, one second needs about 280,000
numbers. The instrument plays at 48 kHz.

The `spectral` module reads 1,024-sample windows spaced 256 samples
apart. Analysis uses the phase change between adjacent windows to
measure frequencies between bins. Playback starts at the second window
and fades in as four windows overlap. A change of position, pitch or
morph takes effect at the next hop. The voice's release fades out the
overlapping windows together.

In a [modular patch](modular.md), set `tilt` from −1 to 1 to favour low
or high bins. Set `phase_speed` from 0 to 2 to vary phase advance while
leaving the bin mapping alone. At 1, phase follows the transposed
frequency. Large transpositions can alter the level and colour as bins
merge or move beyond half the sample rate.

## Play a vibrating ring

```python
from enge.spectral_voice import scanned_instrument

score = scanned_instrument()
```

Play a chord. Each key sets the speed of a scan around eight moving
masses. The ring itself changes shape 200 times per second, regardless
of pitch. Raise `tension` for faster motion or `damping` to settle the
ring sooner. Set tension to zero before the note to hear the starting
shape as a fixed waveform.

To design another `scanned` module, give `shape` the starting displacements
and `frequency_hz` the scan rate. Keep the mean displacement at zero to
avoid a constant offset. The default scan visits each mass in order.
For example, use `shape=[1, -1, 0]` and `path=[2, 0, 2, 1]` at zero tension
for a triangle wave. The scan interpolates between neighbours and wraps
from the final index to the first.

Set `mass` between 0.25 and 4 and `tension` and `damping` between 0 and 1.
Send a short pulse to `input` to strike the first mass. Input samples
add up over a model tick, so keep longer drives quiet. The ring spreads
the opposite displacement evenly to preserve its mean.
