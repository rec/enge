# Measure a recording and use it as a control

Use 48 kHz floating-point arrays with one column per channel. The examples
below run in order. All measurements are digital. To infer sound pressure
you would also need a calibration for the microphone and recording chain.

## Check a take

Start with a stereo tone whose peak level on each channel is −23 dBFS.

```pycon
>>> import numpy as np
>>> from enge import delivery
>>> t = np.arange(192000) / 48000
>>> tone = np.sin(2 * np.pi * 1000 * t) * 10**(-23 / 20)
>>> take = np.column_stack((tone, tone))
>>> report = delivery.measure(take)
>>> round(report.integrated_lufs, 1)
-23.0
>>> report.clipping, report.silence
([], [])

```

For integer PCM WAVs, pass a path to `delivery.measure_wav` or pass a
directory to `delivery.measure_folder` for one report per WAV. The meter
accepts mono and stereo. Each channel reports mean DC offset, absolute
sample and true peaks in linear units and their frame positions. True
peaks use fourfold interpolation and may fall between samples.
`report.true_peak_dbtp` gives the highest peak across channels.

Clipping marks flat extrema of at least two samples at or above 0.98 in
magnitude. Silence marks runs of at least four exact zeros. These are
places to inspect. A zero run can be an intentional pause. Channels and
frames start at zero and the stop frame is excluded.

For a live feed, pass consecutive blocks to `Meter.feed` outside the audio
callback. Read `meter.channels` and `meter.integrated_lufs` during capture.
The peak interpolator needs 24 frames of lookahead. Finish once to include
the last partial block in the peak and defect checks.

```pycon
>>> meter = delivery.Meter(2)
>>> for start in range(0, len(take), 511):
...     updates = meter.feed(take[start:start + 511])
>>> meter.finish() == report
True

```

Each reading ends on a 100 ms boundary and carries the preceding 400 ms
momentary and 3 s short-term loudness in LUFS. Incomplete windows and
silence have no level. Integrated loudness uses gated 400 ms windows.
Loudness range in LU uses the gated short-term distribution. See
[ITU-R BS.1770-5](https://www.itu.int/rec/R-REC-BS.1770-5-202311-I/en),
[EBU Tech 3341](https://tech.ebu.ch/docs/tech/tech3341.pdf) and
[EBU Tech 3342](https://tech.ebu.ch/docs/tech/tech3342.pdf).

## Choose a delivery gain

```pycon
>>> plan = delivery.plan([report], target_lufs=-18, ceiling_dbtp=-1)
>>> round(plan.gain_db), plan.exceeds_ceiling
(5, False)
>>> output, measured = plan.apply(take)
>>> round(measured.integrated_lufs, 1)
-18.0

```

For an album, supply all reports together. The plan pools the loudness
windows and uses the highest true peak across tracks. Apply the same plan
to each original. For a new file, use `plan.export(take, Path("take.wav"))`
with `Path` from `pathlib`. It returns measurements of the PCM32 file.

Check `plan.projected_dbtp` before applying gain. If it exceeds the ceiling,
lower the loudness target or pass `limit=True` to apply or export. This
enables linked lookahead limiting and a final gain reduction if interpolated
peaks still exceed the ceiling. Check the delivered loudness. Limiting can
change the balance between tracks.

## Compare two transfers

For two recordings of the same signal, choose matching mono passages.
The comparison estimates gain, polarity and delay, then measures each
original and the aligned difference. The difference starts at
`comparison.start` on the reference timeline. Padding is excluded.

```pycon
>>> original = np.random.default_rng(42).normal(0, 0.05, 48000)
>>> other = -0.5 * np.roll(original, 7)
>>> comparison, difference = delivery.compare(original, other)
>>> comparison.alignment.delay_frames, comparison.alignment.inverted
(7.0, True)
>>> bool(np.max(np.abs(difference)) < 1e-10)
True

```

Silence and periodic tones can give ambiguous delays. Choose a passage
with distinct attacks. For [A/B playback](audition.md) of already aligned
audio, `delivery.matched_audition(take, output)` attenuates the louder
version to match integrated loudness. Use its `read` method to switch cues.
Blind ABX trials have their own RMS matching.

## Capture an impulse response

Measure one path at a time. Have the host play the entire stimulus and
record the same frame range, including the silent tail. The default has
a timing pulse at frame 480, a five-second exponential sweep with fades
starting at frame 5280, and two seconds for decay. Keep the recording
unclipped and allow enough tail for both latency and reverberation.

Here a simulated path adds a direct sound and one reflection.

```pycon
>>> from enge.response import Sweep
>>> sweep = Sweep()
>>> sent = sweep.stimulus()
>>> received = 0.6 * np.roll(sent, 120) + 0.2 * np.roll(sent, 3000)
>>> raw = sweep.recover(received)
>>> raw.arrival_frame
120
>>> direct = raw.window(120, 2500, fade_out=240)
>>> response = direct.spectrum(48000)
>>> round(float(response.magnitude[1000]), 2)
0.6
>>> room = direct.convolution()

```

With a simultaneous loopback use `sweep.recover(received, reference=loopback)`
to measure delay relative to that channel. Both arrays must be mono and
match the stimulus length. The inverse is regularized to reduce noise
amplification. Interpret the spectrum inside the excited band. For a custom
analysis, `sweep.inverse()` returns a circular inverse at the capture length.

Keep `raw.samples` for later edits. Arrival marks the first sample above
both a tenth of peak and six times the RMS of the final tenth. An earlier
weak path can be missed. Compare microphone positions with matching
windows. Trimming the start also removes the corresponding phase delay.
The spectrum includes frequency in Hz, linear magnitude, unwrapped phase
in radians and group delay in frames. Phase and delay are undefined at
spectral nulls.

For a band estimate, inspect `raw.decay(500, 1000)` before trimming.
It reports tail noise RMS and a 60 dB decay time extrapolated from the
−5 to −25 dB slope of backward-integrated energy. Short, noisy or poorly
fitted decays return `None`. This is a diagnostic estimate.

Use `room` with [enge's effect renderer](effects.md) and a mono input
named `main`. The impulse is supplied in memory. Allow for the partition
latency in `room.latency_frames` and feed enough silence to hear the tail.

## Drive an instrument from a recording

Choose a channel and name the frequency bands you want. Reload the result
from JSON without analyzing the recording again.

```pycon
>>> from enge.features import Band, Features, extract
>>> analysis = extract(take, channel=0, bands={"voice": Band(low_hz=300, high_hz=3000)})
>>> saved = analysis.model_dump_json()
>>> tracks = Features.model_validate_json(saved)
>>> round(tracks.pitch_hz.values[50])
1000
>>> events = tracks.amplitude.controls("color", 0, 0.1, part="main",
...                                    trigger_id="note", first_ordinal=1)
>>> events[1].tick, events[1].scope
(480, 'trigger')

```

For the [noise instrument](../conformance/noise-instrument.json), trigger
`note` in part `main` at frame zero with ordinal zero. Include these events
after the trigger in the performance passed to `ufor.synth_trace.prepare`.
The trigger's `color` control opens the filter as amplitude rises. Omit
both addresses for an instrument control or supply only the part for a
part control. Give simultaneous events distinct ordinals.

Tracks carry frame numbers and values. Use `track.sample(frames)` to
interpolate within observed passages. A missing pitch stays null in JSON
and returns NaN when sampled. To send a track with gaps as control changes,
choose a normalized value for those gaps, for example
`tracks.pitch_hz.controls("pitch", 100, 800, gap=0)`. The two bounds map to
zero and one. Values outside them are clamped. These events hold until the
next change, subject to the instrument's control smoothing.

- `onsets` gives candidate attack frames. `amplitude` is RMS over each
  10 ms block and `transient` is the positive increase in block peak.
- `momentary_lufs` uses the meter's 100 ms clock for the selected channel.
- `pitch_hz` and `confidence` describe one periodic voice. Use a solo line.
- `centroid_hz` is the power-weighted mean frequency. `brightness` is
  the fraction of power at or above 2 kHz. `energy["voice"]` is mean-square
  energy in the requested band.
- `flux` measures positive changes in spectral magnitude. `harmonicity`
  is the fraction of power near pitch harmonics. `noisiness` is spectral
  flatness, the geometric mean of bin powers divided by their arithmetic mean.

Pitch and spectrum use centered 2,048-frame windows every 10 ms with zero
padding at the ends. These tracks are intended for offline analysis.
