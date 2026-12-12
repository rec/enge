# Correct a tape transfer

## Wow and flutter

Use an isolated, continuous pilot recorded alongside the programme at
48 kHz. Supply its intended frequency. Inspect the speed ratios first.
A ratio of 1.01 means the tape played 1% fast during that interval.

```pycon
>>> import numpy as np
>>> from enge.tape import measure_speed
>>> t = np.arange(48000) / 48000
>>> pilot = np.cos(2 * np.pi * 3030 * t)
>>> curve = measure_speed(pilot, pilot_hz=3000)
>>> round(float(curve.speed_ratios.mean()), 3)
1.01
>>> transfer = np.sin(2 * np.pi * t[:, None] * [444.4, 888.8])
>>> corrected = curve.correct(transfer)

```

Resample all channels together. The duration may change. Save
`curve.model_dump_json()` to retain the mapping to the original frames.

## Check head alignment

Choose a passage with sound common to both channels. A positive delay means
the right channel arrived late. Compare the two mono previews before using
the corrected stereo copy. Keep intentional stereo delays.

```pycon
>>> from enge.alignment import estimate_alignment
>>> left = np.random.default_rng(42).normal(0, 0.1, 48000)
>>> right = np.roll(left, 3) * 0.8
>>> alignment = estimate_alignment(left, right)
>>> alignment.delay_frames
3.0
>>> adjusted = alignment.align(right, timing_only=True)
>>> before, after = (left + right) / 2, (left + adjusted) / 2
>>> stereo = np.column_stack([left, adjusted])

```

This corrects a constant timing offset. A digital shift cannot recover
high frequencies lost during playback.
