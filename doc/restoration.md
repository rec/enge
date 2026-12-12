# Repair a recording

Use floating-point audio at 48 kHz with one column per channel. Keep the
original. Listen to the removed sound before accepting a repair.
[Review a long recording](review.md) to locate possible damage.
[Compare the original and the repair](audition.md) on the same loop.
For wow, flutter or channel delay, see [Correct a tape transfer](tape.md).
When finished, [export the repair and its processing record](processing-record.md).

## Clicks and pops

```pycon
>>> import numpy as np
>>> from enge.restoration import find_pops, repair_pops, Span
>>> original = np.zeros((48000, 2))
>>> original[1000:1012, 0] = 0.6
>>> selections = find_pops(original)
>>> repaired, review = repair_pops(original, selections)
>>> removed = original - repaired
>>> len(review)
0

```

Inspect the selections first. Replace a boundary or mark a missed pop with
`Span(channel=0, start=1000, stop=1012)`. Channels start at zero and the
stop frame is excluded. Remove selections that contain musical attacks.

Spans longer than 2 ms or with unreliable predictions stay unchanged in
`review`. Repaired samples are estimates. For a preview, pass the same
original and selections with `start_frame` and `stop_frame`.

## Quiet crackle

After repairing pops, look for irregular clusters of tiny impulses. Lower
the crackle threshold to pick up quieter ticks. Check each cluster against
the music before accepting it.

```pycon
>>> from enge.restoration import find_crackle
>>> ticks = find_crackle(repaired, threshold=0.004)
>>> cleaned, uncertain = repair_pops(repaired, ticks)

```

## Clipping and dropouts

Review `clipping` and `dropouts` separately. Remove intentional silence
from the selections. Pass a time- and level-matched second transfer as
`aligned` to fill longer gaps. Leave headroom for reconstructed peaks.

```pycon
>>> from enge.restoration import find_losses, repair_losses
>>> take = np.sin(np.arange(48000)[:, None] * 0.1)
>>> clipped = np.clip(take, -0.98, 0.98)
>>> losses = find_losses(clipped)
>>> restored, review = repair_losses(clipped, losses, aligned=take)

```

## Surface noise and tape hiss

Select a pause with only the noise you want to remove. Here the first
quarter second is quiet. Listen to a loud passage and a quiet decay before
processing the full recording. Lower `maximum_cut_db` if notes sound watery.

```pycon
>>> from enge.restoration import learn_noise, reduce_noise
>>> profile = learn_noise(cleaned, 0, 12000)
>>> preview = reduce_noise(cleaned, profile, start_frame=24000, stop_frame=36000)
>>> result = reduce_noise(cleaned, profile, maximum_cut_db=6)
>>> removed = original - result

```

Skip any pass by using its input for the next step. Pass the original
channel order when reusing a profile.

## Drifting hum and buzz

Select at least half a second of hum without music. Use the mains frequency
of the original recording. Listen to the removed sound for bass notes.

```pycon
>>> from enge.hum import remove_hum
>>> t = np.arange(48000) / 48000
>>> buzz = np.cos(2 * np.pi * 50.1 * t)[:, None] * 0.02
>>> quiet = remove_hum(buzz, 0, 24000, mains_hz=50)

```

## Remove a local whistle

Select the affected channel and frequency range. Leave at least 1,536 clean
frames on each side, or pass an aligned channel as `reference_channel`.
The default 96-frame fades are inside the selection.

```pycon
>>> from enge.restoration import repair_band
>>> region = Span(channel=0, start=12000, stop=16000)
>>> fixed = repair_band(result, region, 3600, 3900)

```

## Recover a mono disc

Confirm the disc is mono and choose `"sum"` for a lateral groove or
`"difference"` for a vertical groove. Estimate the offset on a passage
with clear shared sound. Mark damage in the original stereo transfer.

```pycon
>>> from enge.alignment import estimate_alignment
>>> from enge.restoration import recover_mono
>>> left = np.random.default_rng(42).normal(0, 0.1, 48000)
>>> transfer = np.column_stack([left, 0.8 * np.roll(left, 3)])
>>> match = estimate_alignment(*transfer[:12000].T)
>>> mono = recover_mono(transfer, match, confirmed_mono=True, groove="sum",
...                     damage=[Span(channel=1, start=23000, stop=23050)])

```

The output follows the left channel's timing and level. If the measured
polarity disagrees with the groove, check the transfer wiring and selection.
