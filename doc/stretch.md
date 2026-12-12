# Stretch a recording

Rubber Band is optional. From the checkout, install a C++ compiler and
libclang, then build with the feature enabled. This build includes GPL
licensed code. See the [distribution notice](https://github.com/rec/enge/blob/main/third_party/RUBBERBAND-NOTICE.md).

```sh
uv sync --frozen --no-editable --reinstall-package enge --config-settings-package enge:build-args=--features=rubberband
```

Run examples with `uv run --no-sync python -I` to use the installed build.

## Change duration without changing pitch

Start with the 48 kHz stereo `sound` array from [your first note](first-note.md).
A duration ratio of 1.5 turns one second into one and a half seconds.
A pitch ratio of 1 keeps the original pitch. Use 2 for an octave up.

```python
from enge._native import rubberband_stretch

longer = rubberband_stretch(sound, ratio=1.5, pitch=1.0)
```

Use finite, contiguous float64 audio at 48 kHz. Leave memory for the
complete output.

## Fit a sample to a beat

On a forward one-shot uFor slot, set the length in beats and optionally
protect the attack in native sample frames.

```toml
stretch_beats = "3/2 beats"
preserve_attack_frames = 240
```

Pass the same `tempo_map` to `prepare_trace` and `OfflineSampler`. Timing
starts after any onset delay. The attack plays at the note's pitch and
counts toward the target length. Leave room for the rest of the slice.
Use fixed tuning and a slice without loops, repeats or offsets.
Live playback does not support stretched slots.

## Process blocks

For a finite recording delivered in blocks, use
`enge.rubberband.RealtimeRubberBand`. Account for startup silence.
After the source ends, pass empty blocks with the same channel count until
`complete` is true. Call `close()` on the creating thread if you stop early.
