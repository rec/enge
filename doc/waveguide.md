# Play a string or wind instrument

A waveguide sends a wave through a delay line and feeds the returning
wave back to the point where you excite the instrument. A pluck gives it
one impulse. A moving bow or a steady breath keeps supplying energy.

Use the returned uFor score with [the synth player](modular.md). Hold
the A below middle C and sweep the per-note `speed` control from 0.6
to 0.9. The flute should jump to its second register.

```python
from enge.waveguide import instrument
from ufor.modular import WaveguideModel

flute = instrument(WaveguideModel.FLUTE)
```

The five examples share a `waveguide` module. The table describes the
controls of the example scores. All run from 0 to 1.

| Model | Gesture to try |
| --- | --- |
| `pluck` | Compare `position` at 0.25 and 0.5. At the midpoint the two travelling waves largely cancel the even harmonics. |
| `bow` | Start at `speed` 0.8, lift the bow at 0.5 and reverse at 0.2. Change `pressure` to vary friction. |
| `reed` | Use `speed` for breath and move `pressure` from 0.5 to 1 to sharpen the note. `position` changes the reed opening. |
| `flute` | Use `speed` for air speed and `pressure` for jet strength. Increasing `position` raises the speed needed to overblow. |
| `brass` | Keep `speed` steady and increase lip tension with `pressure`. Listen for register changes at 0.4 and 0.75. `position` adjusts the lip opening. |

Raise `damping` to lose upper harmonics more quickly. `stiffness` spreads
the upper partials while keeping the delay tuned at the fundamental.
The wind examples use simplified nonlinear drivers with selected registers.
They model the interaction of a returning wave with a driver. The register
thresholds and control ranges are musical choices.

Feed a pitch from 20 Hz through one eighth of the sample rate into
`frequency_hz`. At 48 kHz this covers MIDI keys 16 through 114 in equal
temperament with A4 at 440 Hz. A pitch bend outside the range silences
that voice and reports a [modular fault](modular.md#play-from-a-keyboard).
Supply impulses, signed bow velocity or
breath at `drive` in the range −1 to 1. `decay_seconds` sets the nominal
time to lose 60 dB in the undamped passive loop. The playing examples
use 3 seconds. Damping and the voice's release can shorten the sound.

At 48 kHz, the [string tuning test](../test/test_waveguide.py) checks
nine plucks from 20 Hz through 6 kHz. With damping and stiffness at zero,
the largest observed pitch error in the Python reference was below
0.001 cent. At 880 Hz, changing stiffness from 0 to 1 moved the third
partial from 2,640 to 2,660 Hz while the fundamental stayed at 880 Hz.
These measurements apply to settled notes. A moving delay line changes
the pitch of waves already in flight.

## Hear one string excite another

The [continuous patch](modular.md#keep-a-patch-running) below keeps two
strings and a shared soundboard alive between strikes. Strike just the
first string and lower its damper after a quarter of a second. Listen to
the second output on its own. Set `coupling` to zero and repeat to hear
the difference.

```python
import numpy as np
from enge.modular import render_stream
from enge.waveguide import coupled_strings

score = coupled_strings(end_frame=48000)
pick = np.zeros(48000)
pick[0] = 1
gate = np.ones(48000)
gate[12000:] = 0
audio = render_stream(
    score, 48000, {"first": pick, "second": np.zeros_like(pick)},
    controls={"first": gate, "coupling": np.ones_like(pick)},
)
second = audio["second"]
```

Each input takes a strike signal between −1 and 1. Each control of the
same name sets how freely that string rings. Both strings hear the
previous sample of the `body` output. Save a single stream checkpoint to
preserve both delay lines, the soundboard and the pending return.
