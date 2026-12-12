# Play a resonant body

Strike a bell, a marimba or a drum. Each example combines several
resonances, called modes. You can excite the same body once, rub it
continuously with noise or drive it with a sine at the note frequency.

```python
from enge.resonators import instrument

drum = instrument("drum")
bell = instrument("bell", "sine")
marimba = instrument("marimba", "friction")
```

Play these uFor scores as [modular voices](modular.md). Set the drum's
per-note `position` to 0 for a centre strike or 1 for the edge. The edge
excites two modes that are silent at the centre. Moving the control after
the strike leaves the ringing tone alone. On the sustained examples you
can hear the excitation change as you move.

Increase `damping` from 0 to 1 to shorten the sound, especially the
higher modes. Move `size` from its default 0.5 to 1 to lower the whole
body by an octave. At 0 it sounds an octave higher. Releasing the key
stops the exciter and the voice fades over 1.5 seconds.

To build a body of your own, wire a signal to the `input` of each
`modal_resonator`. Set `frequency_hz` to the mode's pitch and
`decay_seconds` to the time a strike takes to fall by 60 dB. Scale the
input to each mode before summing their outputs. A mode reaching half
the sample rate loses its stored energy. It needs fresh excitation to
sound again.
