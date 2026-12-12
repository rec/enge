# Play the synth instruments

Start with a uFor instrument score. Each example below builds a score
for stereo playback at 48 kHz. You can play it live, render it offline or
save it with the settings and audio data needed to play it again.

Play a four-way mix of sines and move to the lower left corner after
half a second. Listen for the upper harmonics to drop out.

```python
from pathlib import Path

from ufor.events import ControlChange, Trigger

from enge import instruments, synth

score = instruments.vector()
Path("vector.json").write_text(score.model_dump_json(indent=2))
events = [
    Trigger(tick=0, ordinal=0, part="main", trigger_id="a", key=69, pitch_hz=440),
    ControlChange(tick=24000, ordinal=1, part="main", scope="part", control="x", value=0),
    ControlChange(tick=24000, ordinal=2, part="main", scope="part", control="y", value=0),
]
actions = synth.prepare_trace(score, events, seed=12).actions
player = synth.OfflineSynth(synth.prepare(score), backend="native")
audio = player.advance(list(actions), 0, 48000)
```

`audio` contains 48,000 frames with left and right channels. For
[live playback](live.md), use the same score and actions with
`synth.PersistentSynth`. For the measured strike below use the noise
player instead.

When starting a chord, allow room for the initial controls of every
note. The [eight-note test](../plan/new-engines.md#playback-measurements)
uses `action_capacity=256` for both `PersistentSynth` and
`NativeLiveEngine`. The default 64 entries were too few for eight
simultaneous bowed notes.

## Move between four sounds

In `instruments.vector()`, each axis runs from 0 to 1. The bottom row
has the fundamental and its octave. The top row has the third and fourth
harmonics. At the centre, each contributes a quarter of its signal.
Moving away from a corner leaves its oscillator running.

For four different timbres, supply a list of equally long single cycles
and a list of mono samples at 48 kHz. Give the original pitch of the
sample in Hz. For example, with a mono NumPy recording of A3 and two
cycles extracted from it, use
`instruments.vector(cycles.tolist(), recording.tolist(), reference_hz=220)`.
The corners now play a sine, a wavetable, overlapping grains and noise.
The vertical control scans the table and the horizontal control chooses
where grains start. Freezing the launch position lets each grain finish.
The score embeds both recordings, so large samples increase the file size.

## Bend a sine or move its breakpoints

Use `instruments.phase_distortion()` for a bass sound. Move `shape` to
change where the sine crosses zero, then reduce `depth` to bring back
the original waveform. Raise `curve` to move the breakpoint in sync
with each cycle and round the straight sections of the phase curve.
Raise `resonance` to sweep from the fundamental
to the eighth harmonic. In a [modular patch](modular.md), the
`phase_distortion` module takes a `breakpoint` strictly between 0 and 1
and a `resonance` from 1 to 16. Sharp bends and high harmonics can alias.

At 48 kHz, the default bend produced an alias level of −63 dB at 240 Hz
and −23 dB at 4,800 Hz. At either end of the example's `shape` control,
the levels were −47 dB and −18 dB respectively. These measurements
compare the RMS difference with a band-limited version of the same
waveform, relative to that reference. They use full depth, no curve
modulation and the fundamental alone. For a cleaner high register,
move `shape` towards 0.5 or reduce `depth`.

Use `instruments.stochastic()` to start with a triangle. Set `amplitude`
and `timing` to zero before playing for an unchanging tone. Raise them
to vary the heights and spacing of the breakpoints on successive cycles.
Turning them back down holds the current shape. Try
`instruments.stochastic(points=8, free=True, gaussian=True)` to let
the period drift as well. Use the same performance and seed to replay it.

## Play a recording of a strike

Start with a mono array called `strike` at 48 kHz. Trim the leading
silence and keep at least 150 ms from the attack.

```python
from enge import modal, noise

modes = modal.fit_modes(strike)
score = instruments.struck(modes, reference_key=69)
player = noise.OfflineNoise(noise.prepare(score), backend="native")
```

Inspect the frequencies, gains and decay times in `modes` before saving
the score. If the fit is empty, try a more isolated strike with a longer
decay. A short noise burst excites the measured modes. The original
recording can stay on the host. Use `ufor.synth_trace.prepare` on
`score.body` to prepare a performance for this player. Play key 69 for
the original pitches. Per-note `pressure` shortens the decay and
`bend` ranges from −1 to 1 for two semitones in either direction.

## More instruments

- [Strike a bell, marimba or drum](resonators.md) or sustain it with friction.
- [Pluck, bow or blow a waveguide](waveguide.md) and couple strings through a body.
- [Mix partials and sing vowels](additive.md) with a bank of oscillators.
- [Freeze a spectrum or scan a vibrating ring](spectral-voice.md).
