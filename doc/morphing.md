# Morph between scenes

Use one pedal to brighten every held note while lowering the instrument
level. Run this example from the enge checkout with the noise score.

```pycon
>>> from pathlib import Path
>>> from ufor import audio_effects
>>> from ufor.synth import SynthInstrumentScore
>>> from enge import effects, live, morphing, noise, synth
>>> score = SynthInstrumentScore.model_validate_json(
...     Path("conformance/noise-instrument.json").read_text())
>>> main = audio_effects.GraphInput(name="main", channels=["left", "right"],
...     source=audio_effects.MainStream())
>>> graph = effects.serial_graph(audio_effects.AttachmentScope.instrument,
...     main, [audio_effects.Gain(name="trim", gain_db=0)], 512, owner="wind")
>>> trim = effects.prepare(graph, 48000)

```

Capture just the two settings you want to move. The first scene uses
the score and insert defaults. The second opens the filter and cuts 12 dB.

```pycon
>>> from ufor.morphing import Morph, ControlTarget, InsertTarget
>>> targets = [
...     ControlTarget(name="brightness", scope="trigger", control="color"),
...     InsertTarget(name="level", processor="trim", parameter="gain_db", unit="db")]
>>> first = morphing.capture_scene(targets, score, trim)
>>> pedal = Morph(owner="wind", control="pedal", targets=targets,
...     scenes=[first, {"brightness": 1, "level": -12}])
>>> pedal.values(0.5)
{'brightness': 0.5, 'level': -6.0}

```

## Play and record

Keep pedal events separate from the note trace. Send both batches for
the same frame interval to the [live engine](live.md).

```pycon
>>> import numpy as np
>>> from ufor.events import ControlChange, Trigger
>>> note = Trigger(tick=0, ordinal=0, part="main", trigger_id="a", key=60)
>>> trace = synth.prepare_trace(score, [note], seed=0)
>>> move = ControlChange(tick=240, ordinal=0, scope="instrument",
...     control="pedal", value=0.5)
>>> take = morphing.record_positions(pedal, [note, move])
>>> inserts = {"wind": trim}
>>> player = morphing.ScenePlayer(pedal, {"wind": score}, inserts)
>>> source = noise.PersistentNoise(noise.prepare(score), voices=4)
>>> engine = live.NativeLiveEngine({"wind": source}, 512, instrument_effects=inserts)
>>> notes, changes = player.advance(trace.actions, take, 0, 512)
>>> block = np.empty((512, 2))
>>> engine.advance_into({"wind": notes}, [], 0, 512, block,
...     instrument_effect_actions={"wind": changes})
>>> morphing.print_lanes(pedal, take)["level"]
[(0, 0.0), (240, -6.0)]
>>> engine.close()

```

Save the take to replay it with edited scenes. Use `print_lanes` for
individual frame and value pairs. To automate the pedal, supply
`generator_positions("pedal", lfo, 48000, start, end)` from the
`morphing` module with a seconds-clock envelope or LFO in [0, 1].

Each position holds until the next event. New notes start at that
position. Retired notes keep their last trigger value through release.
The insert affects the whole instrument. Leave selected controls and
parameters out of other automation. Save and restore the player and
engine snapshots at the same frame.

For an XY pad, set `y_control` and supply four scenes in order 00, 10,
01, 11. Use `rule="log"` for Hz, `"equal_power"` for a native mono pan
control and `"mute"` for a linear amplitude fade to zero.

## Switch sends without cutting off echoes

Prepare two [effects graphs](effects.md) with matching channels and
sample rates. Start each with a delay or reverb at `mix=1`. Process
blocks on the host with one position per frame.

```python
from enge.wet_returns import WetReturns

returns = WetReturns(delay, reverb)
output = returns.advance(block, np.linspace(0, 1, len(block)))
```

The output includes one dry signal delayed by `returns.latency_frames`.
Both effects keep ringing when you reverse. For a one-way change, set
`tail_frames` to the number of frames to keep the first return after
the position reaches 1. Hold at 1 thereafter. Feed silence to hear the tail.
