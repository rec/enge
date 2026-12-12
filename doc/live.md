# Stream live audio

Give each engine fresh sources. Keep the engine alive between blocks so
notes can continue. Your host supplies the audio clock and plays the output.

```pycon
>>> import numpy as np
>>> from enge import live, synth
>>> from enge.presets import Patch
>>> from ufor.events import Trigger
>>> score, _ = Patch(engine="synth").prepare_score(48000)
>>> tone = synth.PersistentSynth(synth.prepare(score))
>>> engine = live.NativeLiveEngine({"lead": tone}, maximum_block_frames=512)
>>> note = Trigger(tick=0, ordinal=0, part="main", trigger_id="a", key=69, pitch_hz=440)
>>> trace = synth.prepare_trace(score, [note], seed=0)
>>> block = np.empty((512, 2))
>>> engine.advance_into({"lead": list(trace.actions)}, [], 0, 512, block)

```

Send every source name on every call. Use an empty list for a source
with no events. Pass only actions in the current block, using absolute
frame numbers. An event at frame 512 belongs to the second block.

## Resume at a checkpoint

```pycon
>>> checkpoint = engine.snapshot()
>>> engine.advance_into({"lead": []}, [], 512, 1024, block)
>>> engine.restore(checkpoint)
>>> engine.advance_into({"lead": []}, [], 512, 1024, block)
>>> engine.close()

```

After restoring, resubmit events from the checkpoint frame. If the engine
rejects a block before playback, correct it and retry at the same frame.
After a processing failure, restore a good checkpoint or start a fresh engine.

Create, use and close the engine on one thread. Keep writable float64
output separate from host input buffers. Prepare and submit blocks outside
any device callback that forbids Python allocation.

## Play a recording as grains

Use one granular slot in a uFor sampler. This example plays a mono slice
named `bow` at its recorded pitch on A4. Add the slot to your sampler's
`slots` and use a `PersistentSampler` as the live source.

```pycon
>>> from ufor.samples.instrument import GeneratedSampleSlot
>>> from ufor.samples.playback import Mapping
>>> from ufor.samples.processing import ChannelRoute
>>> from ufor.samples.source import GranularSource
>>> slot = GeneratedSampleSlot(
...     name="strings", source=GranularSource(slice="bow"),
...     mapping=Mapping(lowest_key=0, highest_key=127, reference_pitch_hz=440),
...     channels=[ChannelRoute(input="mono", output=c, gain=0.5)
...               for c in ("left", "right")])

```

Bind a part control to `granular.freeze` for the pedal. Values of 0.5 or
more hold each note's launch position while sounding grains play through.
Bind a trigger control to `granular.position` to move one finger at a time.
The offset wraps around the slice, so 0.25 moves the next grain forward
by a quarter of the recording.

The sampler shares `maximum_grains` across notes. At capacity, it skips
new launches without cutting off sounding grains.
