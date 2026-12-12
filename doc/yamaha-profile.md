# Use Yamaha voices

Render DX7, TX81Z and WT11 voices offline. Choose the default NumPy
backend for MIDI files and set `backend="numpy"` for arrangements.
These profiles approximate the instruments and do not provide live playback.

## Prepare a voice

Use a uFor synth score with the matching voice type and edit buffers.

| Instrument | Voice type | Required data |
| --- | --- | --- |
| DX7 | `YamahaDX7Voice` | DX7 voice payload |
| TX81Z | `YamahaTX81ZVoice` | VCED and ACED |
| WT11 | `YamahaWT11Voice` | VCED, ACED and ACED2 |

For example, load a WT11 instrument from a library named `music` and
render the first second of a note.

```python
from pathlib import Path
from enge import synth, yamaha_instrument
from enge.score_library import materialize_instrument
from ufor.events import Trigger

score = materialize_instrument(Path("library.toml"), "music:/wt11.toml")
voice = yamaha_instrument.prepare(score)
player = yamaha_instrument.OfflineYamaha(voice)
note = Trigger(tick=0, ordinal=0, part="main", trigger_id="a", key=69, pitch_hz=440)
trace = synth.prepare_trace(score, [note], seed=0)
sound = player.advance(list(trace.actions), 0, voice.sample_rate)
```

## Check controller settings

Keep WT11 aftertouch pitch bias at 50. For TX81Z and WT11, use neutral
breath pitch bias when routing breath. Supply pressure events if the
patch relies on aftertouch. Omitted pressure means zero.

Set up routing and effects explicitly. Importing a performance bank does
not automatically apply its part assignments or WT11 performance DSP.
