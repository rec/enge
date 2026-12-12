# Play a modular patch

Use a uFor modular voice for a patch that starts on every note. Use a
modular stream for a patch that runs continuously, with or without live
audio. Each module has one output. Connect a jack by giving it the name
of another module, or set it to a number in the jack's unit.

## Play from a keyboard

In a uFor synth voice, put this `modular` field in place of `oscillator`.
The saw follows the played pitch. Its sharp edge can alias at high pitches.

```json
{
  "modular": {
    "modules": [
      {"name": "key", "kind": "note_pitch"},
      {"name": "saw", "kind": "saw", "frequency_hz": "key"},
      {"name": "tone", "kind": "lowpass", "input": "saw", "cutoff_hz": 2000}
    ],
    "outputs": {"mono": "tone"}
  }
}
```

Keep the voice's envelope and channel routes. Pass the score to
`enge.synth.prepare` and use `OfflineSynth` or the
[live synth](live.md). Each note gets its own filter and oscillator.
If a jack receives an invalid value, only that voice falls silent.
Offline playback warns and `NativeLiveEngine.modular_faults()` reports
the affected slots until they are reused.

## Process a recording

This patch multiplies an input by a 220 Hz sine. Replace the test tone
with a mono recording at the same sample rate to hear ring modulation.

```python
import numpy as np
from enge.modular import render_stream
from ufor.modular import ModularScore

score = ModularScore.model_validate({
    "name": "ring", "title": "Ring modulation",
    "body": {
        "inputs": ["mic"], "end_frame": 48000,
        "modules": [
            {"name": "dry", "kind": "audio_input", "port": "mic"},
            {"name": "tone", "kind": "sine", "frequency_hz": 220},
            {"name": "level", "kind": "affine", "input": "tone", "unit": "gain"},
            {"name": "wet", "kind": "product", "input": "dry", "gain": "level"},
        ],
        "outputs": {"out": "wet"},
    },
})
mic = np.cos(2 * np.pi * 440 * np.arange(48000) / 48000)
audio = render_stream(score, 48000, {"mic": mic})["out"]
```

The result has 48,000 samples with tones at 220 and 660 Hz. Supply one
float64 vector per input. Pass named control vectors in `controls=`.
Omitted controls use their declared defaults.

## Keep a patch running

For live input, omit `end_frame` to run until you call `stop()`. Keep one
player between blocks. Its clock starts at frame zero.

```python
from enge.modular import StreamPlayer

player = StreamPlayer(score, 48000)
block = np.empty(512)
player.advance_into({"mic": mic[:512]}, 0, 512, {"out": block})
checkpoint = player.snapshot()
```

Call `restore(checkpoint)` on a player with the same score, sample rate
and backend. Resume at frame 512. The next block can be a different size.
If a signal goes outside a jack's range, live output falls silent and
`player.fault` names the module. Offline rendering raises an error.

Use a `delay` in every feedback loop. It supplies the preceding sample,
starting with zero. Reduce the return gain if echoes grow louder.
