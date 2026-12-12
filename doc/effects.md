# Apply effects

Use a serial chain when each effect takes one input. This example lowers
a stereo signal by 6 dB. Replace `signal` with the array from
[your first note](first-note.md) to process music.

```pycon
>>> import numpy as np
>>> from enge import effects
>>> from ufor import audio_effects
>>> main = audio_effects.GraphInput(
...     name="main", channels=["left", "right"], source=audio_effects.MainStream()
... )
>>> trim = audio_effects.Gain(name="trim", gain_db=-6)
>>> graph = effects.serial_graph(
...     audio_effects.AttachmentScope.master, main, [trim], 1024
... )
>>> prepared = effects.prepare(graph, 48000)
>>> signal = np.ones((48000, 2))
>>> result = effects.process_audio(prepared, {"main": signal})
>>> float(result[0, 0].round(3))
0.501

```

Name every input and match its channel order. For a sidechain or parallel
mix, use an explicit `audio_effects.EffectGraph` and supply every named
input for the same frame interval.

## Make room for a lead

Feed stereo backing and a mono lead to the ducking graph. Each lead band
can cut its matching backing band by up to 6 dB. Mix the lead back in once.

```pycon
>>> from enge.effect_recipes import frequency_selective_ducking
>>> duck = effects.prepare(frequency_selective_ducking(), 48000)
>>> t = np.arange(48000) / 48000
>>> lead = (0.3 * np.sin(2 * np.pi * 500 * t))[:, None]
>>> music = 0.2 * np.sin(2 * np.pi * t[:, None] * [500, 4000])
>>> inputs = {"backing": music, "lead": lead}
>>> backing = effects.process_audio(duck, inputs, backend="native")
>>> mix = backing + lead

```

## Tame a moving whistle

Use a single pitched source audible in the stereo average. Choose harmonic
numbers starting at 1 for the fundamental. The tracker covers 55 to 1800 Hz.
At the lower limit or when pitch is uncertain, the cuts release.

```pycon
>>> from enge.effect_recipes import pitch_following_resonance
>>> eq = effects.prepare(pitch_following_resonance([1, 2]), 48000)
>>> stereo = np.repeat(lead, 2, axis=1)
>>> softer = effects.process_audio(eq, {"main": stereo}, backend="native")

```

## Extend a room

Supply a stereo impulse response at the playback rate. This example uses a
synthetic response. The default crossover runs from 60 to 100 ms. Send mono
audio and align the dry track by `room.latency_frames` before mixing.

```pycon
>>> from enge.effect_recipes import hybrid_room
>>> ir = np.random.default_rng(42).normal(0, 0.003, (4800, 2))
>>> room = hybrid_room(ir, 48000, decay_seconds=1.5)
>>> wet = effects.process_audio(room, {"main": lead}, backend="native")

```

## Capture a chord

Send a cue to each voice at selected frames. The default voices hold the
original pitch, major third and fifth until another cue or a release.
Alternating bands echo after a quarter and half beat, rounded to the nearest
256 frames. At 48 kHz each delay can span up to 341 ms.

```pycon
>>> from enge.effect_recipes import rhythmic_spectral_capture
>>> chord = effects.prepare(rhythmic_spectral_capture(120), 48000)
>>> cues = [audio_effects.CaptureAction(tick=4800, ordinal=i,
...         processor=f"voice{i}") for i in range(3)]
>>> held = effects.process_audio(chord, {"main": stereo}, cues, backend="native")

```

Send `FreezeAction` with `frozen=False` to each voice to release it.

## Keep the tail

`process_audio` returns the input length. For echoes and reverb, use one
`OfflineEffects` player across blocks. After the last input frame, send
an input-end event on the first frame of silence.

```pycon
>>> player = effects.OfflineEffects(prepared)
>>> first = player.advance({"main": signal[:1024]}, [], 0, 1024)
>>> end = audio_effects.InputEndAction(tick=1024, ordinal=0, input="main")
>>> tail = player.advance({"main": np.zeros((1024, 2))}, [end], 1024, 2048)

```

Send each input end once. Continue with silent blocks and no events until
`player.drained` or your chosen cutoff. A frozen or looping effect may
need an explicit stop. Keep block sizes within the prepared maximum.
