# enge

## Choose an entry point

- [Install and build](../README.md#development-and-release-testing) the Python
  package and Rust extension. Build with Rubber Band for time stretching.
- [Render a MIDI performance](../scripts/bach.py) with
  `enge.presets.Patch.prepare_score()` and `enge.render.render_midi()`.
  The preset helper creates a playable instrument. Use an EnveLFO
  [Patch](envelfo-contract.md) to connect modulation generators inside it.
- [Render an arrangement](../README.md#offline-arrangements) from a uFor
  library. Supply a loader for file-backed samples.
- For a sampler instrument, pass decoded arrays and the score to
  `enge.sample_instrument.prepare()`, then choose `OfflineSampler` or
  `PersistentSampler`. Use `enge.sampler` for individual sample voices,
  traversal and loops.
- [Bind MIDI controls](performance-binding.md) and
  [route live audio](live-inputs.md). `LiveEngine` advances and mixes
  sources in Python. `NativeLiveEngine` prepares actions in Python and
  submits them to a Rust `LiveRuntime` that processes the audio block.
  Create, use and release the last reference to the native runtime, native
  effects and Rubber Band processors on the same thread. Drop them before
  that thread exits. If the Python owner must outlive the worker, call
  `close()` on `NativeLiveEngine`, `OfflineEffects` or `RealtimeRubberBand`
  on the worker before it exits. Do not retain separate native references.
  Size block and action capacities for available memory. Preparation checks
  for overflow and failed scratch allocations. The host sets the memory
  budget, including sample assets and processor histories.
- [Configure effects](persistent-effects.md), [modulate their parameters](effect-modulation.md)
  or [stretch audio](rubberband-effects.md).
