# Enge

Enge is the shared synth and sampler engine for Ufor instruments. Hosts supply
prepared Ufor actions, advance the engine at exact output-frame boundaries, and
own transport, device I/O, MIDI/OSC, GUI, output files, and encoding. Sample
decoding and preparation can belong to the engine's sampler preparation.

Authored uFor quantities accept Pint unit strings through reccy's shared parser,
for example `"48 kHz"` for an output rate, `"20 ms"` for a duration,
`"1 semitone"` for a cents offset, and `"-6 dB"` for effect gain. Bare numbers
retain their documented canonical units. Exact Envelfo timing stays rational;
beats, seconds, frames, and ticks are not implicitly interchangeable. See
[uFor's unit contract](../ufor/doc/units.md). Preparation and native rendering
continue to use numerical values, not Pint Quantity objects. Unit strings do
not enable processing features that an engine otherwise rejects.
Pint expressions such as `"1 ms / 3"` are supported. Angles, dB, and pitch
intervals are not implicitly interchangeable with dimensionless controls.
Patch signals remain dimensionless; their physical-unit extension is deferred.

Envelopes and LFOs share the Envelfo control model. Its Python types use
`Envelfo`, its score kind and bindings use `envelfo`, and its generator collections
use `envelfos`. This is a breaking rename: update existing documents and imports;
old spellings and compatibility aliases are not supported.

The periodic Envelfo body is named `LFO` and uses `kind = "lfo"`. Update the
former `Cycle` spelling in authored documents and imports; there is no alias.
The `cycle` output event still denotes a completed loop traversal.

The general-purpose Envelfo envelope is `ufor.envelfo.Envelope`, with
`kind = "envelope"` and state `EnvelopeState`, replacing `Contour` with no aliases.
`ufor.envelfo.Envelope` is also the voice-amplitude envelope model. Generators
inherit clock and scope from `EnveLFO` without a `body` wrapper; Patch and Stage
children inherit those settings from their parent. Library references use
`EnveLFOReference`. The `envelope` field name is unchanged.

General Envelopes can contain indefinite segments (`duration: null` in JSON,
an empty segment table in TOML). They hold their incoming value until `advance`
enters the next segment, or note-off enters release. Stages use these Envelopes
instead of a separate constant generator. Indefinite Envelopes do not accept
normalized seek/shift, markers or looping. Voice-amplitude envelopes, named
control Envelopes and Stages all support these waits.

Send `EnvelfoChange(target="envelope", action="advance", part=..., trigger_id=...)`
to leave an amplitude hold. Optional `op` selects an FM operator; without it,
the command addresses voice amplitude, which is the carrier for FM. Explicit
carrier commands address that same state. Indefinite releases retain the voice
until completion, stop, choke or stealing; exhausted sample sources still end.

enge owns minimum hold, release timing and voice retirement. Amplitude envelopes
currently require numeric initial values, activation start, voice seconds, held
segments, an explicit release, and once playback without markers. Finite segments
support the shared normalized exponential curve in NumPy, native block rendering
and persistent runtimes; zero-duration segments remain instantaneous.

Persistent LFOs, named Envelopes, Stages and Patch graphs execute through
`engelfo`.
Their prepared timing, beat-clock observations and routed event queues use
checked rational times, including cues between audio frames and fractional
delays. Snapshots retain that exact continuation. enge still owns audio routing,
voice lifetime, observation scheduling and per-child clock mapping. The core
owns retained operators, connection gates and exact delayed delivery. LFO
commands, activation fades and transport-position signals use shared exact
playback state, and marker routing follows that state across commands and
restoration.

The native Patch host retains prepared transaction storage for every voice slot.
Observation, commands, settling and voice reset use the shared bounded API;
retirement keeps the slot storage for reuse. Live-source construction prepares
these buffers before rendering, and snapshot restoration rebuilds them outside
rendering. This removes Patch-host temporary input/release lists and allocating
graph calls. The instrumented callback suite measures zero Rust heap operations
on successful and failed calls. Native errors retain fixed-size payloads; Python
exceptions are constructed after processing returns. See the
[callback audit](doc/live-callback-audit.md) for coverage and the remaining limits.

Generator definitions, clocks, prepared slots and modulation evaluation now live
in the shared native `GeneratorBank`, independently of oscillator/FM/noise state.
Generated sources and the native sampler adapter use that bank. Common and slot
sampler generators retain separate routes and command targets, including when
their names match. Existing native snapshot fields and route evaluation order are
preserved.

Native modulation preparation uses Rust uFor's validated declarations to compile
the existing indexed routes, scoped controls, exact smoothing and event slots.
Rust uFor resolves authored amplitude, tuning, filter, and FM target defaults.
Rust also compiles effect control routes and checks all effect modulation targets
against their authored processor definitions through uFor.
Effect preparation uses uFor's processor order, named channel layouts, and
latency alignment for both offline and live rendering.
Enge owns runtime slots and sample-rate filter bounds. Mapping and
accurate summation share uFor's allocation-free kernels with fixed-size errors;
enge retains its existing contribution category order and activation weighting.
Nonfinite intermediate arithmetic fails explicitly. See the
[integration record](doc/rust-ufor-integration.md) for the preparation budget and
the remaining policy differences from uFor's scalar reference evaluator.

Python graph playback now uses the standalone `envelfo.patch` scheduler too.
enge prepares bindings, supplies host-owned signals, samples event-free spans
and retains voice-release policy; it no longer maintains separate Patch queues,
connection gates or retained operators. Python synth, FM, noise and sampler
snapshots store shared execution state under `graphs`. This replaces the old
per-source snapshot layout, without a backwards reader.

The NumPy reference and Rust backend render held envelope voices with
live amplitude and tuning control routes. It consumes uFor trigger contexts,
smooths controls in their declared scopes, preserves phase through pitch changes,
and snapshots active ramps and release tails. Static tuning and the prepared Hz
offset are applied once. Output is float64 in `(frames, channels)` order.

Tuney and the offline synth use the same `PreparedVoice` and `VoiceRenderer` for
oscillator state, gain, envelopes, minimum hold, release, completion, and explicit
channel routes. Each voice renders float64 `(frames, channels)` buffers and can
serialize its state for restoration. Completed voices return silence without
advancing their oscillators. `OscillatorState` retains the phase rounding
correction, and the stateless `waveform_samples()` keeps the established
sample-position/period interface. Tuney translates its mono/binaural settings
and output-layout policy into routes; note policy and device handling stay local.

The NumPy and Rust sampler core in [sampler.py](enge/sampler.py) renders decoded
float64 assets with linear interpolation, forward/backward/mirror traversal,
loops, overlaps, live pitch ratios, and fractional effective releases.
`PreparedSample` owns immutable audio shared by cursors; `SampleState` serializes
progress, and `sample_frames()` returns audio plus independent next state.
It passes the [traversal vectors](conformance/sampler-traversal.json) and longer
48 kHz WAV regressions for the implemented traversal profile.

`RegionPlayer` in [sample_regions.py](enge/sample_regions.py) plays ordered uFor
sample-region notes in successive output blocks through this sampler;
`render_regions()` consumes the same player for complete renders. Adjacent
regions of one asset share a cursor run, preserving exact source frames. The
`whole` tail policy plays each full region; `gate` stops at its authored gate
end. An optional `seam_fade_frames` applies a linear fade out and fade in only
where the source cursor jumps, without changing output length. `stop()` makes
later blocks silent. Looped sustain and a device callback adapter are not
implemented.

`OfflineSampler` in [sample_instrument.py](enge/sample_instrument.py) now
consumes prepared uFor sample actions. It applies held envelopes,
instrument/slot amplitude and tuning controls, static dB gain, resolved pitch/gain
variation, and explicit channel routes. Selection, sustain, replacement, and
one-shot release decisions come from uFor. Source exhaustion or envelope
completion ends each voice; prepared stops are immediate.

Prepare with `sample_instrument.prepare(score, decoded_assets)`, where the asset
dictionary maps uFor asset IDs to float64 frame/channel arrays, then construct
`OfflineSampler(prepared, backend="native")` for Rust, or omit the backend for
NumPy, and call `advance(actions, start, end)`. The same selection is available on
`SampleVoiceRenderer.start()` and `sample_frames()`. Snapshots
serialize voices and control ramps, and verify the score and decoded-content
fingerprints on restore. Sampler snapshots also retain their backend and reject
restoration into a different backend, including when no voices are active.

For `stage_control_timing = "callback"` envelopes, supply
`envelope_controller_numbers` to `OfflineSampler` with the MIDI number
of each bound stage control. At the start of each callback, supply its
complete action batch to `advance` and set `callback_end` to its exclusive end
frame. To save a snapshot inside that callback, render a prefix and continue
with empty action batches through the declared end frame. The snapshot
retains the queued actions, carried controls, and envelope state. Both
offline backends support this for amplitude and named modulation envelopes.
For native live, pass the same controller map to `PersistentSampler` and
submit each callback's actions together through `NativeLiveEngine.advance_into`.
Native live snapshots preserve the envelope and carried controls at callback
boundaries.

Sampler route-depth control bindings with `callback` use the same complete
action batches and `callback_end` in both offline backends. Their curves
are stored in the score and need no MIDI controller map. A snapshot retains
the smoother state and enough information to rebuild the remainder of an
in-progress callback. Native live takes the same complete action batches and
preserves the smoother at callback boundaries.

File slots with `loop_point_controls` also use complete action batches
and `callback_end` in both offline backends. They resolve loop bounds and
the pre-entry fade from the last queued value of each part control in
the callback. Split renders and snapshots retain that geometry for the
rest of the callback. Native live support for these controls is pending.

For incremental preparation, call
`sample_instrument.prepare_trace_window(prepared, events, seed, start, end)`
with that window's events. It returns actions and a JSON continuation at the
exclusive end frame. Save that continuation with the renderer snapshot and the
event-source cursor at the same frame. Pass it as `checkpoint=` for the next
window. Restore with the same prepared score, seed, tempo map, and decoded
assets. Empty event windows still emit any grid starts due in the window.
The checkpoint JSON is limited to 16 MiB.

For transport LFOs with a `stopped_rate_hz`, pass `tempo_map=` to `OfflineSampler`.
While transport runs, the LFO uses the host beat position. While stopped, each
voice uses the accumulated stopped time since its sample onset. Both offline
backends support this mode and require the same tempo map on snapshot restore.
File voice actions can carry a captured source window. Both offline backends
and native live start and stop within its physical source bounds, in either
direction. The captured interval survives delayed onset and snapshot restore,
and voices share the decoded sample buffer.
Forward continuous loops with `loop_policy = "preserve_continuous"` retain
their authored slice and loop through release. Their declared end depths leave
the playback bounds unchanged.
Decoded NumPy audio is shared across slots and instances. Each `PreparedSample`
lazily retains one Rust-owned audio copy, reused by its voices and restored
cursors across calls and engine instances.

Both offline backends and native live render generated mono sine, silence, and
band-limited triangle, square, and saw slots. Supply decoded arrays for file
assets only. Pitched generated voices retain oscillator phase in snapshots, and
generated slots use the sampler's regular envelope, filters, EQ, routing, and
note-off and choke actions.

Band-limited sources share a native wavetable bank with cubic interpolation.
Harmonic limits are powers of two from 1 through 256. At each sample the
resolved frequency determines which table fits below Nyquist. Newly eligible
contributions fade in as the harmonic allowance grows from 100% to 125% of
that table's limit. The oscillator keeps advancing when the fundamental is
at or above Nyquist, where its output is zero.

Finite loop `repeat_count` specifies additional loop traversals, then playback
continues toward the trimmed sample boundary. Forward, backward, mirror and
crossfaded loops preserve the remaining count through snapshots in both offline
backends and native live rendering. Counts must fit an unsigned 64-bit integer.

One-shot slots honor `play_count`: later traversals restart at the trimmed
boundary, while alignment and random offsets apply only to the first traversal.
Envelopes, filters and modulation continue across restarts. Snapshots retain
the remaining plays. At most 2**64 plays are supported.

Rust computes sample traversal, loop overlap, interpolation, envelopes, gain, and
routing while the GIL is released. Python resolves controls and exact rational
release splits; frame/index coordinates cross the binding as signed 64-bit
integers. The shared conformance suite covers both backends, and direct tests
disable Python DSP to prevent a fallback. Modulated sample voices batch a prefix
whose declared maximum tuning cannot exhaust the source, then resolve the
remaining uncertain frame alone so parameters after exhaustion are not
evaluated. This API allocates per call and does not establish live callback
deadline guarantees.

Named seconds-clock LFOs drive amplitude, tuning, and filters in both instruments.
They support sine, square, and triangle shapes, delay/fade-in, and voice, part,
or instrument ownership as allowed by uFor. Shared sources continue through
silence, and snapshots retain their exact phase anchors. Standalone
`enge.lfo.lfo_samples()` also samples canonical uFor rate/reset event states.
Prepared instrument traces carry addressed LFO and Envelfo commands; offline
and persistent runtimes apply supported rate/playback changes and preserve their
state across snapshots. Native live samplers retain the restrictions described
in [the callback audit](doc/live-callback-audit.md).

All four offline engines accept `control_interval=1` (a positive integer), as does
`render_midi`. The default uses full-resolution vectorized controls and route
mappings. Larger intervals interpolate sine LFO values on an event-anchored grid;
constants, linear ramps, envelopes, square/triangle edges, and activation weights
remain exact. Route mappings still operate per sample. Offline NumPy and Rust
renderers accept linear, step, and positive-valued exponential mappings, with
activation weights applied after mapping. Persistent synth, FM and noise also
support those mappings with prepared knot tables and snapshot identity checks.
Multiple routes may share sources and targets; generator state remains shared
across their routes. Audio-rate LFOs stay at
full rate when they reach the selected control-rate Nyquist frequency. This is
independent of audio buffer size, and snapshots reject a different interval.
See [control integration](plan/engine-execution.md#control-integration).

Sample instruments select `body.pan_law`: `native` (default) uses unboosted
cosine/sine mono pan and attenuation-only linear stereo balance; `sfizz` uses
the audited +3 dB mono and +6 dB stereo compensation equations. Instrument
and effective slot/group positions add before the law is applied once.
Static stages use prepared channel gains. On stereo pairs, input balance,
width, and output position apply in that order. Both offline backends and
native live playback resolve these stages per frame when modulated, after
sample filtering and before dry output and effect sends. Snapshot restore
preserves the modulation continuation.
The sfizz convention uses continuous equations; lookup quantization and client
timing remain player-specific.

The offline sampler processes instrument effect buses with either backend.
Each slot sends from its routed post-pan stereo pair before applying its direct
gain. One graph processes the summed sends for its bus, and named return
routes mix its output into the instrument channels. The sampler feeds silence
to each graph between voices so tails continue, including after snapshot
restore. Graphs that need decoded convolution assets require separate asset
preparation. Native live supports identity, static gain, channel matrix, and
tap-delay buses when each graph's block maximum covers the callback capacity.
Named pre-effect instrument taps carry the direct signal. Bus returns join the
main mix before host effects. Native live effect actions address the host graph.

Both backends render ordered lowpass, highpass, bandpass, and notch filters with
one or two stages. Cutoff and Q follow per-sample control/LFO routes. Each source
channel owns trapezoidal integrator state, preserved through parameter changes
and snapshots. The complete filter chain can run before or after amplitude (envelope, velocity,
volume, and changing amplitude controls), then pan/channel routing runs. The
default remains before amplitude; sampler
slot/group filters precede instrument filters. Voice completion discards their
state without adding a tail. See the revised [uFor filter contract](../ufor/doc/instrument-format.md#resonant-filters)
and [enge's realization](plan/engine-execution.md#dynamic-filters).

Zero-duration amplitude-envelope phases jump immediately to their endpoints;
their curve values do not affect playback. Nonzero-duration phases use their
authored curves. Decoding remains with the caller. Equalizers and unsupported
modulation targets fail explicitly.

Sampler fade retirement multiplies the rendered voice output by a linear ramp
to zero. Repeated fades start from the current fade gain over the new duration.
Source exhaustion, envelope completion and explicit stops can end the voice
earlier. Offline and native live snapshots preserve fades.

Sampler starts apply signed native-frame alignment directly to the source
index. Resolved random offsets skip in playback order, subtracting for backward
playback. Slice and loop boundaries stay unchanged. A starting position outside
the slice is immediately exhausted. Native live offsets must be exactly
representable in its numeric action queue.

Sampler start delay combines the slot's authored delay with its resolved random
delay. Onset rounds up to the next output frame; sample traversal and voice
envelopes begin at age zero there. Physical trigger release before onset cancels
pending start-triggered voices even for one-shots and sustained notes. Release
samples start their own delay at release and are not cancelled by that same
event. Pending voices consume persistent capacity and survive snapshots.
Retirement before onset, including a fade choke, cancels the pending voice.

Key and velocity layer crossfades latch their weights at onset in offline and
native live samplers. Linear and equal-power curves clamp at their endpoints;
weights multiply within a slot and layers sum without normalization. Zero-weight
voices retain selection, lifetime and snapshot ownership.
Offline NumPy/native rendering, the Python persistent sampler and native live
rendering also evaluate control-driven crossfades. Instrument, part and trigger
controls use their
declared source smoothing before the fade law, including independent smoothing
durations for one control. Snapshots retain the ramps and each voice's context.
Native offline and live rendering share the same Rust uFor crossfade
preparation. It checks fade endpoints against the declared control domain and
converts smoothing to signed 64-bit rational frames.
Native live samplers support authored amplitude and tuning control routes in
instrument, part and trigger
scopes, including common/slot composition, independent smoothing and snapshots.
`PersistentSampler.context_capacity` bounds each slot's native context storage;
exhaustion is reported during action admission. Part controls persist while
silent, and repeated trigger names leave earlier release tails on their original
contexts.
Native live sample voices support fixed and control-routed slot and instrument
filter chains using the shared multichannel filter bank, before or after
amplitude. Cutoff and Q use scoped control ramps; authored cutoff boundaries
either clamp or reject out-of-range values. Filter state is independent per
voice, resets on reuse, and survives snapshots. Native generator modulation
remains unimplemented.

Sample instruments accept voice-scoped key and velocity EventBindings in offline
NumPy/native and native live rendering. Each voice retains its prepared start key (0–127)
or velocity (0–1) as
an unsmoothed constant, including across snapshot/restore and later controller
changes or notes. Existing modulation routes supply the velocity-response curve;
there is no additional automatic velocity gain. Synth, FM and noise renderers
also support velocity bindings in their persistent and native live paths,
including reused trigger names with independent release tails. Key bindings in
those generated engines remain outside their supported profile.

The NumPy and Rust graph FM engine in [fm.py](enge/fm.py) renders two through six
named sine, square, or triangle operators. Acyclic current-sample edges modulate
destination phases;
delayed edges read independently retained source-output histories. Operator ratios
and tuning, edge indices, carrier level, common amplitude/tuning, and filters
support the existing control/LFO routes. Pitch changes retain phase; snapshots
retain phase corrections and delayed-edge histories. Carrier completion ends the
voice. Rendering is at output rate and permits aliasing.

Load a `SynthInstrumentScore` containing `fm` voice definitions, such as
[the FM fixture](conformance/fm-instrument.json), and prepare its performance with
`ufor.synth_trace.prepare`. Use `fm.OfflineFM(fm.prepare(score))`, then the same
`advance(actions, start, end)`, `snapshot()`, and `restore(snapshot)` operations
as the other engines. Each engine rejects a score containing another source
profile. Select Rust with `fm.OfflineFM(fm.prepare(score), backend="native")`.
Rust computes operator envelopes, phases, feedback, filters, gain, and
routing in one call with owned buffers and the GIL released. Snapshots reject
a different backend, including when no voices are active.

`fm.fm_samples` is the pure numerical boundary: parameter/envelope arrays plus
phase and feedback arrays produce audio and independent next-state arrays.
Validation, models, control evaluation, and rational envelope boundaries stay
outside it; feedback requires a sequential recurrence.
See the [FM plan and implementation status](plan/fm-synthesis.md) and
[uFor FM semantics](../ufor/doc/fm-synthesis.md).

Dedicated DX7, TX81Z and WT11 voices use the offline NumPy Yamaha adapter,
with their own operator/envelope models, shared clocks, scoped controls and
snapshots. See the [supported Yamaha profile and known limits](doc/yamaha-profile.md).
Further Yamaha fidelity and performance-mode expansion are deferred.

The noise engine in [noise.py](enge/noise.py) accepts uFor `NoiseVoice`
definitions with `noise: "white"`, `"pink"` or `"brown"` and
`pitch_tracking: false`. Prepare the score
with `noise.prepare(score)`, construct `noise.OfflineNoise(prepared,
backend="native")` for Rust or omit the backend for NumPy, then use the same
`advance`, `snapshot`, and `restore` operations. See the
[noise fixture](conformance/noise-instrument.json) and
[portable noise contract](../ufor/doc/noise-synthesis.md).

Each prepared note carries its own deterministic stream key derived from the
performance seed. Block sizes, muting, and snapshot continuation preserve that
stream. The source is mono. The authored filter order puts resonant filters
before or after amplitude processing, and channel routes follow both. Cutoff,
Q, and amplitude support controls and LFOs. Pitch does not affect noise.
Both offline backends and the persistent native engine use uFor's source
formulas. Brown noise retains its previous raw sample per active voice in
snapshots. Offline snapshots restore into their original backend.
Authored gain sets source level.

Run `uv run pytest test/test_noise.py` for shared regressions and the two-second
filtered-noise demo. Verified 48 kHz WAVs produce listenable
`.pytest_cache/d/audio/noise-demo-numpy.flac` and
`.pytest_cache/d/audio/noise-demo-native.flac`.

Select the Rust backend with `OfflineSynth(prepare(score), backend="native")`
or `VoiceRenderer.start(definition, backend="native")`. The default is `"numpy"`;
there is no fallback if the native extension is unavailable. Active-voice snapshots
retain their backend and restore only into that backend. Tuney continues to use
the default NumPy renderer.

Rust computes oscillator phase, waveforms, filter coefficients/state, envelope
samples, gain, and channel mixing. Python resolves uFor actions, control values, and exact rational
envelope boundaries before the call. The Rust kernel owns its working buffers,
releases the GIL during rendering, and returns new audio and state arrays without
mutating its inputs. It contains no Python callbacks or `unsafe` code. Copying
inputs and allocating output still happen per call, so this is not an
allocation-free device callback API.

Give each live engine fresh, distinct sources. Each source belongs to one
engine for its lifetime. Submit one action list per source for each block.
The native engine checks the complete submission against both queue slots
and action capacity before publishing any rows. Correct rejected submissions
and retry at the same frame.

The native `LiveRuntime` silences output and latches failure when processing
raises an error. A failed block may already have advanced some sources. Recovery
requires `restore()` with a known-good snapshot or a fresh runtime; there is no
reset-only recovery. Restore validates every source and effect before changing
state, rejects failed snapshots, and discards queued source/effect actions and
partially consumed batches from the abandoned timeline. Rejected restoration
leaves both state and queued actions untouched. Hosts must resubmit any events
they want to apply after restoration. The Python owners reject further
advances after a processing failure until you restore a good checkpoint.

## Development and release testing

Build with `uv sync`. Python packaging uses
[maturin](https://www.maturin.rs/project_layout.html),
[PyO3](https://pyo3.rs/), and
[rust-numpy](https://docs.rs/numpy/).
After changing Rust, run `uv sync --reinstall-package enge` to rebuild the extension.
Run `uv run pytest` for the routine NumPy/native conformance suite. It uses up
to six pytest workers and work-stealing to balance long audio cases. Use
`uv run pytest -n 0` to reproduce a failure serially. Native cases are required,
not skipped when compilation is unavailable. `cargo fmt --check` and
`cargo clippy --locked --all-targets -- -D warnings` check the Rust source.

The offline native renderer uses Rust uFor to prepare moving and stationary
one-shot envelope spans for amplitude and seconds-clock modulation. It also
samples active one-shot beat-clock envelopes on the host's running beat clock.
Release phases use the same one-shot evaluator for looping and ping-pong
envelopes. Stages reuse the native envelope and LFO evaluators. Python manages
generator commands and phase transitions. Both offline backends linearly interpolate
sampled progress tables on finite envelope segments. Native live playback
prepares the same immutable tables before the callback.

Sampler amplitude stages may capture raw part controls at their entry.
Both offline backends and native live file playback apply same-frame control
changes before capture, preserve captured duration and target in snapshots,
and begin release from the analytic amplitude at the release frame. This
profile uses forward stages and frame-ceiled durations.

Run one full suite at a time on a shared development machine, including when
verifying uFor or safaz. Prepare the native extension once, then use
`uv run --no-sync pytest` for repeated verification of unchanged Rust code.
For a quick feedback loop, select the changed test file or individual cases.
Run the routine suite before committing. Use `--durations=30` to identify slow
cases, and compare `-n 4`, `-n 6`, and `-n 10` sequentially on the same selection
before tuning worker counts. More workers do not necessarily finish sooner.
The routine suite skips the dedicated Yamaha, DX7, TX81Z, and WT11 verification
modules and supplemental FM graph sizes and block partitions. Representative
FM graph sizes and both renderer backends stay in the routine suite. Run
`uv run --no-sync pytest -m release_qualification` for the release-only cases,
or `uv run --no-sync pytest -m ''` for the complete suite.
See [test performance](doc/test-performance.md) for measurements and profiling
instructions. Audio regressions retain at least one second at 48 kHz.

Linux, Windows, and macOS use the same Python and Rust engine code. Source builds
need Python 3.13 or newer, Rust/Cargo 1.87 or newer, CMake 3.22 or newer and a
C++20 compiler for middy. On Windows, use the Rust
MSVC toolchain and install Visual Studio Build Tools with the C++ build tools and
Windows SDK. On macOS, install the Xcode Command Line Tools; on Linux, install
your distribution's compiler build tools, ALSA development headers and pkg-config
(`libasound2-dev` and `pkg-config` on Debian/Ubuntu). Linux needs `libasound.so.2`
at runtime because middy includes MIDI transport, even for file-only imports.
Hosts still own audio devices; the engine does not require an audio device driver.

FLAC export, listening demos, and their tests require the `flac` executable on
`PATH`. The demos encode 32-bit PCM, which requires FLAC 1.4 or newer. Install it
with `apt install flac` on Debian/Ubuntu or `brew install flac` on macOS. On
Windows, download the command-line binaries from the
[official FLAC releases](https://downloads.xiph.org/releases/flac/) and add their
`Win64` directory to `PATH`. Engine rendering into NumPy arrays does not require
FLAC.

Rubber Band is optional and statically built from the source bundled by
`rubberband-sys`; a separately installed Rubber Band library is not needed.
Enabling it adds GPL-licensed code to the native extension. Build it with:

```text
uv sync --frozen --reinstall-package enge --config-settings-package enge:build-args=--features=rubberband
uv run --no-sync pytest --require-rubberband
```

See [the Rubber Band profile](doc/rubberband-effects.md) for the fixed 48 kHz
offline preparation contract, finite streaming timing and storage limits, and
the distinction from allocation-free effect-graph callbacks. Source distributions
include the locked third-party source archive; wheels carry its licence and
notice from `third_party`.

This build also needs a C++ compiler and libclang. Install `libclang-dev` on
Debian/Ubuntu, or LLVM on macOS and Windows. On macOS with Homebrew, set
`LIBCLANG_PATH` to `$(brew --prefix llvm)/lib`; in Windows PowerShell, set
`$env:LIBCLANG_PATH = "$env:ProgramFiles\LLVM\bin"` for a default LLVM installation.
See the [bindgen build requirements](https://rust-lang.github.io/rust-bindgen/requirements.html).
To rebuild without Rubber Band, run `uv sync --frozen --reinstall-package enge`
without the feature setting.

Before publishing a release, manually run the
[Cross-platform tests workflow](.github/workflows/test.yml) on the release
candidate ref with both optional inputs left unchecked. Confirm the run tested
the exact commit you intend to release and wait for all six jobs to pass before
publishing. The workflow runs the complete NumPy/native suite on Linux, Windows,
and macOS, with and without Rubber Band. The feature-enabled jobs fail if Rubber
Band is unavailable.

The [execution plan](plan/engine-execution.md) tracks remaining control/runtime
parity and sampler coverage. Shared timing, state and conformance requirements
apply to NumPy and Rust. PyTorch work is excluded.

Run `uv run pytest test/test_synth_demo.py` to generate a 4.25-second stereo demo
at 48 kHz: an arpeggio followed by a held note with smoothed volume and pitch
changes. The regression compares the render against an independently calculated
waveform, writes WAV artifacts, and verifies lossless FLAC encoding using the
`flac` command (required on PATH). Listen to
`.pytest_cache/d/audio/synth-demo-numpy.flac` and
`.pytest_cache/d/audio/synth-demo-native.flac`.
Completed demos are published with Reccy's shared `atomic_output` helper, so a
failed copy preserves the previous demo. Reccy also supplies atomic publication
for offline rendering.

Run `uv run pytest test/test_lfo_demo.py` for a two-second vibrato/tremolo demo,
with a sine synth on the left and a sampled harmonic tone on the right. Both
receive a live gain change. Listen to `.pytest_cache/d/audio/lfo-demo-numpy.flac`
or `.pytest_cache/d/audio/lfo-demo-native.flac`; the test compares independent
audio oracles and verifies lossless encoding before publishing either file.

Run `uv run pytest test/test_filter_demo.py` for a two-second cutoff sweep with
LFO-modulated resonance: triangle synth on the left, sampled harmonics on the
right. The test checks an independent matrix-equation oracle before publishing
`.pytest_cache/d/audio/filter-demo-numpy.flac` and
`.pytest_cache/d/audio/filter-demo-native.flac`.

Run `uv run pytest test/test_fm.py` for FM conformance and a one-second demo with
feedback, interrupted timbre smoothing, and independent operator release tails.
The test checks an independent scalar oracle, writes 48 kHz WAV regressions, and
verifies lossless encoding before publishing
`.pytest_cache/d/audio/fm-demo-numpy.flac` and
`.pytest_cache/d/audio/fm-demo-native.flac`.

Existing effect processors accept named enveLFO generators and Patch outputs
through the same modulation routes as synth voices, including direct delay-time
motion for chorus/flanger. See [effect modulation](doc/effect-modulation.md) for
bindings, automation composition, clocks and snapshot ownership.

Run `uv run python scripts/live-effects.py` to render a six-second effects demo:
dry, individually granulated, then shared frozen-granulated oscillator, sampler,
FM, and noise voices. It writes `live-effects.flac` at 48 kHz; `--backend numpy`
selects the reference renderer.

For a longer benchmark, run `uv run python scripts/bach.py`. It renders the
four-minute [BWV 578 MIDI adaptation](scripts/bwv-578.md) to `bwv-578.flac` at
48 kHz using FM bass/soprano, triangle tenor, and sampled alto, with subtle
expression, timbre, and pitch automation. `--block-size` controls render blocks;
`--backend native` selects Rust for all three engines. MIDI adaptation, reusable
presets, and streaming FLAC rendering live in
`enge.midi`, `enge.presets`, and `enge.render`. Reccy is now a runtime dependency
for atomic output publication.

`enge.midi.read_midi(path, *, converters=[...], sample_rate=48000)` uses
middy's streaming reader and configured `MidiConverter` instances. Bindings
select channels, named parts, tuning, repeated-key pairing and CC/bend targets.
Supply fresh or explicitly restarted converters with distinct source names and
parts across converters. The importer preserves exact rational PPQN timing,
frame rounding, stable order and trailing silence. Type 2, SMPTE and SMF
SysEx/escape records remain unsupported. Unmapped CCs and pressure follow the
binding policy and are ignored. A failed read invalidates all participants;
success finishes them. There are no partial results or implicit restarts.

`MidiPerformance.parts` now uses binding names, replacing numeric channel keys.
Prepare instruments once with `Patch.prepare_score()` and supply the same
resolved `(score, assets)` pairs both to converter setup and to `render_midi()`,
keyed by those part names. Rendering requires the performance's sample rate and
stereo `left`/`right` layout. Presets use `Trigger.velocity` directly. See the
[Bach example](scripts/bach.py) for explicit four-instrument configuration.

middy's default reader limits apply: 1 MiB per record, 128 tracks and 8 MiB of
merge lookahead. These bound parser working data, not the returned performance,
which retains all converted events. Invalid files or exceeded reader limits raise
`OSError`; unsupported performance messages raise `ValueError`. Source installs
of middy require Rust, CMake and a C++20 compiler. See
[middy's installation instructions](https://github.com/rec/middy#python-installation).

`enge.performance.MidiConverter` converts decoded middy messages through an
explicit uFor performance binding, with declared CC/bend targets, tuning,
oldest/newest repeated-key pairing and bounded per-source state. Hosts supply
resolved definitions or a uFor `Library` and binding selector via
`MidiConverter.from_library`. Hosts also supply exact destination ticks and
ordinals. The converter owns no transport or audio, and the file importer
delegates conversion to it. See the
[converter contract](doc/performance-binding.md) for loss and restart behavior.

For rendering from a uFor library, call
`enge.score_library.materialize_instrument(library, selector)` before engine
preparation. Rust uFor resolves presets and Envelfo uses. The returned score
works with the standard instrument preparation functions, with sample assets
still supplied by the host.
The `library` argument also accepts a `Path` to an explicit `library.toml`
for native discovery of declarative scores.

`enge.midi.LiveInput(connection, converters=[...])` adapts a caller-owned,
queue-mode `middy.midi.Input` configured for MIDI 1.0 bytes and decoded messages.
`drain(frame=...)` polls at most 128 messages by default and returns named-part
uFor events at the supplied host frame. Native
MIDI timestamps are not converted to audio time. Observed drops, diagnostics or
connection/conversion failures stop the adapter without returning that batch.
`stop()` leaves port closure and musical cleanup to the host. This is an event
adapter, not an audible synth host. See the
[live-input contract](doc/performance-binding.md#caller-polled-live-input).

## Offline arrangements

`enge.render.render_arrangement(library, selector, output, destination, start=0)`
writes a selected uFor stereo output to FLAC. Use `end=` to limit the render
or to render an output with no declared end. The window uses half-open audio
frame coordinates. A note that started before the window is rendered at its
original time so its state carries into the requested audio.

The renderer accepts stored sequences driving sampler and synth parts,
including multiple instances of one score. Audio outputs share one integer
sample rate. Sequence clocks may differ when the event positions convert
exactly. Tracks and buses use static gains in uFor's validated bus order.
The renderer keeps temporary source audio on disk so repeated clips can read
one rendered instance in any placement order. Use `backend="numpy"` for
Yamaha synth parts.
Pass `load_samples=` for file-backed samplers. The loader receives the owning
library identity and materialized sampler score, checks the authored asset
pins, and returns decoded frame/channel arrays by asset name.

This renderer rejects nested arrangements, external events, automation,
arrangement parameter overrides, and output normalization. Sampler profiles
that require a host tempo map and random or shuffle take selection remain
outside the supported arrangement profile.
