# Enge issues

Source audit of `379e166` on `origin/main`. The numbered findings describe
that revision. Follow-up verification is recorded below.

## Resolution log

- 1, 2, 4, 5 and 7. Live submissions now validate every queue before publication,
  stage address changes, and reject reused or advanced sources. Host preflight
  covers effect availability, block size and event windows. Composite restore
  checks component frames and rolls back earlier sources on rejection. Rust
  snapshots bind filter order. Regression checks are in
  [test_live.py](../test/test_live.py).
- 3. Live owners and offline effects require checkpoint recovery after
  processing fails. Offline effects check the block's actions before
  advancing. Rejected declarations leave the block retryable.
- 6. Both expanders reject ambiguous names across bound Patch parents.
  The shared fixture uses distinct rates with the same flattened name.
  Each parent is checked once so repeated selections still share a node.
- 8. Hosts set memory limits. Native action, block and routing scratch
  checks representable dimensions and uses fallible reservations. No
  fixed memory ceiling applies. Batch capacity is a counter. Native
  Python owners can release their runtimes with `close()` on the worker
  before handing the closed wrapper to another thread. Direct native
  references must still be dropped on their owner thread. This does not
  prevent OS overcommit or bound foreign-library and DSP history memory.
- 9. The real-time Rubber Band drain checks the remaining frame budget
  before each append and reports a stalled retrieval. A regression
  exercises the final drain with one frame available.
- 10 through 15. MIDI dispatch now carries the performance clock and accepts
  an explicit tail in frames. FLAC receives raw PCM directly. Arrangement
  mixing tracks active clips and keeps at most 16 readers open. The shared
  scheduler skips empty spans and decoded assets are hashed through a view.
  The arrangement projection also drops its unused input fields.
- 16. [Processor validation](../enge/effect_snapshot.py) and
  [Rust snapshot operations](../src/effects/runtime/state.rs) now sit
  outside the rendering loops. [Sampler admission](../enge/live_sampler.py)
  prepares slot maps separately and commits them only after all graphs
  succeed. Portable and native state still need different representations.
- 17. The exclusive owner admits complete submissions directly into
  fallibly reserved action storage. The production boundary replaces
  the standalone harness and ring buffer. The [row layouts](../doc/live-callback-audit.md#native-action-rows)
  document opcode and target meanings. Offline and live effects use
  the same uFor action encoder.
- 18. Retain uFor's PPQN clock for frames. Its public advance result is
  rounded and cannot reconstruct rational tempo points. The host therefore
  integrates only tempo changes for the exact beat map. middy's timed
  message stream cannot replace merged tick and track-end handling.
  Keep uFor dependency selection and EnveLFO execution, with the shared
  collision fixture guarding enge's two host adapters. arpeg has no
  equivalent performance adapter. No sibling repository changes are needed.
- 19 through 21. The workflow index distinguishes host responsibilities,
  sampler layers and Patch types. The README drops migration and callback
  history from the introduction. The manual matrix now checks installed
  modules, license files, feature selection and score preparation outside
  the checkout. Both core and Rubber Band smoke checks passed locally.

The final macOS routine run with Rubber Band and callback allocation
checks required passed 2,297 tests with six serialization warnings.
Release-only qualification and the hosted platform matrix were not run.
Ruff and Rust formatting passed. The project-wide type and strict Clippy
checks still report the existing override and lint diagnostics.

## Fix first

### 1. Admit a live block atomically

`NativeLiveEngine.advance_into()` encodes and submits one source at a time,
then encodes and submits effects. Source encoding already edits voice and
context maps. If a later source or the effect encoder rejects an action, the
earlier queues and Python maps survive while the public frame stays unchanged.
Retrying can duplicate actions, reject a voice as already present, or find a
full queue. The native submission boundary has the same problem independently.
`push_batch()` can commit a 64-row chunk and then fail when the next chunk
cannot fit. The runtime can also accept more rows than its callback scratch can
drain and discover the mismatch after consuming batches.

Make admission build and reserve the complete block before publishing it.
Commit the voice/context maps alongside publication. Check both row capacity
and queue slots before copying the first chunk. Test a valid first source with
an invalid second source, an invalid effect action, and a 65-row submission to
a one-batch queue. A rejected block should preserve the last good checkpoint
and allow a corrected retry. [Host submission](../enge/live.py#L151),
[generated action encoder](../enge/synth.py#L2472),
[sampler action encoder](../enge/sample_instrument.py#L2619),
[queue publication and drain](../src/live.rs#L1477)

### 2. Reject invalid live operations before advancing sources

`LiveEngine.advance()` advances all sources before rejecting effect actions
when no effect chain is installed. It can likewise advance an earlier source
before a later source rejects its events, or finish all sources before the
effect engine rejects a block that exceeds its prepared size. The outer frame
is updated only on success, so the owner can no longer make a contiguous call.
Check the graph contract and validate inputs and actions before advancing.
Define an explicit recovery state for errors discovered after DSP starts.
Test a no-effect engine with a nonempty effect action list, then retry at the
same frame with an empty list. [Python live advance](../enge/live.py#L252),
[effect preflight](../enge/effects.py#L652)

### 3. Make the native failure latch visible to its Python owner

After a callback fails, Rust zeros subsequent output and returns success
without advancing its frame. The Python wrapper treats that success as a
completed block and updates its own frame and the source frames. It can even
submit fresh work into queues the failed runtime will never drain. The
silent-on-failure callback contract is useful for device buffers. The control
side needs a distinct failed status and must quarantine submissions and
timeline updates until restore. Test one callback failure, another advance
before recovery, then restore and compare against an uninterrupted render.
A similar ambiguity exists in `OfflineEffects.advance()`. An encoding or
processing error assigns `stopped_at`, the same field used for successful
tail completion. In the native offline path, the next call passes this to
Rust as a stopped flag, even if encoding failed before processing began.
Keep validation errors retryable and report DSP failures independently
from normal drain completion.
[Control-side commit](../enge/live.py#L175),
[failure latch](../src/live.rs#L1087), [latched callback](../src/live.rs#L1352),
[offline effect failure handling](../enge/effects.py#L688),
[native offline encoding and processing](../src/effects/runtime.rs#L521)

### 4. Validate a composite restore before changing any source

Both Python live owners restore sources in dictionary order. A missing or
incompatible later source can leave an earlier one rewound. The Python live
owner also restores effects after the sources. The native wrapper checks the
opaque Rust snapshot up front, but its source snapshots and top-level frame
are separate Python fields. A malformed or mismatched composite snapshot can
still damage the host side or put its clock out of step with the Rust clock.
Validate the entire snapshot and every component's frame and definition
before committing. Test a valid first source with an invalid second source,
and mismatched host and native frames. Check the original engine can keep
rendering after rejection. [Native wrapper restore](../enge/live.py#L205),
[Python wrapper restore](../enge/live.py#L319),
[native validation and restore](../src/live.rs#L1142)

### 5. Bind prepared live sources to one owner and one starting frame

The wrappers take a shallow copy of the source dictionary and mutate the
objects supplied by the caller. Native generated sources clone their Rust
runtime but retain their original Python voice/context maps. A second owner
can change those maps or overwrite a sampler's native slot indices. Assigning
the same source to two names in one owner has the same aliasing problem.
The host also starts at frame zero even when the supplied source has already
advanced. Rust accepts a set of generated runtimes with a shared nonzero
frame, so the two layers can disagree from construction.

Choose and enforce one ownership rule. The smallest current contract is to
admit fresh, distinct sources and reject reuse. Test a reused sampler behind a
different number of generated sources, a single object assigned twice, and
an already-advanced source. [Native construction](../enge/live.py#L47),
[Python construction](../enge/live.py#L229),
[sampler registration](../enge/sample_instrument.py#L2102),
[native starting frame](../src/live.rs#L331)

### 6. Keep Patch child identities distinct

The flattened name `patch-a-b-c` can denote child `c` of Patch `a-b` or
child `b-c` of Patch `a`. The Python and Rust expanders check for conflicts
with authored generator names but silently reuse a previously generated name.
The Python scheduling graph also assigns signal children to that flat key.
Distinct generators can therefore share a signal, event routing or random
identity. Allocate names from structured parent/child identities, or reject
ambiguous flattening while the existing identifiers are still on the wire.
Test the two pairs with different generator rates and different cue targets
on the offline and live paths. Also check that two bindings to the *same*
child still share its state. [Python expansion](../enge/synth.py#L653),
[Python scheduling graph](../enge/envelfo_graph.py#L51),
[Rust expansion](../src/runtime/preparation/patch_expansion.rs#L38)

### 7. Check native synth snapshot compatibility for filter order

The prepared Rust synth runtime carries `filter_after_amplitude`. Its
snapshot compatibility check compares filter definitions but omits their
position relative to the envelope. The low-level live runtime can therefore
accept filter memory captured from the other processing order. The Python
wrapper's authored-definition check protects its normal snapshot route.
Include the processing order in native compatibility and cover it with a
restore between two low-level runtimes with otherwise identical settings.
[Runtime field](../src/runtime.rs#L283),
[snapshot validation](../src/runtime.rs#L904),
[DSP order](../src/runtime.rs#L1186)

### 8. Bound preparation memory and make thread-affine disposal explicit

There are two distinct resource risks.

- Native live constructors accept caller-sized frame, action, and batch
  capacities. Products such as `action_capacity * 6` and the scratch array
  shapes are allocated directly. A request can cause a size overflow, panic,
  or an allocation failure instead of a diagnostic at preparation. Validate
  size arithmetic and bound the combined memory required by queues and
  scratch before constructing the state. Include a large request that fails
  before attempting allocation. [Live allocation](../src/live.rs#L315),
  [standalone queue allocation](../src/queue.rs#L26)
- `LiveRuntime`, the native offline effects owner, and both Rubber Band
  classes use PyO3's thread-affine `unsendable` classes. In pinned PyO3
  0.30.1, the thread checker reports an unraisable error and skips dropping
  the value if the last Python reference goes away on another thread.
  That can leak native graphs, scratch or Rubber Band handles during a
  threaded host's teardown. Specify creation, use and disposal on the
  owner thread. Provide an explicit owner-thread disposal path where a
  Python reference must outlive the audio worker. Verify the teardown
  with an off-thread final reference and instrumented owner-thread
  disposal. [Live owner](../src/live.rs#L295),
  [effect owner](../src/effects/runtime.rs#L91),
  [Rubber Band owners](../crates/rubberband/src/lib.rs#L12),
  [PyO3 pin](../Cargo.lock#L468)

### 9. Enforce the Rubber Band output budget inside the native drain

`RealtimeRubberBand` checks `max_buffer_frames` after the Rust stretcher
has collected all available output in a growing vector and returned the
array. The limit therefore bounds retained queue state after a successful
call, but a large ratio or final drain can allocate far beyond it first.
The native real-time retrieval loop also treats a zero-frame retrieval
after a positive availability report as success, including after marking
the stream ended. Give the native drain the remaining frame budget and
treat a no-progress retrieval as an error. Reuse the offline path's
explicit progress check. Test a tiny budget and a final block that would
exceed it. [Python budget](../enge/rubberband.py#L80),
[real-time drain](../crates/rubberband/src/lib.rs#L123),
[offline progress check](../crates/rubberband/src/lib.rs#L334)

## Rendering correctness and cost

### 10. Forward the imported tempo map to generated instruments

`read_midi()` preserves the PPQN tempo map. `render_midi()` supplies it to
sampler preparation and playback but drops it on the generated path.
`OfflineSynth` and `OfflineYamaha` already accept it and reject relevant
beat-clock generators when it is absent. Pass the map and the score timebase
through the renderer factory and the tempo-aware trace entry point. Test an
oscillator score and a Yamaha score with a beat-clock generator across an
off-grid tempo change. Preserve the existing supported backend profiles.
[MIDI tempo import](../enge/midi.py#L119),
[render dispatch](../enge/render.py#L170), [factory](../enge/render.py#L300),
[synth clock](../enge/synth.py#L2111),
[Yamaha clock](../enge/yamaha_instrument.py#L102)

### 11. Make the MIDI render end policy usable for long releases

`render_midi()` renders 250 ms after the file or last sampler start, then
rejects the entire render if any voice remains. A valid instrument whose
release is longer than 250 ms cannot render without an artificial pause in the
input. Add an explicit render-tail setting or a bounded drain policy with a
clear error for indefinite voices. Specify whether the boundary includes
pending delayed work and instrument-effect tails. Exercise releases on
either side of 250 ms and an intentionally unbounded case. Keep atomic
publication on failure. [Render end and voice check](../enge/render.py#L195),
[sampler bus tail handling](../enge/sample_instrument.py#L208)

### 12. Remove the RIFF size limit and double disk pass from FLAC export

`write_flac()` spools packed stereo PCM through a RIFF WAV file before
starting the encoder. RIFF size fields overflow at roughly four hours and
nine minutes for stereo 24-bit PCM at 48 kHz. Shorter renders still write and
reread the whole temporary WAV, and `writeframes()` updates its header on
every block. Stream raw PCM to the existing FLAC encoder, or reject an
unsupported size before rendering if the intermediate stays. A streaming
implementation needs bounded buffering, reliable child cleanup on encoder or
producer failure, and atomic publication only after both sides succeed.
Test late generator failure and an early encoder exit with an existing
destination. [PCM staging and publication](../enge/render.py#L260)

### 13. Index arrangement clips by active time and reuse source reads

`_arrangement_blocks()` scans every clip for every output block. Each
overlapping clip opens, seeks and closes its part file, even when the same
source is read on adjacent blocks or several clips use it. Sparse,
long arrangements pay for the full clip list each time. Use a sweep over
sorted start/end boundaries and reuse file readers within a bounded set.
Preserve accumulation order at overlaps. Verify output and peak on
reordered clips, shared sources and overlapping placements, then measure
file opens and work on a sparse arrangement. Treat a short read as an
I/O error with part, offset and expected frame count before reshape or
broadcasting can obscure the cause. [Arrangement mix loop](../enge/render.py#L391)

### 14. Avoid rendering zero-length spans during same-frame bursts

`render_actions()` invokes the renderer before each event, including when
the cursor is already at that event's frame. Groups of simultaneous
control, context and voice-start events can repeatedly walk voice state
and create empty arrays. Render only when the cursor moves. Preserve the
existing stable action order and confirm that a burst of same-frame events
produces the same post-event sample and snapshot. [Shared scheduler](../enge/synth.py#L2884)

### 15. Reduce up-front copies of long sample assets

`immutable_audio()` deliberately makes an owned copy, which keeps
caller mutations out of playback and binds the snapshot digest to stable
audio. Sampler preparation then calls `tobytes()` again solely to hash
that copy, temporarily materializing another full asset. Hash a contiguous
byte view of the owned audio and keep the existing fingerprint and
immutability. Measure peak memory with a long stereo asset and several
slots sharing it. [Sampler digest](../enge/sample_instrument.py#L357),
[immutable ownership](../enge/sampler.py#L180)

## Consolidation, names and verification

### 16. Give the large runtime files boundaries that match their responsibilities

`effects.py` and `src/effects/runtime.rs` are each over 3,600 lines.
The Python file handles authoring, backend selection, graph compilation,
frame execution and snapshot translation. The Rust file repeats processor
registration, dispatch and snapshot bookkeeping even though the processors
have their own modules. Adding an effect requires editing multiple parallel
lists. Keep the existing NumPy reference and Rust executor and move each
processor's compatibility and state import/export next to its existing
state. Keep graph scheduling and routing together. A processor addition
should have one definition of its fixed fields versus mutable state, with
tests for incompatible definitions and partial-block restore. Apply the same
boundary to the 3,390-line sampler module by separating offline rendering
from native live admission. Extract only alongside a behavioral fix.
For a smaller cleanup in arrangement rendering, `_ArrangementPart.input`
and `input_rate` are parsed but unused by the renderer. Check consumers of
the native plan before removing them from enge's Python projection.
[Effect engine and state](../enge/effects.py#L423),
[native graph translation](../enge/effects.py#L2471),
[Rust effect compatibility](../src/effects/runtime.rs#L3237),
[native sampler preparation](../enge/sample_instrument.py#L2102),
[arrangement plan projection](../enge/render.py#L42)

### 17. Consolidate the action boundary before adding more processors

Generated instruments, samplers and effects share six-float action rows with
numeric operation codes. Python emits positional lists while Rust casts
columns and dispatches numeric cases. The public-looking native
`ActionQueue` is used directly only by a test, and it has a different drain
path from the callback queue. Keep one queue implementation at the live
boundary. Define the action kind and field meanings in one place, validate
integer fields before conversion, and retain an allocation-free prepared
representation. Exercise real-equivalent queue boundaries instead of
certifying a separate harness. [Generated row writer](../enge/synth.py#L2868),
[sampler encoder](../enge/sample_instrument.py#L2619),
[Rust action dispatch](../src/runtime.rs#L1243), [queue harness](../src/queue.rs#L16)

### 18. Share project contracts where they already have a clear owner

- uFor already supplies exact PPQN frame conversion through `PpqnClock`.
  The MIDI importer independently integrates the same tempo events into a
  Python tempo map as well. Keep one authoritative exact-time calculation
  for both frame conversion and tempo points. middy's `Reader.timed()`
  is worth checking before moving adapters. Any replacement must preserve
  tie rounding, equal-tick tempo replacement and end-of-track silence.
  Keep frame assignment and musical policy in uFor or the host.
  [Import loop](../enge/midi.py#L124), [native clock adapter](../src/performance.rs#L475)
- uFor already supplies Patch dependency resolution. EnveLFO supplies the
  executor. The enge-specific composition of those pieces is implemented in
  Python expansion, Python scheduling preparation and Rust expansion.
  Share the generator identity, dependency and binding plan at the uFor
  boundary. Keep device routing and sample-clock observation in enge.
  Use the collision fixture in issue 6 as the first cross-language contract.
  [Python preparation](../enge/envelfo_graph.py#L10),
  [Rust preparation](../src/runtime/preparation/patch_expansion.rs#L13)
- arpeg's held-note and transport code belongs to its arpeggiator. The
  nearest enge code is the MIDI performance adapter, whose event addresses
  and loss handling already use a uFor contract. No concrete replacement
  emerged from comparing those responsibilities.
  [Performance adapter](../enge/performance.py#L19)

### 19. Disambiguate Patch, sampler, and live engine names

`presets.Patch` prepares an instrument score, while uFor's `Patch` is an
EnveLFO graph. README examples say `Patch.prepare_score()` without an import,
so both names look plausible. Qualify the names in examples and use an
instrument-specific name for the preset helper if its public API is revised.
`sampler.py` contains the sample voice/traversal layer while users instantiate
`OfflineSampler` and `PersistentSampler` from `sample_instrument.py`.
Describe those responsibilities in the API index before considering a
module rename. Document `LiveEngine`, `NativeLiveEngine` and
`LiveRuntime` by who owns admission, state and the processing thread.
Clarify `RenderReport.notes` as a count of input triggers. Arrangement
pre-roll can contribute to it, and one sampler trigger can start multiple
voices.
[Preset helper](../enge/presets.py#L13), [README example](../README.md#L587),
[sample voice layer](../enge/sampler.py#L1), [live owners](../enge/live.py#L30),
[arrangement report](../enge/render.py#L118)

### 20. Put current user workflows ahead of implementation history

The README reaches 649 lines and mixes recipes with fixed opcode profiles,
callback implementation details, benchmark history and developer handoffs.
The documentation index promises a generated API reference but provides no
link or navigation. Link directly to working entry points and supported
profiles. Keep release instructions, prerequisites, sample loading, routing,
ownership and recovery readily available. Move historical timings and
migration detail to maintainer material. Correct the MIDI renderer docstring
to include native noise, and the sampler-bus rejection message to include
hysteresis distortion and plate reverb, which its allowlist already accepts.
[README](../README.md), [documentation index](../doc/index.md),
[MIDI renderer docstring](../enge/render.py#L129),
[sampler-bus admission](../enge/sample_instrument.py#L2115)

### 21. Exercise the package platforms separately from release qualification

The cross-platform workflow runs manually and most jobs run tests from a
source checkout after `uv sync`. The non-editable port profile covers a
focused subset. A wheel or sdist can therefore lose build inputs or load a
checkout file in development and fail for an installed user. Add a small
installed-artifact smoke check using the existing workflow that imports the
extension and prepares one score from outside the checkout. Verify core and
Rubber Band artifact contents where each is offered. Keep the expensive
hardware reference suite on the pre-release path.
[Cross-platform workflow](../.github/workflows/test.yml#L4),
[build and test commands](../.github/workflows/test.yml#L77)

## Limits of this audit

The core Rust crate forbids local unsafe code in ordinary builds. The visible
unsafe boundaries are allocator instrumentation and Rubber Band FFI.
The planar Rubber Band buffers own their storage and keep the pointed-to
inner allocations stable. This pass did not establish a use-after-free,
dangling pointer, unchecked raw-pointer overrun or lock-order deadlock.
Thread-affine disposal, capacity failure, partial admission, and failed
timeline recovery are the concrete resource and liveness risks identified
above. Native device timing, concurrent hosts and foreign-library internals
still need targeted runtime verification.

## Additional work beyond the prompt

None.
