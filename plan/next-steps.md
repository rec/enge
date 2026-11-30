# Enge next steps

Implement live sampler LFO rate and depth modulation first. Specify choke-specific
release in parallel as an independent change. Both need portable uFor contracts
and enge playback tests. The uFor/SFZ workstream can handle opcode mapping and
pinned-sfizz comparisons once the portable semantics are agreed.

## Current baseline

Reviewed enge `bf6ba34` with its shared Python and Rust uFor pin at `33a436a`.
Enge already maps MIDI channel pressure to part controls and polyphonic key
pressure to keyed observations. uFor resolves the latter into initial trigger
controls and updates for matching sounding triggers. The sampler already uses
Rust uFor for offline-native trace preparation and prepares generator Patches
for live playback. Build on those paths and the existing snapshots. Existing
LFO rate commands provide phase-preserving point changes for named generators.
The missing capability is routing a live control to a running sampler LFO's
rate or depth.

## 1. Live sampler LFO rate and depth

1. Agree with uFor on portable parameter targets, units, bounds, and evaluation
   order in the Python and Rust preparation paths. Start with seconds-clock,
   elapsed-position voice LFOs. Use the existing part and trigger control
   scopes, smoothing and same-frame ordering. Channel pressure can affect
   every routed voice on the part. Key pressure applies to the matching key on
   that part, including overlapping triggers, and initializes new triggers from
   the latest observation. Agree on which supported generator forms the first
   SFZ fixtures require before limiting the prepared targets.
2. Use enveLFO's phase and activation-age state. A rate change integrates the
   old rate up to its effective boundary, then uses the new rate from that
   phase. Depth changes scale the waveform term around its center, with the
   existing delay and fade applied through the separate activation weight. At
   rate zero, phase holds while onset age continues. Specify the evaluation
   cadence for smoothed input so accumulated phase depends on elapsed time and
   the control history. Reuse static block sampling on constant spans and
   preserve each prepared generator's state ownership across output routes.
3. Carry the resolved inputs and continuation state through NumPy and native
   offline rendering and native live playback. Prepare routes and storage ahead
   of the live callback. Preserve phase anchor, effective rate, onset age and
   control smoothing across snapshot restore. Cover continuation during delay,
   fade and an input ramp using the existing snapshot mechanisms.

Use a deterministic fixture with an independently calculated phase and depth
trace, plus an audible sampler pitch or gain assertion. Render the same events
with single-frame, regular and irregular partitions. Put control changes on
and between block boundaries, including same-frame onset and pressure in both
orders. Check the first affected output frame, rate-only and depth-only changes,
simultaneous changes, zero rate and zero depth, overlapping notes on one key,
and isolation between keys and parts. Require partition and snapshot replay
agreement within each backend and numerical agreement across all three. Use the
existing live callback allocation checks for the new path.

Start at [sampler action delivery and generator setup](../enge/sample_instrument.py),
[offline LFO sampling](../enge/lfo.py), [native generators](../src/runtime/generators.rs)
and [the enveLFO contract](../doc/envelfo-contract.md).

## 2. Choke-specific release envelopes

The reviewed safaz checkout maps `off_mode=fast` to immediate and
`off_mode=normal` to ordinary envelope release. uFor also has a linear output
fade, which models a different gain curve from a retimed voice envelope.
The portable release action needs enough information to represent `off_time`
once its reference behavior is verified.

1. Extend uFor's choke rules and resolved voice-retirement actions with a
   release-duration override and an explicit loop-exit policy. Agree on the
   required exit timing and direction with the pinned-sfizz fixture owners.
   Cover continuous and until-release loops, and define cursor behavior during
   an overlap or turn for any forced exit. Keep the existing immediate, output
   fade and ordinary envelope-release semantics available. Let the importer
   translate SFZ's victim-side `off_by` and `off_time` into the portable rule.
2. Apply the override to the victim's amplitude envelope from its current level.
   Specify how a finite shaped release is retimed, including a voice already in
   release and how a captured approach or zero duration is handled. Preserve
   uFor's rule that another choke never extends an existing tail. Resolve
   simultaneous rules in uFor and make sustain, minimum hold, pending delayed
   starts and one-shots explicit in the contract. A choke is a voice retirement
   and generates no release-region trigger.
3. Apply the same resolved action in the offline sampler and live sample
   runtime. Keep generic release retiming in enveLFO if its existing envelope
   operations need extending. Keep loop-exit cursor semantics in uFor, with
   matching behavior in enge's NumPy cursor. Snapshot the effective envelope
   continuation and loop traversal state so restore during the tail reproduces
   both amplitude and sample position. Prepare any additional live state outside
   the callback.

Extend the existing retirement tests across NumPy, native offline and native
live playback. Use a shaped envelope and a sample with distinguishable loop and
tail frames so the assertions identify both the release endpoint and loop exit.
Cover repeated notes, repeated chokes of the same victim, choke during natural
release, same-frame layered starts, another part, sustain down and pedal-up,
pending delay and one-shot behavior. Restore snapshots immediately before and
during a choke tail and replay with a different block partition.

Start at [retirement regressions](../test/test_sample_retirement.py),
[sampler retirement dispatch](../enge/sample_instrument.py),
[native live sample actions](../src/live.rs) and [amplitude playback](../src/amplitude.rs).

## Library reuse and ownership

### enveLFO

Python already calls its runtime, and native playback uses `engelfo` for LFOs,
envelopes, stages and Patches. Reuse its phase-preserving rate command and
continuation state. Put any general-purpose modulation integration or release
retiming needed by both languages in enveLFO with standalone conformance tests.
Keep sample-frame scheduling, voice lifetime and audio block acceleration in
enge. Evaluate the upstream bounded Patch export and state fixes in `1a21917`
against enge's older Python and Rust pins before adding local queue fixes.
Qualify both pins together with the existing Patch and callback regressions.

### arpeg

Enge already receives uFor `CapturedPhrase` and `SourceNote` records and renders
selected sample regions. Arpeg owns capture, region selection, note scheduling
and its optional enveLFO expression bridge. Use those APIs for future
arpeggiated playback. Enge's [region player](../enge/sample_regions.py) takes
selected notes and handles decoded sample access and rendering. If Rust
integration needs an adapter from arpeg's marked-sample records to uFor's capture
records, put it on the producer side in arpeg.

### middy

Keep using middy for merged SMF records, typed MIDI messages and bounded live
input. The remaining candidate is timing glue in [the MIDI adapter](../enge/midi.py).
Middy's `smf.Timeline` calculates exact time, exposes decoded stream items and
enforces its own conversion rules. Enge consumes raw merged records for ordinals,
rejects SysEx and uses end-of-track timing for total duration. If both projects
need the same raw-record timing, expose it in middy and remove enge's tempo
extraction and private `MidiFileClock` binding after parity tests. The binding
already delegates to uFor's `PpqnClock`. Preserve round-to-even frame conversion,
uFor performance bindings and live frame admission in the audio host.

Keep dependency changes and any timing extraction separate from the sampler
features. Neither sampler feature requires an arpeg or middy change.

## Additional work beyond the prompt

None.
