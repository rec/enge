# Enge next steps

## Choke-specific release envelopes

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

Put general-purpose release retiming needed by both languages in enveLFO with
standalone conformance tests. Keep sample-frame scheduling and voice lifetime
in enge.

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
