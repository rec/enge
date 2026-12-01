# Resumable sampler trace preparation

## First use

Prepare successive frame windows for one enge sampler without replaying the
event prefix. Round-robin and seeded random choices, voice IDs, and admission
must match a single uFor trace over the same events. Restore a checkpoint and
continue with a different block partition to the same actions and audio.

## uFor contract

Extend the existing sampler trace machine with a windowed operation outside the
audio callback. Reuse `SelectionState::from_snapshot` for take counters and
selection history. The current final `SampleSnapshot` decodes voices, triggers,
and selection state. Resuming the whole machine also requires the next voice ID,
part sustain and latest key velocities, and pending grid starts with their
original events and chosen slots. Derive fields from existing state where the
derivation is exact. Use a distinct continuation type if the final snapshot
cannot represent a genuine mid-trace checkpoint without changing its meaning.

Use consecutive half-open input windows. A window admits all events at each
included frame in ordinal order, then dispatches starts due at that frame using
the existing uFor ordering and cancellation rules. Keep starts due at or after
the exclusive end in the checkpoint. An empty window can advance time and emit
due starts. The whole-file operation should use the same event processing and
keep its existing end-of-input flush. Validate checkpoints against the same
prepared sampler and fixed tempo map before admitting new events. Dynamic
transport changes need their own contract.

## Enge integration

Expose the windowed operation beside prepared sampler trace conversion. Feed
the returned actions into the existing offline and native live renderers. The
caller owns the source-event cursor and saves the uFor continuation and enge
renderer snapshot at the same frame. The uFor checkpoint holds musical and
admission state. The enge snapshot holds sounding tails, pending audio starts,
sample cursors, controls, effects, and audio allocation state. Restore both
against the same prepared score, clock, and decoded assets before submitting the
next window. Keep JSON, validation, and event preparation on the host side.

## Verification

First compare one-shot and windowed action streams in uFor. Split immediately
before and at a quantized onset, sustain release, and simultaneous choke. Cover
cycle, random and shuffle selection, per-key pressure, reused trigger IDs, empty
windows, and restore with invalid checkpoint references. Then reuse existing
enge sampler fixtures to compare audio before and after checkpoint restore in
NumPy, native offline, and native live. Include a native callback allocation
check. Both layers must preserve the ordering of same-frame actions.

## Additional work beyond the prompt

None.
