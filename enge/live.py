"""Block-oriented ownership for heterogeneous persistent sound engines."""

from collections.abc import Mapping
from copy import copy

import numpy as np
from pydantic import BaseModel, ConfigDict
from ufor import audio_effects, instrument_trace

from . import _native, effects, fm, live_sampler, noise, sample_instrument, synth


class LiveEngineSnapshot(BaseModel, frozen=True):
    frame: int
    source_names: list[str]
    source_states: dict[str, object]
    effect_state: effects.EffectSnapshot | None

    model_config = ConfigDict(arbitrary_types_allowed=True)


class NativeLiveEngineSnapshot(BaseModel, frozen=True):
    frame: int
    source_names: list[str]
    source_states: dict[str, object]
    runtime: object

    model_config = ConfigDict(arbitrary_types_allowed=True)


class NativeLiveEngine:
    """Prepare actions in Python for one native generated-source callback owner."""

    def __init__(
        self,
        sources: dict[
            str,
            synth.PersistentSynth
            | fm.PersistentFM
            | noise.PersistentNoise
            | sample_instrument.PersistentSampler,
        ],
        maximum_block_frames: int,
        effect_chain: effects.PreparedEffects | None = None,
        action_capacity: int = 64,
        batch_capacity: int = 4,
    ) -> None:
        _validate_sources(sources)
        definitions = [s.definition for s in sources.values()]
        rates = {d.sample_rate for d in definitions}
        channels = {tuple(d.channels) for d in definitions}
        if len(rates) != 1 or len(channels) != 1:
            raise synth.EngineError(
                "Native live engine sources must share rate and channels"
            )
        self.sources = sources.copy()
        generated = {
            name: source
            for name, source in sources.items()
            if not isinstance(source, sample_instrument.PersistentSampler)
        }
        self.source_indices = {name: i for i, name in enumerate(generated)}
        self.sample_rate = rates.pop()
        self.channels = list(channels.pop())
        self.source_channels = self.channels.copy()
        self.host_widths = (
            {}
            if effect_chain is None
            else _prepare_live_inputs(
                effect_chain, self.sample_rate, self.source_channels, list(sources)
            )
        )
        self.maximum_block_frames = maximum_block_frames
        self.effect_chain = effect_chain
        self._runtime: _native.LiveRuntime | None = (
            _native.LiveRuntime(
                [s.runtime for s in generated.values()],
                maximum_block_frames,
                action_capacity,
                batch_capacity,
            )
            if generated
            else _native.LiveRuntime.empty(
                self.sample_rate,
                len(self.channels),
                maximum_block_frames,
                action_capacity,
            )
        )
        slots = {
            n: live_sampler.prepare_slots(
                s, self.runtime, batch_capacity, maximum_block_frames
            )
            for n, s in sources.items()
            if isinstance(s, sample_instrument.PersistentSampler)
        }
        if effect_chain is not None:
            source_routes = {
                n: list(slots[n][0].values())
                if isinstance(s, sample_instrument.PersistentSampler)
                else [self.source_indices[n]]
                for n, s in self.sources.items()
            }
            routes = [
                [-1]
                if isinstance(i.source, audio_effects.MainStream)
                else [-2]
                if isinstance(i.source, audio_effects.HostStream)
                else source_routes[i.source.instrument]
                for i in effect_chain.definition.inputs
            ]
            self.runtime.set_effect_graph(
                *effects.native_live_graph(effect_chain),
                batch_capacity,
                input_routes=routes,
            )
            effects.configure_native_generators(self.runtime, effect_chain)
            self.channels = effect_chain.channels.copy()
        self.frame = 0
        for name, source in self.sources.items():
            if isinstance(source, sample_instrument.PersistentSampler):
                (
                    source.native_sources,
                    source.native_controls,
                    source.native_generators,
                ) = slots[name]
                if source.effect_buses:
                    source.effect_buses.clear()
                    source._native_bus_owner = True
            source.live_owned = True

    @property
    def runtime(self) -> _native.LiveRuntime:
        if self._runtime is None:
            raise synth.EngineError("Native live engine is closed")
        return self._runtime

    def modular_faults(self) -> dict[str, dict[int, str]]:
        """Return silenced voice slots and their failing modules by source."""
        return {
            n: dict(f)
            for n, i in self.source_indices.items()
            if (f := self.runtime.modular_faults(i))
        }

    def close(self) -> None:
        """Release native queues and DSP state on the creating thread."""
        self._runtime = None

    def advance_into(
        self,
        actions: dict[str, list[instrument_trace.TraceAction]],
        effect_actions: list[audio_effects.EffectAction],
        start: int,
        end: int,
        output: np.ndarray,
        host_inputs: dict[str, np.ndarray] | None = None,
    ) -> None:
        if actions.keys() != self.sources.keys():
            raise synth.EngineError("Native live actions must address every source")
        if start != self.frame or end <= start:
            raise synth.EngineError(
                "Native live advance must be contiguous and nonempty"
            )
        if end - start > self.maximum_block_frames:
            raise synth.EngineError("Native live block exceeds its prepared maximum")
        if (
            output.shape != (end - start, len(self.channels))
            or output.dtype != np.float64
            or not output.flags.c_contiguous
            or not output.flags.writeable
        ):
            raise synth.EngineError(
                "Native live output must be writable C-contiguous float64 with "
                "shape (frames, channels)"
            )
        host = _validate_host_inputs(self.host_widths, host_inputs, end - start)
        if any(np.shares_memory(output, v) for v in host.values()):
            raise synth.EngineError("Native live output overlaps a host input")
        if self.effect_chain is None and effect_actions:
            raise synth.EngineError(
                "Native live effect actions require a host effect chain"
            )
        if self.runtime.failed():
            output.fill(0)
            raise synth.EngineError("Restore failed live runtime before advancing")
        # Encoders replace their address maps, except for part contexts which
        # grow in place. Keep staged records private until the block succeeds.
        staged = {n: copy(s) for n, s in self.sources.items()}
        batches: dict[int, np.ndarray] = {}
        for name, source in staged.items():
            if isinstance(source, sample_instrument.PersistentSampler):
                for index, encoded in source.native_live_actions(
                    actions[name], start, end, self.runtime
                ).items():
                    if len(encoded):
                        batches[index] = encoded
            else:
                index = self.source_indices[name]
                source.part_contexts = source.part_contexts.copy()
                encoded = source.native_live_actions(
                    actions[name],
                    start,
                    end,
                    self.runtime.active_slots(index),
                    self.runtime.active_contexts(index),
                )
                if len(encoded):
                    batches[index] = encoded
        effect_batch = None
        if self.effect_chain is not None and effect_actions:
            effect_batch = effects.native_live_actions(
                self.effect_chain, effect_actions, start, end
            )
        self.runtime.submit_block(batches, effect_batch)
        self.runtime.process_into(
            output,
            []
            if self.effect_chain is None
            else [
                host[i.source.stream]
                for i in self.effect_chain.definition.inputs
                if isinstance(i.source, audio_effects.HostStream)
            ],
        )
        for name, source in staged.items():
            owner = self.sources[name]
            if isinstance(source, sample_instrument.PersistentSampler):
                assert isinstance(owner, sample_instrument.PersistentSampler)
                owner.finish_native_live_block(end, self.runtime, source)
            else:
                assert isinstance(owner, synth.PersistentSynth)
                index = self.source_indices[name]
                owner.voices = source.voices
                owner.voice_triggers = source.voice_triggers
                owner.part_contexts = source.part_contexts
                owner.trigger_contexts = source.trigger_contexts
                owner.trigger_velocities = source.trigger_velocities
                owner.finish_native_live_block(
                    end,
                    self.runtime.active_slots(index),
                    self.runtime.active_contexts(index),
                )
        self.frame = end

    def snapshot(self) -> NativeLiveEngineSnapshot:
        return NativeLiveEngineSnapshot(
            frame=self.frame,
            source_names=list(self.sources),
            source_states={n: s.snapshot() for n, s in self.sources.items()},
            runtime=self.runtime.snapshot(),
        )

    def restore(self, snapshot: NativeLiveEngineSnapshot) -> None:
        if snapshot.source_names != list(self.sources):
            raise synth.EngineError("Snapshot belongs to different native live sources")
        if (
            not isinstance(snapshot.runtime, _native.LiveRuntimeSnapshot)
            or snapshot.frame != snapshot.runtime.frame
        ):
            raise synth.EngineError("Inconsistent native live snapshot frame")
        self.runtime.validate_snapshot(snapshot.runtime)
        _restore_sources(self.sources, snapshot)
        self.runtime.restore(snapshot.runtime)
        self.frame = snapshot.frame


class LiveEngine:
    """Own and mix prepared persistent sources and an optional effect graph."""

    def __init__(
        self,
        sources: dict[
            str,
            synth.PersistentSynth
            | fm.PersistentFM
            | noise.PersistentNoise
            | sample_instrument.PersistentSampler,
        ],
        effect_chain: effects.OfflineEffects | None = None,
    ) -> None:
        _validate_sources(sources)
        if effect_chain is not None and effect_chain.frame:
            raise synth.EngineError("Live engine requires fresh effects")
        definitions = [s.definition for s in sources.values()]
        rates = {d.sample_rate for d in definitions}
        channels = {tuple(d.channels) for d in definitions}
        if len(rates) != 1 or len(channels) != 1:
            raise synth.EngineError("Live engine sources must share rate and channels")
        self.sources = sources.copy()
        self.sample_rate = rates.pop()
        self.channels = list(channels.pop())
        self.source_channels = self.channels.copy()
        self.effects = effect_chain
        self.host_widths: dict[str, int] = {}
        if effect_chain is not None:
            self.host_widths = _prepare_live_inputs(
                effect_chain.definition,
                self.sample_rate,
                self.source_channels,
                list(sources),
            )
            self.channels = effect_chain.definition.channels.copy()
        self.frame = 0
        self.failed = False
        for source in self.sources.values():
            source.live_owned = True

    def advance(
        self,
        actions: dict[str, list[instrument_trace.TraceAction]],
        effect_actions: list[audio_effects.EffectAction],
        start: int,
        end: int,
        host_inputs: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        if self.failed:
            raise synth.EngineError("Restore failed live engine before advancing")
        if actions.keys() != self.sources.keys():
            raise synth.EngineError("Live engine actions must address every source")
        if start != self.frame or end <= start:
            raise synth.EngineError(
                "Live engine advance must be contiguous and nonempty"
            )
        host = _validate_host_inputs(self.host_widths, host_inputs, end - start)
        if self.effects is None and effect_actions:
            raise synth.EngineError("Live engine has no effect chain")
        if self.effects is not None:
            self.effects.prepare_actions(effect_actions, start, end)
        if any(
            a.tick < start or a.tick >= end for batch in actions.values() for a in batch
        ):
            raise synth.EngineError("actions must belong to the rendered interval")
        output = np.zeros((end - start, len(self.source_channels)))
        rendered: dict[str, np.ndarray] = {}
        self.failed = True
        for name, source in self.sources.items():
            rendered[name] = source.advance(actions[name], start, end)
            output += rendered[name]
        if self.effects is not None:
            inputs = {
                i.name: output
                if isinstance(i.source, audio_effects.MainStream)
                else host[i.source.stream]
                if isinstance(i.source, audio_effects.HostStream)
                else rendered[i.source.instrument]
                for i in self.effects.definition.definition.inputs
            }
            output = self.effects.advance(inputs, effect_actions, start, end)
        self.frame = end
        self.failed = False
        return output

    def advance_into(
        self,
        actions: dict[str, list[instrument_trace.TraceAction]],
        effect_actions: list[audio_effects.EffectAction],
        start: int,
        end: int,
        output: np.ndarray,
        host_inputs: dict[str, np.ndarray] | None = None,
    ) -> None:
        if (
            output.shape != (end - start, len(self.channels))
            or output.dtype != np.float64
            or not output.flags.c_contiguous
            or not output.flags.writeable
        ):
            raise synth.EngineError(
                "Live engine output must be writable C-contiguous float64 with "
                "shape (frames, channels)"
            )
        output[:] = self.advance(actions, effect_actions, start, end, host_inputs)

    def snapshot(self) -> LiveEngineSnapshot:
        if self.failed:
            raise synth.EngineError("Cannot snapshot failed live engine")
        return LiveEngineSnapshot(
            frame=self.frame,
            source_names=list(self.sources),
            source_states={n: s.snapshot() for n, s in self.sources.items()},
            effect_state=None if self.effects is None else self.effects.snapshot(),
        )

    def restore(self, snapshot: LiveEngineSnapshot) -> None:
        if snapshot.source_names != list(self.sources):
            raise synth.EngineError("Snapshot belongs to different live sources")
        if (snapshot.effect_state is None) != (self.effects is None):
            raise synth.EngineError("Snapshot belongs to a different live effect chain")
        _restore_sources(self.sources, snapshot, self.effects)
        self.frame = snapshot.frame
        self.failed = False


def _validate_sources(
    sources: Mapping[str, synth.PersistentSynth | sample_instrument.PersistentSampler],
) -> None:
    if not sources:
        raise synth.EngineError("Live engine requires at least one source")
    if len({id(s) for s in sources.values()}) != len(sources) or any(
        s.frame or s.live_owned for s in sources.values()
    ):
        raise synth.EngineError("Live engine requires fresh, distinct sources")


def _restore_sources(
    sources: Mapping[str, synth.PersistentSynth | sample_instrument.PersistentSampler],
    snapshot: LiveEngineSnapshot | NativeLiveEngineSnapshot,
    chain: effects.OfflineEffects | None = None,
) -> None:
    if snapshot.source_states.keys() != sources.keys():
        raise synth.EngineError("Incomplete live snapshot")
    for state in snapshot.source_states.values():
        clock = (
            state.state
            if isinstance(state, sample_instrument.PersistentSamplerSnapshot)
            else state
        )
        if getattr(clock, "frame", None) != snapshot.frame:
            raise synth.EngineError("Inconsistent live source frame")
    effect_state = (
        snapshot.effect_state if isinstance(snapshot, LiveEngineSnapshot) else None
    )
    if effect_state is not None and effect_state.frame != snapshot.frame:
        raise synth.EngineError("Inconsistent live effect frame")
    previous = {n: s.snapshot() for n, s in sources.items()}
    committed = False
    try:
        for name, source in sources.items():
            source.restore(snapshot.source_states[name])  # ty: ignore[invalid-argument-type]
        if chain is not None and effect_state is not None:
            chain.restore(effect_state)
        committed = True
    finally:
        if not committed:
            for name, source in sources.items():
                source.restore(previous[name])


def _prepare_live_inputs(
    definition: effects.PreparedEffects,
    rate: int,
    channels: list[str],
    source_names: list[str],
) -> dict[str, int]:
    if definition.sample_rate != rate:
        raise synth.EngineError("Live effects must match the source sample rate")
    hosts: dict[str, int] = {}
    for input in definition.definition.inputs:
        source = input.source
        if isinstance(source, audio_effects.HostStream):
            width = len(input.channels)
            if source.stream in hosts and hosts[source.stream] != width:
                raise synth.EngineError(
                    "Live host stream has inconsistent channel widths"
                )
            hosts[source.stream] = width
        else:
            if input.channels != channels:
                raise synth.EngineError(
                    "Live source input must match its channel layout"
                )
            if isinstance(source, audio_effects.InstrumentStream):
                if source.instrument not in source_names:
                    raise synth.EngineError(
                        "Live effect input references an unknown source"
                    )
                if source.tap != "pre_effect":
                    raise synth.EngineError(
                        "Live sources have no post-effect instrument tap"
                    )
    return hosts


def _validate_host_inputs(
    widths: dict[str, int], inputs: dict[str, np.ndarray] | None, frames: int
) -> dict[str, np.ndarray]:
    values = {} if inputs is None else inputs
    if values.keys() != widths.keys():
        raise synth.EngineError("Live host inputs do not match the prepared graph")
    for name, width in widths.items():
        value = values[name]
        if (
            value.shape != (frames, width)
            or value.dtype != np.float64
            or not np.all(np.isfinite(value))
        ):
            raise synth.EngineError(f"Invalid live host input {name}")
    return values
