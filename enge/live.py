"""Block-oriented ownership for heterogeneous persistent sound engines."""

from collections.abc import Mapping
from copy import copy
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from ufor import audio_effects, instrument_trace

from . import _native, effects, fm, live_sampler, noise, sample_instrument, synth

type BlockSource = (
    synth.PersistentSynth
    | synth.OfflineSynth
    | fm.OfflineFM
    | noise.OfflineNoise
    | sample_instrument.OfflineSampler
)


class LiveEngineSnapshot(BaseModel, frozen=True):
    frame: int
    source_names: list[str]
    source_states: dict[str, object]
    effect_state: effects.EffectSnapshot | None
    instrument_states: dict[str, effects.EffectSnapshot] = Field(default_factory=dict)
    alignment: dict[tuple[str, str], np.ndarray] = Field(default_factory=dict)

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
        *,
        instrument_effects: Mapping[str, effects.PreparedEffects] | None = None,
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
        self.instrument_effects = _attachments(
            instrument_effects,
            list(sources),
            self.sample_rate,
            self.channels,
            maximum_block_frames,
        )
        latency = max(
            (g.latency_frames for g in self.instrument_effects.values()), default=0
        )
        self.latency_frames = latency + (
            effect_chain.latency_frames if effect_chain else 0
        )
        self.host_widths = (
            {}
            if effect_chain is None
            else _prepare_live_inputs(
                effect_chain,
                self.sample_rate,
                self.source_channels,
                list(sources),
                self.instrument_effects,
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
        source_routes = {
            n: list(slots[n][0].values())
            if isinstance(s, sample_instrument.PersistentSampler)
            else [self.source_indices[n]]
            for n, s in self.sources.items()
        }
        self.insert_indices = {n: i for i, n in enumerate(self.instrument_effects)}
        bus = 0
        for name, source in sources.items():
            count = (
                len(source.effect_buses)
                if isinstance(source, sample_instrument.PersistentSampler)
                else 0
            )
            if graph := self.instrument_effects.get(name):
                self.runtime.set_effect_graph(
                    *effects.native_live_graph(graph), batch_capacity
                )
                effects.configure_native_generators(self.runtime, graph)
                self.runtime.attach_instrument(
                    source_routes[name],
                    list(range(bus, bus + count)),
                    graph.model_dump_json(exclude={"audio"}),
                    latency - graph.latency_frames,
                )
            bus += count
        if effect_chain is not None:
            routes = [
                [-1]
                if isinstance(i.source, audio_effects.MainStream)
                else [-2]
                if isinstance(i.source, audio_effects.HostStream)
                else [-3 - self.insert_indices[i.source.instrument]]
                if i.source.tap == "post_effect"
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
        if latency:
            self.runtime.set_mix_latency(latency)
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
        *,
        instrument_effect_actions: Mapping[str, list[audio_effects.EffectAction]]
        | None = None,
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
        inserts = _batches(instrument_effect_actions, self.instrument_effects)
        self.runtime.submit_block(
            batches,
            effect_batch,
            {
                self.insert_indices[n]: effects.native_live_actions(
                    self.instrument_effects[n], batch, start, end
                )
                for n, batch in inserts.items()
                if batch
            },
        )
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
        sources: Mapping[str, BlockSource],
        effect_chain: effects.OfflineEffects | None = None,
        *,
        instrument_effects: Mapping[str, effects.PreparedEffects] | None = None,
        backend: Literal["numpy", "native"] | None = None,
    ) -> None:
        _validate_sources(sources)
        if effect_chain is not None and effect_chain.frame:
            raise synth.EngineError("Live engine requires fresh effects")
        definitions = [s.definition for s in sources.values()]
        rates = {d.sample_rate for d in definitions}
        channels = {tuple(d.channels) for d in definitions}
        if len(rates) != 1 or len(channels) != 1:
            raise synth.EngineError("Live engine sources must share rate and channels")
        self.sources = dict(sources)
        self.sample_rate = rates.pop()
        self.channels = list(channels.pop())
        self.source_channels = self.channels.copy()
        self.effects = effect_chain
        prepared = _attachments(
            instrument_effects, list(sources), self.sample_rate, self.channels
        )
        self.instrument_effects = {
            n: effects.OfflineEffects(
                g,
                backend
                if backend is not None
                else effect_chain.backend
                if effect_chain
                else "numpy",
            )
            for n, g in prepared.items()
        }
        self._latency = max((g.latency_frames for g in prepared.values()), default=0)
        self.latency_frames = self._latency + (
            effect_chain.definition.latency_frames if effect_chain else 0
        )
        self._alignment: dict[tuple[str, str], np.ndarray] = {}
        self._dry: set[str] = set()
        self.host_widths: dict[str, int] = {}
        if effect_chain is not None:
            self.host_widths = _prepare_live_inputs(
                effect_chain.definition,
                self.sample_rate,
                self.source_channels,
                list(sources),
                prepared,
            )
            self._dry = {
                i.source.instrument
                for i in effect_chain.definition.definition.inputs
                if isinstance(i.source, audio_effects.InstrumentStream)
                and i.source.tap == "pre_effect"
            }
            self.channels = effect_chain.definition.channels.copy()
        for n in self.sources:
            graph = prepared.get(n)
            delay = self._latency - (graph.latency_frames if graph else 0)
            if delay:
                self._alignment["main", n] = np.zeros(
                    (delay, len(self.source_channels))
                )
        if self._latency:
            for n in self._dry:
                self._alignment["dry", n] = np.zeros(
                    (self._latency, len(self.source_channels))
                )
            for n, width in self.host_widths.items():
                self._alignment["host", n] = np.zeros((self._latency, width))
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
        *,
        instrument_effect_actions: Mapping[str, list[audio_effects.EffectAction]]
        | None = None,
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
        batches = _batches(instrument_effect_actions, self.instrument_effects)
        for n, renderer in self.instrument_effects.items():
            renderer.prepare_actions(batches.get(n, []), start, end)
        if any(
            a.tick < start or a.tick >= end for batch in actions.values() for a in batch
        ):
            raise synth.EngineError("actions must belong to the rendered interval")
        output = np.zeros((end - start, len(self.source_channels)))
        rendered: dict[str, np.ndarray] = {}
        dry: dict[str, np.ndarray] = {}
        self.failed = True
        for name, source in self.sources.items():
            if (
                name in self._dry
                and isinstance(source, sample_instrument.OfflineSampler)
                and source.effect_buses
            ):
                block, direct = source.advance_with_dry_tap(actions[name], start, end)
            else:
                direct = block = source.advance(actions[name], start, end)
            if name in self._dry:
                dry[name] = self._align("dry", name, direct)
            batch = batches.get(name, [])
            if renderer := self.instrument_effects.get(name):
                port = renderer.definition.definition.inputs[0].name
                block = renderer.advance({port: block}, batch, start, end)
            rendered[name] = self._align("main", name, block)
            for action in batch:
                if (
                    isinstance(action, audio_effects.StopAction)
                    and ("main", name) in self._alignment
                ):
                    rendered[name][action.tick - start :] = 0
                    self._alignment["main", name].fill(0)
            output += rendered[name]
        if self.effects is not None:
            host = {n: self._align("host", n, v) for n, v in host.items()}
            inputs = {
                i.name: output
                if isinstance(i.source, audio_effects.MainStream)
                else host[i.source.stream]
                if isinstance(i.source, audio_effects.HostStream)
                else dry[i.source.instrument]
                if i.source.tap == "pre_effect"
                else rendered[i.source.instrument]
                for i in self.effects.definition.definition.inputs
            }
            output = self.effects.advance(inputs, effect_actions, start, end)
        self.frame = end
        self.failed = False
        return output

    def _align(self, kind: str, name: str, block: np.ndarray) -> np.ndarray:
        history = self._alignment.get((kind, name))
        if history is None:
            return block
        combined = np.concatenate((history, block))
        history[:] = combined[len(block) :]
        return combined[: len(block)]

    def advance_into(
        self,
        actions: dict[str, list[instrument_trace.TraceAction]],
        effect_actions: list[audio_effects.EffectAction],
        start: int,
        end: int,
        output: np.ndarray,
        host_inputs: dict[str, np.ndarray] | None = None,
        *,
        instrument_effect_actions: Mapping[str, list[audio_effects.EffectAction]]
        | None = None,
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
        output[:] = self.advance(
            actions,
            effect_actions,
            start,
            end,
            host_inputs,
            instrument_effect_actions=instrument_effect_actions,
        )

    def snapshot(self) -> LiveEngineSnapshot:
        if self.failed:
            raise synth.EngineError("Cannot snapshot failed live engine")
        return LiveEngineSnapshot(
            frame=self.frame,
            source_names=list(self.sources),
            source_states={n: s.snapshot() for n, s in self.sources.items()},
            effect_state=None if self.effects is None else self.effects.snapshot(),
            instrument_states={
                n: g.snapshot() for n, g in self.instrument_effects.items()
            },
            alignment={k: v.copy() for k, v in self._alignment.items()},
        )

    def restore(self, snapshot: LiveEngineSnapshot) -> None:
        if snapshot.source_names != list(self.sources):
            raise synth.EngineError("Snapshot belongs to different live sources")
        if (snapshot.effect_state is None) != (self.effects is None):
            raise synth.EngineError("Snapshot belongs to a different live effect chain")
        if (
            snapshot.instrument_states.keys() != self.instrument_effects.keys()
            or snapshot.alignment.keys() != self._alignment.keys()
            or any(
                v.shape != self._alignment[k].shape
                or v.dtype != np.float64
                or not np.isfinite(v).all()
                for k, v in snapshot.alignment.items()
            )
            or any(
                s.frame != snapshot.frame for s in snapshot.instrument_states.values()
            )
        ):
            raise synth.EngineError("Inconsistent instrument effect snapshot")
        restored = {}
        for n, g in self.instrument_effects.items():
            instance = effects.OfflineEffects(g.definition, g.backend)
            instance.restore(snapshot.instrument_states[n])
            restored[n] = instance
        _restore_sources(self.sources, snapshot, self.effects)
        self.instrument_effects = restored
        self._alignment = {k: v.copy() for k, v in snapshot.alignment.items()}
        self.frame = snapshot.frame
        self.failed = False


def _validate_sources(
    sources: Mapping[str, BlockSource],
) -> None:
    if not sources:
        raise synth.EngineError("Live engine requires at least one source")
    if len({id(s) for s in sources.values()}) != len(sources) or any(
        s.frame or s.live_owned for s in sources.values()
    ):
        raise synth.EngineError("Live engine requires fresh, distinct sources")


def _restore_sources(
    sources: Mapping[str, BlockSource],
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


def _batches(
    actions: Mapping[str, list[audio_effects.EffectAction]] | None,
    graphs: Mapping[str, object],
) -> Mapping[str, list[audio_effects.EffectAction]]:
    if actions is None:
        return {}
    if not actions.keys() <= graphs.keys():
        raise synth.EngineError("Actions address an unattached instrument effect")
    return actions


def _attachments(
    graphs: Mapping[str, effects.PreparedEffects] | None,
    names: list[str],
    rate: int,
    channels: list[str],
    maximum: int | None = None,
) -> dict[str, effects.PreparedEffects]:
    if not graphs:
        return {}
    if not graphs.keys() <= set(names):
        raise synth.EngineError("Instrument effect references an unknown source")
    for name, graph in graphs.items():
        definition = graph.definition
        if (
            definition.scope != audio_effects.AttachmentScope.instrument
            or definition.owner != name
        ):
            raise synth.EngineError("Instrument effect must match the instrument owner")
        if len(definition.inputs) != 1 or not isinstance(
            definition.inputs[0].source, audio_effects.MainStream
        ):
            raise synth.EngineError(
                "Instrument attachment requires a main-only effect graph"
            )
        if (
            graph.sample_rate != rate
            or graph.channels != channels
            or definition.inputs[0].channels != channels
        ):
            raise synth.EngineError(
                "Instrument effect must match the sample rate and channel layout"
            )
        if maximum is not None and maximum > definition.maximum_block_frames:
            raise synth.EngineError(
                "Instrument effect cannot fit the live block capacity"
            )
    return {n: graphs[n] for n in names if n in graphs}


def _prepare_live_inputs(
    definition: effects.PreparedEffects,
    rate: int,
    channels: list[str],
    source_names: list[str],
    attachments: Mapping[str, effects.PreparedEffects],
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
                if source.tap == "post_effect" and source.instrument not in attachments:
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
