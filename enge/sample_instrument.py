"""Offline sample instruments driven by prepared uFor actions."""

from collections.abc import Sequence
from fractions import Fraction
from hashlib import sha256
from json import dumps
from math import isfinite, pi
from typing import Annotated, Literal

import numpy as np
from envelfo import patch
from envelfo.audio_lfo import AudioLFO, AudioLFOState
from envelfo.callback_envelope import CallbackControl, CallbackEnvelope
from envelfo.stage_capture import StageEntryEnvelope
from pydantic import ConfigDict, Field, TypeAdapter
from ufor import audio_effects, instrument_trace
from ufor.approach import ExponentialApproach
from ufor.base import Model
from ufor.control import TempoMap
from ufor.envelfo import LFO, Envelope, Patch
from ufor.events import PerformanceEvent
from ufor.samples import (
    crossfade,
    enums,
    instrument,
    playback,
    processing,
    trace,
)
from ufor.streams import AudioType

from . import (
    _native,
    control,
    effects,
    filters,
    sampler,
    synth,
)

STEREO_TARGETS = ("stereo_balance", "stereo_width", "stereo_position")
_TRACE_ACTIONS = TypeAdapter(list[trace.Action])


class PreparedSpatial(Model, frozen=True):
    stereo: bool
    pair_start: int
    full_matrix: bool

    @property
    def targets(self) -> tuple[str, ...]:
        if self.full_matrix:
            return STEREO_TARGETS
        return ("stereo_balance",) if self.stereo else ("pan",)


class PreparedSampler(Model, frozen=True):
    document: instrument.SampleInstrumentScore
    native_slots: _native.PreparedSampleSlots = Field(exclude=True)
    authored_settings: processing.SamplerSoundSettings | None = Field(
        default=None, exclude=True
    )
    authored_slot_settings: dict[str, processing.SamplerSoundSettings] = Field(
        default_factory=dict, exclude=True
    )
    sample_rate: int
    channels: list[str]
    samples: dict[str, sampler.PreparedSample]
    settings: dict[str, processing.SamplerSoundSettings]
    routes: dict[str, list[list[float]]]
    spatial_targets: dict[str, PreparedSpatial] = Field(default_factory=dict)
    equalizer: dict[str, list[processing.BiquadCoefficients]]
    audio_digests: dict[str, str]
    slot_playback: dict[str, _native.PreparedSlotPlayback] = Field(exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)


class SampleVoiceSnapshot(Model, frozen=True):
    voice_id: str
    part: str
    trigger_id: str | None
    template: str
    renderer: sampler.SampleVoiceRenderer | sampler.GeneratedVoiceRenderer
    instrument_sources: dict[str, int]
    slot_sources: dict[str, int]
    crossfade_sources: list[int]
    key: int | None = Field(default=None, exclude_if=lambda v: v is None)
    attack: trace.CallbackAttack | None = Field(
        default=None, exclude_if=lambda v: v is None
    )


class EnvelopeCallback(Model, frozen=True):
    start: int = Field(strict=True, ge=0)
    end: int = Field(strict=True, gt=0)
    actions: list[trace.Action]
    carried: dict[str, dict[str, float]]
    key_pressure_values: dict[str, dict[int, Annotated[float, Field(ge=0, le=1)]]] = (
        Field(default_factory=dict, exclude_if=lambda v: not v)
    )
    key_pressure_carried: dict[
        str,
        dict[Annotated[int, Field(ge=0, le=127)], Annotated[float, Field(ge=0, le=1)]],
    ] = Field(default_factory=dict, exclude_if=lambda v: not v)


class CallbackPressureVoice(Model, frozen=True):
    part: str
    trigger_id: str | None
    template: str
    key: int | None
    start: int


class SamplerSnapshot(Model, frozen=True):
    control_interval: int = Field(strict=True, gt=0)
    definition: instrument.SampleInstrumentScore
    audio_digests: dict[str, str]
    frame: int
    voices: list[SampleVoiceSnapshot]
    pending: list[trace.VoiceStart]
    contexts: list[synth.ControlContext]
    lfos: list[synth.LFOSource]
    envelopes: list[synth.EnvelopeSource]
    patches: list[synth.PatchState]
    graphs: dict[str, patch.PatchState]
    audio_lfos: dict[str, dict[str, AudioLFOState]] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )
    backend: Literal["numpy", "native"]
    envelope_callback: EnvelopeCallback | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    callback_depth_states: dict[str, list[control.CallbackControlState]] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )
    callback_depth_default: list[control.CallbackControlState] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    key_pressures: dict[
        str,
        dict[Annotated[int, Field(ge=0, le=127)], Annotated[float, Field(ge=0, le=1)]],
    ] = Field(default_factory=dict, exclude_if=lambda v: not v)
    callback_voice_slots: dict[str, Annotated[int, Field(ge=0, strict=True)]] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )
    envelope_controller_numbers: dict[str, int] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )
    tempo_map: TempoMap | None = Field(default=None, exclude_if=lambda v: v is None)
    effect_buses: dict[str, effects.EffectSnapshot] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )


class PersistentSamplerSnapshot(Model, frozen=True):
    state: SamplerSnapshot
    voice_capacity: int
    action_capacity: int
    native_voices: dict[str, "NativeSampleVoice"]
    context_capacity: int
    native_contexts: list["NativeSampleContext"]
    native_loop_values: dict[str, dict[str, float]] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )


class NativeSampleContext(Model, frozen=True):
    source: int
    index: int
    part: str
    trigger_id: str | None
    key: int | None = Field(default=None, strict=True, exclude_if=lambda v: v is None)


class NativeSampleControls(Model, frozen=True):
    names: list[str]
    scopes: list[str]
    events: dict[int, str]
    callback_depths: bool
    key_pressure_controls: dict[int, int]
    per_key_pressure_controls: list[int]


class NativeSampleGenerators(Model, frozen=True):
    lfos: dict[str, list[int]]
    voice_lfos: dict[str, list[int]]
    envelopes: dict[str, list[int]]
    stages: dict[str, list[int]]
    scopes: list[str]
    patch_targets: list[str]


class NativeSampleVoice(Model, frozen=True):
    part: str
    trigger_id: str | None
    source: int
    slot: int
    started_frame: int
    trigger: enums.TriggerKind
    key: int | None = Field(default=None, exclude_if=lambda v: v is None)
    attack: trace.CallbackAttack | None = Field(
        default=None, exclude_if=lambda v: v is None
    )


class _EffectBus:
    def __init__(
        self,
        bus: instrument.EffectBus,
        channels: list[str],
        sample_rate: int,
        backend: Literal["numpy", "native"],
        tempo_map: TempoMap | None,
    ) -> None:
        prepared = effects.prepare(bus.graph, sample_rate, tempo_map=tempo_map)
        self.renderer = effects.OfflineEffects(prepared, backend)
        self.input_name = bus.graph.inputs[0].name
        self.input_channels = tuple(channels.index(c) for c in bus.input_channels)
        self.maximum_block_frames = bus.graph.maximum_block_frames
        self.returns = [
            (prepared.channels.index(r.input), channels.index(r.output), r.gain)
            for r in bus.returns
        ]

    def mix_returns(self, inputs: np.ndarray, output: np.ndarray, start: int) -> None:
        # A quiet span may still contain a tail, and later voices can feed the bus.
        for offset in range(0, len(inputs), self.maximum_block_frames):
            end = min(len(inputs), offset + self.maximum_block_frames)
            rendered = self.renderer.advance(
                {self.input_name: inputs[offset:end]}, [], start + offset, start + end
            )
            for source, target, gain in self.returns:
                output[offset:end, target] += rendered[:, source] * gain


def prepare_trace(
    definition: instrument.SampleInstrument | PreparedSampler,
    events: list[PerformanceEvent],
    seed: int,
    *,
    tempo_map: TempoMap | None = None,
    sample_rate: int | None = None,
    max_records: int = 10_000,
) -> trace.SampleTrace:
    """Prepare sampler actions in Rust uFor, reusing resolved slots when available.

    Onset grids use the prepared output rate or an explicit rate for a bare
    instrument. The record limit applies when decoding the score and clock.
    """
    documents = [e.model_dump_json() for e in events]
    clock = None
    if tempo_map is not None:
        rate = (
            definition.sample_rate
            if isinstance(definition, PreparedSampler)
            else sample_rate
        )
        if type(rate) is not int or rate <= 0:
            raise synth.EngineError(
                "Sampler tempo map requires a positive integer sample rate"
            )
        if sample_rate is not None and sample_rate != rate:
            raise synth.EngineError(
                "Sampler tempo map rate must match the prepared output rate"
            )
        clock = (tempo_map.model_dump_json(), rate)
    if isinstance(definition, PreparedSampler):
        prepared = definition.native_slots.prepare_trace(documents, seed, clock=clock)
    else:
        prepared = _native.prepare_sampler_trace(
            definition.model_dump_json(),
            documents,
            seed,
            clock=clock,
            max_records=max_records,
        )
    return trace.SampleTrace.model_validate_json(prepared)


def prepare_trace_window(
    definition: PreparedSampler,
    events: list[PerformanceEvent],
    seed: int,
    start_frame: int,
    end_frame: int,
    *,
    tempo_map: TempoMap | None = None,
    checkpoint: str | None = None,
    callback_voices: list[trace.CallbackVoice] | None = None,
) -> tuple[list[trace.Action], str]:
    """Prepare actions in [start_frame, end_frame) and save continuation JSON.

    Save the continuation alongside the renderer snapshot and the input event
    cursor at end_frame. Resume using the same sampler, seed, and tempo map.
    For callback attack eligibility, pass the renderer's allocations at
    start_frame, including an empty list when no voices are allocated.
    """
    clock = (
        (tempo_map.model_dump_json(), definition.sample_rate)
        if tempo_map is not None
        else None
    )
    actions, saved = definition.native_slots.prepare_trace_window(
        [e.model_dump_json() for e in events],
        seed,
        start_frame,
        end_frame,
        clock=clock,
        checkpoint=checkpoint,
        callback_voices=(
            dumps([v.model_dump(mode="json") for v in callback_voices])
            if callback_voices is not None
            else None
        ),
    )
    return _TRACE_ACTIONS.validate_json(actions), saved


def _resolve_slots(
    slots: _native.PreparedSampleSlots,
) -> dict[str, instrument.ResolvedSlotSettings]:
    return {
        n: instrument.ResolvedSlotSettings.model_validate_json(t)
        for n, t in slots.resolved_settings().items()
    }


def prepare(
    score: instrument.SampleInstrumentScore,
    audio: dict[str, np.ndarray],
    *,
    max_records: int = 10_000,
) -> PreparedSampler:
    """Prepare already-decoded assets; file discovery and decoding stay outside.

    Asset arrays must match the declared native frame/channel layout. Decoded
    content fingerprints bind snapshots to the actual audio, independently of
    the document's encoded-file hashes. `max_records` bounds preparation of
    the asset inventory and the slots.
    """
    score = instrument.SampleInstrumentScore.model_validate(score.model_dump())
    output = score.outputs[0].stream
    assert isinstance(output, AudioType)
    try:
        sample_rate, native_rates, prepared_slots = _native.prepare_sampler(
            score.model_dump_json(),
            {n: a.shape for n, a in audio.items()},
            max_records=max_records,
        )
    except ValueError as error:
        raise synth.EngineError(str(error)) from error
    slices = {s.name: s for s in score.body.slices}
    decoded: dict[str, np.ndarray] = {}
    digests: dict[str, str] = {}
    for name in native_rates:
        decoded[name] = sampler.PreparedSample.immutable_audio(audio[name])
        digests[name] = sha256(memoryview(decoded[name])).hexdigest()

    authored_settings = score.body.settings
    score = score.model_copy(
        update={
            "body": score.body.model_copy(
                update={
                    "settings": synth.expand_patch_outputs(authored_settings),
                }
            )
        }
    )
    _validate_settings(score.body.settings)
    samples: dict[str, sampler.PreparedSample] = {}
    slot_playback: dict[str, _native.PreparedSlotPlayback] = {}
    settings: dict[str, processing.SamplerSoundSettings] = {}
    authored_slot_settings: dict[str, processing.SamplerSoundSettings] = {}
    routes: dict[str, list[list[float]]] = {}
    spatial_targets: dict[str, PreparedSpatial] = {}
    equalizer: dict[str, list[processing.BiquadCoefficients]] = {}
    resolved_slots = _resolve_slots(prepared_slots)
    for slot in score.body.slots:
        authored = resolved_slots[slot.name].settings
        settings[slot.name] = synth.expand_patch_outputs(authored)
        if settings[slot.name] is not authored:
            authored_slot_settings[slot.name] = authored
        _validate_settings(settings[slot.name])
        selection = (
            slices[slot.slice] if isinstance(slot, instrument.SampleSlot) else None
        )
        routes[slot.name], bands = prepared_slots.mix(slot.name)
        stereo = selection is not None and decoded[selection.asset].shape[1] == 2
        spatial_targets_for_layout = STEREO_TARGETS if stereo else ("pan",)
        spatial_routes = {
            r.target.parameter
            for s in (score.body.settings, settings[slot.name])
            for r in s.modulation.routes
            if r.target.name == "processing"
            and r.target.parameter in spatial_targets_for_layout
        }
        if spatial_routes:
            # uFor validates the canonical layout for a spatial target. Use
            # unit routing here and apply the resolved pan law once per frame.
            pair_start = processing.spatial_pair_start(
                output.channels, slot.channels, stereo=stereo
            )
            assert pair_start is not None
            unit = [[0.0] * len(output.channels) for _ in range(2 if stereo else 1)]
            unit[0][pair_start] = 1.0
            unit[int(stereo)][pair_start + 1] = 1.0
            routes[slot.name] = unit
            spatial_targets[slot.name] = PreparedSpatial(
                stereo=stereo,
                pair_start=pair_start,
                full_matrix=stereo
                and (
                    bool(spatial_routes.intersection(STEREO_TARGETS[1:]))
                    or any(
                        p.stereo_width != 1 or p.stereo_position
                        for p in (
                            score.body.settings.processing,
                            settings[slot.name].processing,
                        )
                    )
                ),
            )
        equalizer[slot.name] = [
            processing.BiquadCoefficients(b0=b0, b1=b1, b2=b2, a1=a1, a2=a2)
            for b0, b1, b2, a1, a2 in bands
        ]
        traversal = prepared_slots.playback(slot.name)
        slot_playback[slot.name] = traversal
        if selection is None:
            continue
        assert isinstance(slot, instrument.SampleSlot)
        resolved, additional_plays, end_fade_seconds, end_hold = traversal.resolved()
        exit_hold = (
            slot.source_window.loop_exit_release_time_constant_seconds
            if slot.source_window is not None
            else None
        )
        envelope = settings[slot.name].envelope or score.body.settings.envelope
        if exit_hold is not None and (
            envelope is None
            or envelope.stage_controls
            or not envelope.release
            or not isinstance(envelope.release[0], ExponentialApproach)
        ):
            raise synth.EngineError(
                "A held loop exit requires a fixed captured exponential release"
            )
        samples[slot.name] = sampler.PreparedSample(
            samples=decoded[selection.asset],
            native_rate=native_rates[selection.asset],
            sample_rate=sample_rate,
            slice=selection,
            play_count=additional_plays + 1,
            repeat_span_frames=traversal.repeat_span_frames,
            end_fade_seconds=end_fade_seconds,
            end_hold_release_time_constant_seconds=end_hold,
            loop_exit_release_time_constant_seconds=exit_hold,
            playback=playback.Playback.model_validate_json(resolved),
        )
    return PreparedSampler(
        document=score,
        native_slots=prepared_slots,
        authored_settings=authored_settings
        if score.body.settings is not authored_settings
        else None,
        authored_slot_settings=authored_slot_settings,
        sample_rate=sample_rate,
        channels=output.channels,
        samples=samples,
        settings=settings,
        routes=routes,
        spatial_targets=spatial_targets,
        equalizer=equalizer,
        audio_digests=digests,
        slot_playback=slot_playback,
    )


class OfflineSampler:
    """Render one sample instrument with the synth's scheduling and controls."""

    def __init__(
        self,
        definition: PreparedSampler,
        backend: Literal["numpy", "native"] = "numpy",
        control_interval: int = 1,
        *,
        tempo_map: TempoMap | None = None,
        envelope_controller_numbers: dict[str, int] | None = None,
    ) -> None:
        if backend not in ("numpy", "native"):
            raise synth.EngineError(f"Unknown sampler backend: {backend}")
        self.definition = definition
        self.backend: Literal["numpy", "native"] = backend
        self.frame = 0
        self.voices: dict[str, SampleVoiceSnapshot] = {}
        self._window_samples: dict[str, sampler.PreparedSample] = {}
        self.pending: dict[str, trace.VoiceStart] = {}
        self.slots = {s.name: s for s in definition.document.body.slots}
        self.effect_buses = {
            b.name: _EffectBus(
                b, definition.channels, definition.sample_rate, backend, tempo_map
            )
            for b in definition.document.body.effect_buses
        }
        self.native_crossfades = (
            {
                s.name: _native.SampleCrossfades(
                    [f.model_dump_json() for f in s.crossfades]
                )
                for s in self.slots.values()
            }
            if backend == "native"
            else {}
        )
        declarations = definition.document.body.settings.controls
        if backend == "native":
            encoded = dumps(
                {n: c.model_dump(mode="json") for n, c in declarations.items()}
            )
            try:
                self.native_fade_routes = {
                    name: fades.control_routes(encoded, definition.sample_rate)
                    for name, fades in self.native_crossfades.items()
                }
            except ValueError as error:
                raise synth.EngineError(str(error)) from error
            self.reference_fades = {}
            self.crossfade_controls = {
                name: [
                    (scope, control, Fraction(*duration) / definition.sample_rate)
                    for control, scope, _, duration, _, _ in routes
                ]
                for name, routes in self.native_fade_routes.items()
            }
        else:
            self.native_fade_routes = {}
            self.reference_fades = {
                s.name: [
                    f for f in s.crossfades if isinstance(f, crossfade.ControlCrossfade)
                ]
                for s in self.slots.values()
            }
            self.crossfade_controls = {
                name: [
                    (f.scope, f.control, Fraction(str(f.smoothing_seconds)))
                    for f in fades
                ]
                for name, fades in self.reference_fades.items()
            }
        self.native_mappings = (
            {
                s.name: _native.SamplePitchMapping(s.mapping.model_dump_json())
                for s in self.slots.values()
            }
            if backend == "native"
            else {}
        )
        self.native_tuning_bounds: dict[str, tuple[float, float]] = {}
        if backend == "native":
            common, *slots = _native.prepare_sample_tuning_bounds(
                [
                    (
                        s.processing.tuning_cents,
                        s.modulation.model_dump_json(include={"parameters"}),
                    )
                    for s in (
                        definition.document.body.settings,
                        *definition.settings.values(),
                    )
                ]
            )
            self.native_tuning_bounds = {
                name: (common, slot)
                for name, slot in zip(definition.settings, slots, strict=True)
            }
        self.common_settings = definition.document.body.settings
        self.slot_settings = definition.settings
        self.stage_envelopes: dict[str, StageEntryEnvelope] = {}
        self.callback_envelopes: dict[str, CallbackEnvelope] = {}
        self.envelope_controller_numbers = dict(envelope_controller_numbers or {})
        self.envelope_callback: EnvelopeCallback | None = None
        self._callback_tracks: dict[str, dict[str, CallbackControl]] = {}
        self._callback_loop_controls = {
            slot.name: slot.loop_point_controls
            for slot in definition.document.body.slots
            if isinstance(slot, instrument.SampleSlot)
            and slot.loop_point_controls is not None
        }
        self._callback_loop_samples: dict[
            tuple[str, str, int, int, int | None], sampler.PreparedSample
        ] = {}
        self._loop_control_names = {
            name
            for points in self._callback_loop_controls.values()
            for name in points.start_depths.keys() | points.end_depths.keys()
        }
        callback_bindings = [
            (b, next(s.scope for s in setting.modulation.sources if s.name == b.name))
            for setting in (self.common_settings, *self.slot_settings.values())
            for b in setting.bindings
            if isinstance(b, processing.ControlBinding) and b.callback is not None
        ]
        self._per_key_pressure = any(
            scope == "trigger" and b.callback.key_pressure_group is None
            for b, scope in callback_bindings
            if b.callback is not None
        )
        self._callback_key_samples: dict[tuple[str, int], np.ndarray] = {}
        self._callback_depth_lanes = {
            key: index
            for index, key in enumerate(
                dict.fromkeys(
                    control.callback_control_key(b)
                    for b, scope in callback_bindings
                    if b.callback is not None
                    and (
                        scope != "trigger" or b.callback.key_pressure_group is not None
                    )
                )
            )
        }
        self._callback_depth_states: dict[str, list[control.CallbackControlState]] = {}
        self._callback_depth_default: list[control.CallbackControlState] = []
        self._callback_depth_next_default: list[control.CallbackControlState] = []
        self._callback_depth_samples: dict[str, list[np.ndarray]] = {}
        self._callback_depth_next: dict[str, list[control.CallbackControlState]] = {}
        self._key_pressure_lanes = {
            index
            for key, index in self._callback_depth_lanes.items()
            if key[-1] is not None
        }
        self._uses_callback_pressure = self._per_key_pressure or bool(
            self._key_pressure_lanes
        )
        self._key_pressures: dict[str, dict[int, float]] = {}
        self._callback_voice_slots: dict[str, int] = {}
        self._slot_pressure_lanes = {
            name: {
                self._callback_depth_lanes[control.callback_control_key(b)]
                for layer in (self.common_settings, settings)
                for b in layer.bindings
                if isinstance(b, processing.ControlBinding)
                and b.callback is not None
                and b.callback.key_pressure_group is not None
                and any(r.source == b.name for r in layer.modulation.routes)
            }
            for name, settings in self.slot_settings.items()
        }
        self.stage_control_names: dict[str, list[str]] = {}
        for name, settings in self.slot_settings.items():
            amplitude = settings.envelope or self.common_settings.envelope
            assert amplitude is not None
            if amplitude.stage_controls:
                if amplitude.stage_control_timing == "callback":
                    self.callback_envelopes[name] = CallbackEnvelope.prepare(
                        amplitude,
                        definition.sample_rate,
                        self.envelope_controller_numbers,
                    )
                else:
                    self.stage_envelopes[name] = StageEntryEnvelope.prepare(
                        amplitude, definition.sample_rate
                    )
                self.stage_control_names[name] = sorted(
                    {
                        control
                        for stage in amplitude.stage_controls
                        for control in stage.duration_depths.keys()
                        | stage.target_depths.keys()
                    }
                )
        self._callback_control_names = sorted(
            {
                control
                for name in self.callback_envelopes
                for control in self.stage_control_names[name]
            }
            | {
                name
                for setting in (self.common_settings, *self.slot_settings.values())
                for body in setting.envelfos.values()
                if isinstance(body, Envelope)
                and body.stage_control_timing == "callback"
                for stage in body.stage_controls
                for name in stage.duration_depths.keys() | stage.target_depths.keys()
            }
            | {key[0] for key in self._callback_depth_lanes}
            | self._loop_control_names
            | {b.control for b, scope in callback_bindings if scope == "trigger"}
        )
        self.native_equalizers: dict[str, _native.PreparedSampleEqualizer] = {}
        if backend == "native":
            common_bands = self.common_settings.processing.equalizer
            common_document = dumps([b.model_dump(mode="json") for b in common_bands])
            self.native_equalizers = {
                name: _native.PreparedSampleEqualizer(
                    dumps(
                        [
                            b.model_dump(mode="json")
                            for b in settings.processing.equalizer
                        ]
                    ),
                    common_document,
                    definition.sample_rate,
                )
                for name, settings in self.slot_settings.items()
                if common_bands or settings.processing.equalizer
            }
        self.controls = synth.ControlRenderer(
            definition.sample_rate,
            declarations,
            [self.common_settings, *self.slot_settings.values()],
            backend,
            control_interval,
            tempo_map=tempo_map,
            control_sources=[
                source
                for sources in self.crossfade_controls.values()
                for source in sources
            ]
            + [
                ("part", name, Fraction(0))
                for names in self.stage_control_names.values()
                for name in names
            ]
            + [
                ("part", name, Fraction(0)) for name in sorted(self._loop_control_names)
            ],
            allow_stopped_transport=True,
            envelope_controller_numbers=self.envelope_controller_numbers,
        )

    def advance(
        self,
        actions: list[instrument_trace.TraceAction],
        start: int,
        end: int,
        *,
        callback_end: int | None = None,
    ) -> np.ndarray:
        """Render an interval. Supply a complete action batch when starting a callback.

        For a prefix, render through `end` and continue with empty batches until
        `callback_end`. The snapshot retains the declared callback and its actions.
        """
        if self._callback_control_names:
            if start != self.frame or end <= start:
                raise synth.EngineError(
                    "advance must continue from the current nonempty interval"
                )
            callback = self.envelope_callback
            if callback is None:
                if type(callback_end) is not int or callback_end < end:
                    raise synth.EngineError(
                        "Callback timing requires a complete callback"
                    )
                if any(not start <= a.tick < callback_end for a in actions):
                    raise synth.EngineError(
                        "Actions must belong to the declared callback"
                    )
                carried = {
                    c.part: {
                        r.control: r.state.target
                        for r in c.ramps
                        if not r.state.smoothing
                    }
                    for c in self.controls.contexts
                    if c.scope == "part" and c.part is not None
                }
                queued = _TRACE_ACTIONS.validate_python(actions)
                pressure_carried = (
                    {p: v.copy() for p, v in self._key_pressures.items()}
                    if self._per_key_pressure
                    else None
                )
                pressure = (
                    self._prepare_callback_pressure(
                        queued,
                        callback_end,
                        self._offline_pressure_voices(start)
                        if self._key_pressure_lanes
                        else {},
                        pressure_carried,
                    )
                    if self._uses_callback_pressure
                    else {}
                )
                callback = EnvelopeCallback(
                    start=start,
                    end=callback_end,
                    actions=queued,
                    carried=carried,
                    key_pressure_values=pressure,
                    key_pressure_carried=pressure_carried or {},
                )
                self.envelope_callback = callback
            elif actions or callback_end is not None or end > callback.end:
                raise synth.EngineError(
                    "Continue the declared callback without submitting actions"
                )
            actions = [a for a in callback.actions if start <= a.tick < end]
        elif callback_end is not None:
            raise synth.EngineError("Callback bounds require a callback-timed sampler")
        if self.envelope_callback is not None:
            if self._callback_depth_lanes and not self._callback_depth_samples:
                self._prepare_callback_depths(self.envelope_callback)
                self.controls.clear_cache()
            self.controls.envelope_callback = (
                self.envelope_callback.start,
                self._part_callback_tracks,
            )
            if self._callback_depth_lanes or self._per_key_pressure:
                self.controls.callback_control_signal = self._callback_depth_signal
        try:
            output = synth.render_actions(
                actions,
                start,
                end,
                self.frame,
                len(self.definition.channels),
                self._render,
                self._apply,
            )
        finally:
            self.controls.envelope_callback = None
            self.controls.callback_control_signal = None
        self.frame = end
        if self.envelope_callback is not None and end == self.envelope_callback.end:
            self.envelope_callback = None
            self._callback_tracks.clear()
            self._callback_loop_samples.clear()
            self._callback_depth_states = self._callback_depth_next
            self._callback_depth_default = self._callback_depth_next_default
            self._callback_depth_next_default = []
            self._callback_depth_next = {}
            self._callback_depth_samples.clear()
            self._callback_key_samples.clear()
        return output

    def callback_voices(self) -> list[trace.CallbackVoice]:
        """Return the allocations to use for preparing the next callback."""
        return [
            trace.CallbackVoice(voice_id=v.voice_id, attack=v.attack)
            for v in self.voices.values()
        ] + [
            trace.CallbackVoice(
                voice_id=v.voice_id,
                attack=self._callback_attack(v, self.slots[v.template].trigger),
            )
            for v in self.pending.values()
        ]

    def snapshot(self) -> SamplerSnapshot:
        return SamplerSnapshot(
            control_interval=self.controls.control_interval,
            definition=self.definition.document,
            audio_digests=self.definition.audio_digests,
            frame=self.frame,
            voices=list(self.voices.values()),
            pending=list(self.pending.values()),
            contexts=self.controls.contexts,
            lfos=self.controls.lfos,
            envelopes=self.controls.envelopes,
            patches=self.controls.patches,
            graphs=self.controls.graphs,
            audio_lfos={
                k: {n: v.snapshot() for n, v in lfos.items()}
                for k, lfos in self.controls.audio_lfos.items()
            },
            backend=self.backend,
            envelope_callback=self.envelope_callback,
            callback_depth_states=self._callback_depth_states,
            callback_depth_default=self._callback_depth_default,
            key_pressures=self._key_pressures,
            callback_voice_slots=self._callback_voice_slots,
            envelope_controller_numbers=self.envelope_controller_numbers,
            tempo_map=self.controls.tempo_map,
            effect_buses={
                n: b.renderer.snapshot() for n, b in self.effect_buses.items()
            },
        ).model_copy(deep=True)

    def restore(self, snapshot: SamplerSnapshot) -> None:
        callback = snapshot.envelope_callback
        if (
            snapshot.key_pressures
            or snapshot.callback_voice_slots
            or (
                callback
                and (callback.key_pressure_values or callback.key_pressure_carried)
            )
        ) and (
            not self._uses_callback_pressure
            or (
                callback
                and callback.key_pressure_carried
                and not self._per_key_pressure
            )
            or len(set(snapshot.callback_voice_slots.values()))
            != len(snapshot.callback_voice_slots)
            or (
                callback
                and any(
                    index not in self._key_pressure_lanes
                    for values in callback.key_pressure_values.values()
                    for index in values
                )
            )
        ):
            raise synth.EngineError("Snapshot has incompatible callback key pressure")
        defaults = (
            (snapshot.callback_depth_default,)
            if snapshot.callback_depth_default
            else ()
        )
        if any(
            not self._callback_depth_lanes
            or len(states) != len(self._callback_depth_lanes)
            or any(not isfinite(v) for state in states for v in state)
            for states in (*snapshot.callback_depth_states.values(), *defaults)
        ):
            raise synth.EngineError("Snapshot has incompatible callback depth state")
        if snapshot.envelope_controller_numbers != self.envelope_controller_numbers or (
            callback is not None
            and (
                not self._callback_control_names
                or not callback.start < snapshot.frame < callback.end
                or any(
                    not callback.start <= a.tick < callback.end
                    for a in callback.actions
                )
            )
        ):
            raise synth.EngineError(
                "Snapshot has incompatible envelope callback timing"
            )
        if snapshot.tempo_map != self.controls.tempo_map:
            raise synth.EngineError("Sampler snapshot tempo map does not match")
        if snapshot.control_interval != self.controls.control_interval:
            raise synth.EngineError("Snapshot belongs to a different control interval")
        if snapshot.backend != self.backend or any(
            v.renderer.backend != self.backend for v in snapshot.voices
        ):
            raise synth.EngineError("Snapshot belongs to a different sampler backend")
        if (
            snapshot.definition != self.definition.document
            or snapshot.audio_digests != self.definition.audio_digests
        ):
            raise synth.EngineError(
                "Snapshot belongs to a different prepared sampler or decoded audio"
            )
        window_samples = {}
        if any(
            source.stage_entry is not None
            and (
                not 0 <= source.setting < len(self.controls.stage_envelopes)
                or source.name not in self.controls.stage_envelopes[source.setting]
                or source.stage_entry.at >= snapshot.frame
            )
            for source in snapshot.envelopes
        ):
            raise synth.EngineError(
                "Snapshot has incompatible modulation envelope stage state"
            )
        if any(
            source.callback_state is not None
            and (
                not 0 <= source.setting < len(self.controls.stage_envelopes)
                or not isinstance(
                    self.controls.stage_envelopes[source.setting].get(source.name),
                    CallbackEnvelope,
                )
                or source.stage_entry is not None
            )
            for source in snapshot.envelopes
        ):
            raise synth.EngineError(
                "Snapshot has incompatible modulation envelope callback state"
            )
        for voice in snapshot.voices:
            slot = self.slots.get(voice.template)
            if slot is None:
                raise synth.EngineError("Snapshot voice has no prepared sample slot")
            renderer = voice.renderer
            callback_timing = slot.name in self.callback_envelopes
            has_stages = slot.name in self.stage_envelopes or callback_timing
            if has_stages != bool(renderer.definition.envelope.stage_controls):
                raise synth.EngineError("Snapshot has incompatible sampler stage state")
            if has_stages:
                amplitude = (
                    self.slot_settings[slot.name].envelope
                    or self.common_settings.envelope
                )
                if (
                    renderer.definition.envelope != amplitude
                    or (renderer.callback_state is not None) != callback_timing
                    or (
                        renderer.frame_count > 0
                        and renderer.stage_entry is None
                        and renderer.callback_state is None
                    )
                    or (
                        renderer.stage_entry is not None
                        and renderer.stage_entry.at >= snapshot.frame
                    )
                ):
                    raise synth.EngineError(
                        "Snapshot has incompatible sampler stage state"
                    )
            if isinstance(slot, instrument.GeneratedSampleSlot):
                if (
                    not isinstance(renderer, sampler.GeneratedVoiceRenderer)
                    or renderer.definition.generator != slot.source
                    or (renderer.definition.oscillator_phase_cycles is not None)
                    != slot.random_phase
                    or renderer.definition.reference_pitch_hz
                    != slot.mapping.reference_pitch_hz
                ):
                    raise synth.EngineError(
                        "Snapshot voice does not match its generated source"
                    )
            elif isinstance(renderer, sampler.GeneratedVoiceRenderer):
                raise synth.EngineError(
                    "Snapshot voice does not match its generated source"
                )
            else:
                sample = self.definition.samples[slot.name]
                selection = renderer.definition.slice
                if renderer.definition.callback_loop != (
                    slot.name in self._callback_loop_controls
                ):
                    raise synth.EngineError(
                        "Snapshot has incompatible callback loop timing"
                    )
                if (renderer.definition.terminal_frame is not None) != (
                    sample.loop_exit_release_time_constant_seconds is not None
                ):
                    raise synth.EngineError(
                        "Snapshot has an incompatible held loop exit"
                    )
                if (
                    selection != sample.slice
                    or renderer.definition.terminal_frame is not None
                ):
                    if (
                        slot.source_window is None
                        or not slot.source_window.captures_onset
                    ):
                        raise synth.EngineError(
                            "Snapshot voice does not support a source window"
                        )
                    window_samples[voice.voice_id] = sample.narrowed(
                        selection, self.backend, renderer.definition.terminal_frame
                    )
        snapshot = snapshot.model_copy(deep=True)
        if snapshot.effect_buses.keys() != self.effect_buses.keys() or any(
            state.frame != snapshot.frame for state in snapshot.effect_buses.values()
        ):
            raise synth.EngineError(
                "Sampler snapshot has incompatible effect bus state"
            )
        restored_buses = {}
        for name, state in snapshot.effect_buses.items():
            prepared = self.effect_buses[name].renderer.definition
            renderer = effects.OfflineEffects(prepared, self.backend)
            renderer.restore(state)
            restored_buses[name] = renderer
        audio_lfos: dict[str, dict[str, AudioLFO]] = {}
        for key, lfos in snapshot.audio_lfos.items():
            setting, _ = key.split(":", 1)
            program = self.controls.programs[int(setting)]
            restored: dict[str, AudioLFO] = {}
            for name, state in lfos.items():
                body = program.envelfos[name]
                assert isinstance(body, LFO)
                restored[name] = AudioLFO(
                    body, self.definition.sample_rate, state=state
                )
            audio_lfos[key] = restored
        self.frame = snapshot.frame
        self.voices = {v.voice_id: v for v in snapshot.voices}
        self._window_samples = window_samples
        self.pending = {a.voice_id: a for a in snapshot.pending}
        self.controls.clear_cache()
        self.controls.contexts = snapshot.contexts
        self.controls.lfos = snapshot.lfos
        self.controls.envelopes = snapshot.envelopes
        self.controls.patches = snapshot.patches
        self.controls.graphs = snapshot.graphs
        self.controls.audio_lfos = audio_lfos
        self.envelope_callback = snapshot.envelope_callback
        self._callback_tracks.clear()
        self._callback_loop_samples.clear()
        self._callback_depth_states = snapshot.callback_depth_states
        self._callback_depth_default = snapshot.callback_depth_default
        self._key_pressures = snapshot.key_pressures
        self._callback_voice_slots = snapshot.callback_voice_slots
        self._callback_depth_next_default = []
        self._callback_depth_next = {}
        self._callback_depth_samples.clear()
        self._callback_key_samples.clear()
        if (
            (saved_callback := self.envelope_callback) is not None
            and self._key_pressure_lanes
            and not self._callback_voice_slots
        ):
            # An older snapshot may have selected only the groups heard so far.
            remaining = [a for a in saved_callback.actions if a.tick >= self.frame]
            pressures = self._prepare_callback_pressure(
                remaining, saved_callback.end, self._offline_pressure_voices(self.frame)
            )
            for part, values in pressures.items():
                values.update(saved_callback.key_pressure_values.get(part, {}))
                saved_callback.key_pressure_values[part] = values
        for name, renderer in restored_buses.items():
            self.effect_buses[name].renderer = renderer

    def _apply(self, action: instrument_trace.TraceAction) -> None:
        self._activate_pending(action.tick)
        if isinstance(action, instrument_trace.TriggerRelease):
            self.pending = {
                k: v
                for k, v in self.pending.items()
                if (v.part, v.trigger_id) != (action.part, action.trigger_id)
                or self.slots[v.template].trigger != enums.TriggerKind.start
            }
            return
        if synth.apply_amplitude_event(
            action, ((v.renderer, v.part, v.trigger_id) for v in self.voices.values())
        ):
            return
        if self.controls.apply(action, self.voices) or isinstance(
            action, instrument_trace.Diagnostic
        ):
            return
        if isinstance(action, trace.VoiceStart):
            slot, _, _ = self._voice_definition(action)
            delay = self.definition.slot_playback[slot.name].delay_frames(
                str(action.variation.delay_seconds), self.definition.sample_rate
            )
            if delay:
                self.pending[action.voice_id] = action.model_copy(
                    update={"tick": action.tick + delay}
                )
            else:
                self._start_voice(action)
        elif isinstance(action, instrument_trace.VoiceRetirement):
            if action.voice_id in self.pending:
                del self.pending[action.voice_id]
                return
            if action.action == "fade":
                if voice := self.voices.get(action.voice_id):
                    assert action.fade_seconds is not None
                    voice.renderer.fade(action.fade_seconds)
            elif action.action == "stop":
                self.voices.pop(action.voice_id, None)
                self._window_samples.pop(action.voice_id, None)
                self.controls.stop(action.voice_id)
            elif voice := self.voices.get(action.voice_id):
                time_constant = action.release_time_constant_seconds
                started = (
                    voice.renderer.release()
                    if time_constant is None
                    else voice.renderer.choke_release(time_constant)
                )
                if started:
                    assert voice.renderer.release_frame is not None
                    release_at = (
                        Fraction(action.tick, self.definition.sample_rate)
                        + (voice.renderer.release_frame - voice.renderer.frame_count)
                        / self.definition.sample_rate
                    )
                    self.controls.release(
                        self.common_settings,
                        voice.instrument_sources,
                        action,
                        release_at,
                    )
                    self.controls.release(
                        self.slot_settings[voice.template],
                        voice.slot_sources,
                        action,
                        release_at,
                    )
        else:
            raise synth.EngineError(
                f"Unsupported sampler action at frame {action.tick}: "
                f"{type(action).__name__}"
            )

    def _callback_attack(
        self, action: trace.VoiceStart, trigger: enums.TriggerKind
    ) -> trace.CallbackAttack | None:
        if (
            self.definition.document.body.logical_release_checks_callback_attacks
            and trigger == enums.TriggerKind.start
            and action.key is not None
        ):
            return trace.CallbackAttack(
                part=action.part, key=action.key, velocity=action.velocity
            )
        return None

    def _start_voice(self, action: trace.VoiceStart) -> None:
        slot, sample, definition = self._voice_definition(action)
        narrowed = sample
        if isinstance(definition, sampler.PreparedGeneratedVoice):
            renderer = sampler.GeneratedVoiceRenderer.start(definition, self.backend)
        else:
            assert sample is not None and isinstance(slot, instrument.SampleSlot)
            narrowed = sample.narrowed(
                definition.slice, self.backend, definition.terminal_frame
            )
            renderer = sampler.SampleVoiceRenderer.start(
                definition,
                narrowed,
                backend=self.backend,
                alignment_frames=slot.alignment_frames,
                variation_frames=action.variation.offset_frames,
            )
        settings = self.slot_settings[slot.name]
        common = self.common_settings
        if envelope := self.callback_envelopes.get(slot.name):
            renderer.callback_state = envelope.start()
        if (
            slot.name in self.stage_envelopes or slot.name in self.callback_envelopes
        ) and (self.controls.context("part", action.part, None) is None):
            self.controls.new_context("part", action.part, None, 0, {})
        crossfade_sources: list[int] = []
        for scope, _, _ in self.crossfade_controls[slot.name]:
            part = None if scope == "instrument" else action.part
            trigger = action.trigger_id if scope == "trigger" else None
            index = self.controls.context(scope, part, trigger)
            if index is None:
                index = self.controls.new_context(scope, part, trigger, 0, {})
            crossfade_sources.append(index)
        self.voices[action.voice_id] = SampleVoiceSnapshot(
            voice_id=action.voice_id,
            part=action.part,
            trigger_id=action.trigger_id,
            template=slot.name,
            renderer=renderer,
            instrument_sources=self.controls.sources(common, action, action.velocity),
            slot_sources=self.controls.sources(settings, action, action.velocity),
            crossfade_sources=crossfade_sources,
            key=action.key if self._key_pressure_lanes else None,
            attack=self._callback_attack(action, slot.trigger),
        )
        if narrowed is not None and narrowed is not sample:
            self._window_samples[action.voice_id] = narrowed

    def _voice_definition(
        self, action: trace.VoiceStart
    ) -> tuple[
        instrument.Slot,
        sampler.PreparedSample | None,
        sampler.PreparedSampleVoice | sampler.PreparedGeneratedVoice,
    ]:
        if action.voice_id in self.voices or action.voice_id in self.pending:
            raise synth.EngineError(f"Duplicate active voice: {action.voice_id}")
        slot = self.slots.get(action.template)
        if slot is None:
            raise synth.EngineError("Voice start has no prepared sample slot")
        sample = self.definition.samples.get(slot.name)
        settings = self.definition.settings[slot.name]
        if (
            synth.expand_patch_outputs(action.settings) != settings
            or action.channels != slot.channels
        ):
            raise synth.EngineError("Voice start must match its prepared sample slot")
        if isinstance(slot, instrument.SampleSlot):
            assert sample is not None
            captures_window = (
                slot.source_window is not None and slot.source_window.captures_onset
            )
            if (
                action.slice != slot.slice
                or action.start_frame
                != sample.slice.start_frame + slot.alignment_frames
                or action.alignment_frames != slot.alignment_frames
                or (action.window is not None) != captures_window
            ):
                raise synth.EngineError(
                    "Voice start must match its prepared sample slot"
                )
        elif (
            action.source != slot.source
            or (action.oscillator_phase_cycles is not None) != slot.random_phase
            or action.variation.offset_frames
            or action.window is not None
        ):
            raise synth.EngineError(
                "Voice start must match its prepared generated source"
            )
        if action.parameters:
            raise synth.EngineError(
                "Latched sample parameter overrides are not implemented"
            )
        common = self.definition.document.body.settings
        volume_db = (
            common.processing.volume_db,
            settings.processing.volume_db,
            action.variation.gain_db,
        )
        apply_note_fades = action.key is not None or slot.control_trigger is None
        if self.backend == "native":
            try:
                ratio = self.native_mappings[slot.name].pitch_ratio(
                    action.pitch_hz, 0, action.variation.pitch_cents
                )
                gain = self.native_crossfades[slot.name].onset_gain(
                    action.key, action.velocity, volume_db, apply_note_fades
                )
            except ValueError as error:
                raise synth.EngineError(str(error)) from error
        else:
            if slot.mapping.pitch_tracking and (
                action.pitch_hz is None
                or not isfinite(action.pitch_hz)
                or action.pitch_hz <= 0
            ):
                raise synth.EngineError(
                    "Pitch-tracked sample requires positive resolved pitch_hz"
                )
            ratio = playback.pitch_ratio(
                slot.mapping, action.pitch_hz, 0, action.variation.pitch_cents
            )
            instrument_db, slot_db, variation_db = volume_db
            note_gain = _layer_gain(slot, action) if apply_note_fades else 1.0
            gain = note_gain * 10 ** ((instrument_db + slot_db + variation_db) / 20)
        envelope = settings.envelope or common.envelope
        assert envelope is not None
        voice = {
            "sample_rate": self.definition.sample_rate,
            "envelope": envelope,
            "filters": [*settings.processing.filters, *common.processing.filters],
            "equalizer": self.definition.equalizer[slot.name],
            "filter_order": settings.processing.filter_order
            if settings.processing.filters or settings.processing.equalizer
            else common.processing.filter_order,
            "pitch_ratio": ratio,
            "gain": gain,
            "routes": self.definition.routes[slot.name],
        }
        if isinstance(slot, instrument.GeneratedSampleSlot):
            definition = sampler.PreparedGeneratedVoice.model_validate(
                voice
                | {
                    "generator": slot.source,
                    "reference_pitch_hz": slot.mapping.reference_pitch_hz,
                    "noise_key": action.noise_key,
                    "oscillator_phase_cycles": action.oscillator_phase_cycles,
                }
            )
            return slot, None, definition
        assert sample is not None
        selection = sample.slice
        terminal_frame = None
        if (window := action.window) is not None:
            if (
                action.variation.offset_frames
                or not selection.start_frame
                <= window.start_frame
                < window.end_frame
                <= selection.end_frame
            ):
                raise synth.EngineError("Invalid captured sample source window")
            selection = selection.model_copy(
                update={
                    "start_frame": window.start_frame,
                    "end_frame": window.end_frame,
                }
            )
            terminal_frame = window.terminal_frame
        if (terminal_frame is not None) != (
            sample.loop_exit_release_time_constant_seconds is not None
        ) or (
            terminal_frame is not None
            and not sample.slice.start_frame <= terminal_frame < sample.slice.end_frame
        ):
            raise synth.EngineError("Invalid held loop exit window")
        return (
            slot,
            sample,
            sampler.PreparedSampleVoice.model_validate(
                voice
                | {
                    "slice": selection,
                    "terminal_frame": terminal_frame,
                    "callback_loop": slot.name in self._callback_loop_controls,
                }
            ),
        )

    def _render(self, start: int, frames: int) -> np.ndarray:
        output = np.zeros((frames, len(self.definition.channels)))
        cursor = start
        for at in sorted(
            {a.tick for a in self.pending.values() if a.tick < start + frames}
        ):
            output[cursor - start : at - start] = self._render_voices(
                cursor, at - cursor
            )
            self._activate_pending(at)
            cursor = at
        output[cursor - start :] = self._render_voices(cursor, start + frames - cursor)
        return output

    def _activate_pending(self, frame: int) -> None:
        for action in list(self.pending.values()):
            if action.tick <= frame:
                del self.pending[action.voice_id]
                self._start_voice(action)

    def _render_voices(self, start: int, frames: int) -> np.ndarray:
        output = np.zeros((frames, len(self.definition.channels)))
        sends = {name: np.zeros((frames, 2)) for name in self.effect_buses}
        for voice in list(self.voices.values()):
            slot = self.slots[voice.template]
            renderer = voice.renderer
            stages = self.stage_envelopes.get(voice.template)
            callback_envelope = self.callback_envelopes.get(voice.template)
            count = renderer.active_frames(frames)
            common = self.common_settings
            settings = self.slot_settings[voice.template]
            spatial = self.definition.spatial_targets.get(voice.template)
            sample = self._window_samples.get(
                voice.voice_id, self.definition.samples.get(voice.template)
            )
            if sample is not None and voice.template in self._callback_loop_controls:
                sample = self._callback_loop_sample(voice.template, voice.part, sample)
            pitch_ratio = renderer.definition.pitch_ratio
            maximum_step = 0.0
            if sample is not None and self.backend == "native":
                common_maximum, slot_maximum = self.native_tuning_bounds[voice.template]
                maximum_step = _native.maximum_sample_step(
                    pitch_ratio, sample.native_rate, common_maximum, slot_maximum
                )
            elif sample is not None:
                common_maximum = _maximum_tuning(common)
                slot_maximum = _maximum_tuning(settings)
                with np.errstate(over="ignore", invalid="ignore"):
                    maximum_step = float(
                        pitch_ratio
                        * np.exp2((common_maximum + slot_maximum) / 1200)
                        * sample.native_rate
                    )
            offset = 0
            exhausted = False
            while offset < count:
                if renderer.complete:
                    break
                size = count - offset
                position = start + offset
                if stages is not None:
                    self._settle_amplitude_stage(voice, stages, position)
                    if renderer.complete:
                        break
                    state = renderer.stage_entry
                    assert state is not None
                    if (boundary := stages.next_boundary(state)) is not None:
                        size = min(size, boundary - position)
                    if state.end_frame is not None and state.end_frame > position:
                        size = min(size, state.end_frame - position)
                if isinstance(renderer, sampler.SampleVoiceRenderer):
                    assert sample is not None
                    renderer._settle_terminal_release(sample)
                    # Evaluate parameters only where the file can still sound.
                    size = renderer.active_source_prefix(sample, maximum_step, size)
                if size == 0:
                    exhausted = True
                    break
                callback_levels = None
                if callback_envelope is not None:
                    callback = self.envelope_callback
                    assert callback is not None
                    tracks = self._part_callback_tracks(voice.part)
                    callback_state = renderer.callback_state
                    assert callback_state is not None
                    callback_levels = np.empty(size)
                    note_off = renderer.release_frame
                    for i in range(size):
                        callback_state, value = callback_envelope.sample(
                            callback_state,
                            position + i - callback.start,
                            note_off is not None
                            and note_off <= renderer.frame_count + i,
                            tracks,
                        )
                        if value.status == "complete":
                            exhausted = True
                            size = i
                            break
                        callback_levels[i] = value.value
                    if size == 0:
                        break
                rate = self.definition.sample_rate
                rate_start = None
                if self._per_key_pressure:
                    callback = self.envelope_callback
                    assert callback is not None
                    # The first partial callback uses rate from buffer offset zero.
                    rate_start = min(position, callback.start + renderer.frame_count)
                common_values = self.controls.values(
                    common,
                    voice.instrument_sources,
                    position,
                    size,
                    callback_rate_start=rate_start,
                )
                slot_values = self.controls.values(
                    settings,
                    voice.slot_sources,
                    position,
                    size,
                    callback_rate_start=rate_start,
                )
                tuning, gains, common_filters = synth.processing_parameters(
                    common, common_values, rate, position, size, backend=self.backend
                )
                slot_tuning, slot_gains, slot_filters = synth.processing_parameters(
                    settings, slot_values, rate, position, size, backend=self.backend
                )
                if self.backend == "native":
                    prepared_eq = self.native_equalizers.get(voice.template)
                    equalizer = (
                        prepared_eq.resolve(slot_values, common_values, size)
                        if prepared_eq is not None
                        else None
                    )
                    try:
                        ratios = _native.tuned_sample_ratios(
                            pitch_ratio, tuning, slot_tuning
                        )
                    except ValueError as error:
                        raise synth.EngineError(
                            "Sample pitch ratios must be a positive finite vector"
                        ) from error
                else:
                    equalizer = _equalizer_coefficients(
                        settings,
                        common,
                        slot_values,
                        common_values,
                        self.definition.equalizer[voice.template],
                        rate,
                        size,
                    )
                    ratios = pitch_ratio * np.exp2((tuning + slot_tuning) / 1200)
                voice_gains = (
                    gains
                    * slot_gains
                    * self._crossfade_gain(voice, start + offset, size)
                )
                if callback_levels is not None:
                    voice_gains *= callback_levels[:size]
                filter_values = np.concatenate((slot_filters, common_filters), axis=1)
                if isinstance(renderer, sampler.SampleVoiceRenderer):
                    assert sample is not None
                    rendered = renderer._render_span(
                        sample, size, ratios, voice_gains, filter_values, equalizer
                    )
                else:
                    rendered = renderer.render(
                        size,
                        ratios,
                        voice_gains,
                        filter_values,
                        equalizer,
                        pair_detune=slot_values.get(
                            ("oscillator-pair", "detune_cents")
                        ),
                        pair_depth_scale=slot_values.get(
                            ("oscillator-pair", "depth_scale")
                        ),
                    )
                if spatial is not None:
                    pair = rendered[:, spatial.pair_start : spatial.pair_start + 2]
                    law = self.definition.document.body.pan_law
                    spatial_values = [
                        np.broadcast_to(
                            common_values.get(
                                ("processing", n), getattr(common.processing, n)
                            )
                            - (1 if n == "stereo_width" else 0)
                            + slot_values.get(
                                ("processing", n), getattr(settings.processing, n)
                            ),
                            (size,),
                        )
                        for n in spatial.targets
                    ]
                    if spatial.full_matrix:
                        balance, width, position = spatial_values
                        matrices = _native.sample_stereo_matrices(
                            balance, width, position, law
                        )
                        pair[:] = np.einsum("ni,nij->nj", pair, matrices)
                    else:
                        pair *= _native.sample_pan_gains(
                            spatial_values[0], law, spatial.stereo
                        )
                for send in slot.sends:
                    if send.gain:
                        channels = self.effect_buses[send.bus].input_channels
                        sends[send.bus][offset : offset + size] += (
                            rendered[:, channels] * send.gain
                        )
                if slot.direct_gain != 1.0:
                    rendered *= slot.direct_gain
                output[offset : offset + size] += rendered
                if callback_envelope is not None:
                    renderer.callback_state = callback_state
                    if exhausted:
                        break
                offset += size
            if exhausted or renderer.complete:
                del self.voices[voice.voice_id]
                self._window_samples.pop(voice.voice_id, None)
                self.controls.stop(voice.voice_id)
        for name, bus in self.effect_buses.items():
            bus.mix_returns(sends[name], output, start)
        return output

    def _offline_pressure_voices(self, start: int) -> dict[str, CallbackPressureVoice]:
        voices = {}
        for voice in self.voices.values():
            key = voice.key
            if key is None:
                # Snapshots from before reusable slot ordering lack a saved key.
                index = self.controls.context("trigger", voice.part, voice.trigger_id)
                if index is not None:
                    key = self.controls.contexts[index].key
            voices[voice.voice_id] = CallbackPressureVoice(
                part=voice.part,
                trigger_id=voice.trigger_id,
                template=voice.template,
                key=key,
                start=start,
            )
        for pending in self.pending.values():
            voices[pending.voice_id] = CallbackPressureVoice(
                part=pending.part,
                trigger_id=pending.trigger_id,
                template=pending.template,
                key=pending.key,
                start=pending.tick,
            )
        return voices

    def _prepare_callback_pressure(
        self,
        actions: Sequence[instrument_trace.TraceAction],
        end: int,
        voices: dict[str, CallbackPressureVoice],
        carried: dict[str, dict[int, float]] | None = None,
    ) -> dict[str, dict[int, float]]:
        control_name = self.definition.document.body.settings.key_pressure_control
        assert control_name is not None
        pressures = {part: keys.copy() for part, keys in self._key_pressures.items()}
        slots = {
            name: index
            for name, index in self._callback_voice_slots.items()
            if name in voices
        }
        occupied = set(slots.values())
        retired: list[tuple[int, CallbackPressureVoice]] = []

        def reserve(name: str) -> None:
            index = next(i for i in range(len(occupied) + 1) if i not in occupied)
            occupied.add(index)
            slots[name] = index

        def retire(name: str, tick: int) -> None:
            voice = voices.pop(name)
            index = slots.pop(name)
            occupied.remove(index)
            if voice.start < tick:
                retired.append((index, voice))

        if self._key_pressure_lanes:
            for name in voices:
                if name not in slots:
                    reserve(name)

        for action in sorted(actions, key=lambda a: (a.tick, a.ordinal)):
            if (
                isinstance(action, instrument_trace.KeyPressureObservation)
                and action.control == control_name
            ):
                if not 0 <= action.key <= 127:
                    raise synth.EngineError("Callback key pressure requires a MIDI key")
                pressures.setdefault(action.part, {})[action.key] = action.value
            elif isinstance(action, instrument_trace.TriggerContext) and (
                action.key is not None
            ):
                value = action.controls.get(control_name)
                if not 0 <= action.key <= 127 or value is None or not 0 <= value <= 1:
                    raise synth.EngineError("Invalid callback key pressure context")
                keys = pressures.setdefault(action.part, {})
                if carried is not None and action.key not in keys:
                    carried.setdefault(action.part, {})[action.key] = value
                keys.setdefault(action.key, value)
            elif not self._key_pressure_lanes:
                continue
            elif isinstance(action, trace.VoiceStart):
                if action.voice_id in voices:
                    raise synth.EngineError(
                        f"Duplicate active voice: {action.voice_id}"
                    )
                delay = self.definition.slot_playback[action.template].delay_frames(
                    str(action.variation.delay_seconds), self.definition.sample_rate
                )
                voices[action.voice_id] = CallbackPressureVoice(
                    part=action.part,
                    trigger_id=action.trigger_id,
                    template=action.template,
                    key=action.key,
                    start=action.tick + delay,
                )
                reserve(action.voice_id)
            elif isinstance(action, instrument_trace.TriggerRelease):
                for name, voice in list(voices.items()):
                    if (
                        (voice.part, voice.trigger_id)
                        == (action.part, action.trigger_id)
                        and action.tick < voice.start
                        and self.slots[voice.template].trigger
                        == enums.TriggerKind.start
                    ):
                        retire(name, action.tick)
            elif isinstance(action, instrument_trace.VoiceRetirement):
                voice = voices.get(action.voice_id)
                if voice is not None and (
                    action.action == "stop" or action.tick < voice.start
                ):
                    retire(action.voice_id, action.tick)

        if not self._key_pressure_lanes:
            self._key_pressures = pressures
            return {}
        # A slot freed by rendering is available on the following callback.
        eligible = retired + [
            (slots[name], voice) for name, voice in voices.items() if voice.start < end
        ]
        values: dict[str, dict[int, float]] = {}
        for _, voice in sorted(eligible, key=lambda item: item[0]):
            lanes = self._slot_pressure_lanes[voice.template]
            if lanes:
                if voice.key is None:
                    raise synth.EngineError("Callback key pressure requires a note key")
                pressure = pressures.get(voice.part, {}).get(voice.key, 0.0)
                part = values.setdefault(voice.part, {})
                for lane in lanes:
                    part.setdefault(lane, pressure)
        self._callback_voice_slots = slots
        self._key_pressures = pressures
        return values

    def _prepare_callback_depths(self, callback: EnvelopeCallback) -> None:
        parts = (
            callback.carried.keys()
            | self._callback_depth_states.keys()
            | {
                part
                for a in callback.actions
                if isinstance(
                    a,
                    (instrument_trace.VoiceStart, instrument_trace.ControlObservation),
                )
                and (part := a.part) is not None
                and (isinstance(a, instrument_trace.VoiceStart) or a.scope == "part")
            }
        )
        if self._key_pressure_lanes:
            parts |= self._key_pressures.keys() | callback.key_pressure_values.keys()
        samples: dict[str, list[np.ndarray]] = {}
        states: dict[str, list[control.CallbackControlState]] = {}
        frames = callback.end - callback.start
        default = self._callback_depth_default
        for part in (*parts, None):
            tracks = self._part_callback_tracks(part) if part is not None else {}
            previous = (
                self._callback_depth_states.get(part, default)
                if part is not None
                else default
            )
            part_samples = []
            part_states = []
            chosen = callback.key_pressure_values.get(part, {}) if part else {}
            for index, key in enumerate(self._callback_depth_lanes):
                name, _, _, _, _, group = key
                track = (
                    CallbackControl(0, ((0, chosen.get(index, 0.0)),))
                    if group is not None
                    else tracks.get(name)
                )
                signal, state = self._render_callback_depth(
                    key, track, previous[index] if previous else None, frames
                )
                if part is not None:
                    part_samples.append(signal)
                part_states.append(state)
            if part is None:
                self._callback_depth_next_default = part_states
            else:
                samples[part] = part_samples
                states[part] = part_states
        self._callback_depth_samples = samples
        self._callback_depth_next = states

    def _render_callback_depth(
        self,
        key: control.CallbackControlKey,
        track: CallbackControl | None,
        previous: control.CallbackControlState | None,
        frames: int,
    ) -> tuple[np.ndarray, control.CallbackControlState]:
        name, points, step, smoothing, initial, _ = key
        signal, state = _native.sample_callback_control(
            list(points),
            step,
            float(smoothing),
            self.definition.sample_rate,
            track.initial if track else self.controls.declarations[name].default,
            list(track.events) if track else [],
            (initial, initial, 0.0)
            if previous is None and initial is not None
            else previous,
            frames,
        )
        return np.column_stack((signal, np.ones(frames))), state

    def _callback_depth_signal(
        self,
        binding: processing.ControlBinding,
        context: synth.ControlContext,
        start: int,
        frames: int,
    ) -> np.ndarray:
        callback = self.envelope_callback
        assert callback is not None
        part = context.part
        assert part is not None and binding.callback is not None
        offset = start - callback.start
        if context.scope == "trigger" and binding.callback.key_pressure_group is None:
            key = context.key
            if key is None:
                raise synth.EngineError("Callback key pressure requires a note key")
            address = (part, key)
            if address not in self._callback_key_samples:
                events = [
                    (a.tick - callback.start, a.value)
                    for a in sorted(callback.actions, key=lambda a: (a.tick, a.ordinal))
                    if isinstance(a, instrument_trace.KeyPressureObservation)
                    and (a.control, a.part, a.key) == (binding.control, part, key)
                ]
                signal, _ = _native.sample_callback_control(
                    [0.0, 1.0],
                    0,
                    0,
                    self.definition.sample_rate,
                    callback.key_pressure_carried.get(part, {}).get(key, 0.0),
                    events,
                    None,
                    callback.end - callback.start,
                )
                self._callback_key_samples[address] = np.column_stack(
                    (signal, np.ones(len(signal)))
                )
            return self._callback_key_samples[address][offset : offset + frames]
        lane = self._callback_depth_lanes[control.callback_control_key(binding)]
        return self._callback_depth_samples[part][lane][offset : offset + frames]

    def _callback_loop_sample(
        self,
        template: str,
        part: str,
        sample: sampler.PreparedSample,
    ) -> sampler.PreparedSample:
        key = (
            template,
            part,
            sample.slice.start_frame,
            sample.slice.end_frame,
            sample.terminal_frame,
        )
        if key not in self._callback_loop_samples:
            controls = self._callback_loop_controls[template]
            tracks = self._part_callback_tracks(part)
            values = {}
            for name in controls.start_depths.keys() | controls.end_depths.keys():
                track = tracks[name]
                values[name] = track.events[-1][1] if track.events else track.initial
            points = controls.resolve(
                sample.slice, sample.playback.direction, len(sample.samples), values
            )
            self._callback_loop_samples[key] = sample.for_callback_loop(
                points, self.backend
            )
        return self._callback_loop_samples[key]

    def _part_callback_tracks(self, part: str) -> dict[str, CallbackControl]:
        if part in self._callback_tracks:
            return self._callback_tracks[part]
        callback = self.envelope_callback
        assert callback is not None
        carried = callback.carried.get(part, {})
        events: dict[str, list[tuple[int, float]]] = {}
        for action in sorted(callback.actions, key=lambda a: (a.tick, a.ordinal)):
            if (
                isinstance(action, instrument_trace.ControlObservation)
                and action.scope == "part"
                and action.part == part
                and action.control in self._callback_control_names
            ):
                events.setdefault(action.control, []).append(
                    (action.tick - callback.start, action.value)
                )
        tracks = {
            name: CallbackControl(
                carried.get(name, self.controls.declarations[name].default),
                tuple(events.get(name, ())),
            )
            for name in self._callback_control_names
        }
        self._callback_tracks[part] = tracks
        return tracks

    def _settle_amplitude_stage(
        self, voice: SampleVoiceSnapshot, stages: StageEntryEnvelope, frame: int
    ) -> None:
        renderer = voice.renderer

        def observe(name: str, entry_frame: int) -> float:
            if entry_frame != frame:
                raise synth.EngineError(
                    "Sampler stage entry precedes its control frame"
                )
            return self.controls.stage_control_value(voice.part, name, entry_frame)

        state = renderer.stage_entry
        if state is None:
            state = stages.start(frame, observe)
        if (
            renderer.release_frame is not None
            and renderer.release_frame <= renderer.frame_count
        ):
            state = stages.note_off(state, frame, observe)
        else:
            state = stages.settle(state, frame, observe)
        renderer.stage_entry = state

    def _crossfade_gain(
        self, voice: SampleVoiceSnapshot, start: int, frames: int
    ) -> np.ndarray:
        gain = np.ones(frames)
        for route, ((_, name, smoothing), index) in enumerate(
            zip(
                self.crossfade_controls[voice.template],
                voice.crossfade_sources,
                strict=True,
            )
        ):
            state = next(
                r.state
                for r in self.controls.contexts[index].ramps
                if r.control == name and r.state.smoothing == smoothing
            )
            values = control.control_samples(
                state, start, frames, self.definition.sample_rate, backend=self.backend
            )
            gain *= (
                self.native_crossfades[voice.template].control_weights(route, values)
                if self.backend == "native"
                else _crossfade_weight(
                    self.reference_fades[voice.template][route], values
                )
            )
        return gain


class PersistentSampler(OfflineSampler):
    """Bounded adapter for native sampler playback with an optional fixed host map."""

    def __init__(
        self,
        definition: PreparedSampler,
        voices: int = 16,
        action_capacity: int = 64,
        context_capacity: int = 64,
        *,
        tempo_map: TempoMap | None = None,
        envelope_controller_numbers: dict[str, int] | None = None,
    ) -> None:
        if type(voices) is not int or voices <= 0:
            raise synth.EngineError(
                "Persistent sampler voice capacity must be positive"
            )
        if type(action_capacity) is not int or action_capacity <= 0:
            raise synth.EngineError(
                "Persistent sampler action capacity must be positive"
            )
        super().__init__(
            definition,
            backend="native",
            tempo_map=tempo_map,
            envelope_controller_numbers=envelope_controller_numbers,
        )
        if type(context_capacity) is not int or context_capacity <= 0:
            raise synth.EngineError(
                "Persistent sampler context capacity must be positive"
            )
        self.context_capacity = context_capacity
        self.voice_capacity = voices
        self.action_capacity = action_capacity
        self.native_sources: dict[str, int] = {}
        self.native_voices: dict[str, NativeSampleVoice] = {}
        self.native_controls: dict[int, NativeSampleControls] = {}
        self.native_generators: dict[int, NativeSampleGenerators] = {}
        self.native_contexts: list[NativeSampleContext] = []
        self._native_loop_values: dict[str, dict[str, float]] = {}
        self._pending_native_loop_values: dict[str, dict[str, float]] = {}
        self._native_bus_owner = False
        self.live_owned = False

    def advance(
        self,
        actions: list[instrument_trace.TraceAction],
        start: int,
        end: int,
        *,
        callback_end: int | None = None,
    ) -> np.ndarray:
        if self._native_bus_owner:
            raise synth.EngineError(
                "Sampler effect buses are attached to a native live owner"
            )
        if len(actions) > self.action_capacity:
            raise synth.EngineError("Persistent sampler action capacity exceeded")
        return super().advance(actions, start, end, callback_end=callback_end)

    def advance_into(
        self,
        actions: list[instrument_trace.TraceAction],
        start: int,
        end: int,
        output: np.ndarray,
    ) -> None:
        if (
            output.shape != (end - start, len(self.definition.channels))
            or output.dtype != np.float64
            or not output.flags.c_contiguous
            or not output.flags.writeable
        ):
            raise synth.EngineError(
                "Persistent sampler output must be writable C-contiguous float64 "
                "with shape (frames, channels)"
            )
        output[:] = self.advance(actions, start, end)

    def callback_voices(self) -> list[trace.CallbackVoice]:
        if not self.native_sources:
            return super().callback_voices()
        return [
            trace.CallbackVoice(voice_id=n, attack=v.attack)
            for n, v in self.native_voices.items()
        ]

    def snapshot(self) -> PersistentSamplerSnapshot:  # ty: ignore[invalid-method-override]
        return PersistentSamplerSnapshot(
            state=super().snapshot(),
            voice_capacity=self.voice_capacity,
            action_capacity=self.action_capacity,
            native_voices=self.native_voices.copy(),
            context_capacity=self.context_capacity,
            native_contexts=self.native_contexts.copy(),
            native_loop_values={
                p: v.copy() for p, v in self._native_loop_values.items()
            },
        )

    def restore(  # ty: ignore[invalid-method-override]
        self, snapshot: PersistentSamplerSnapshot
    ) -> None:
        if snapshot.voice_capacity != self.voice_capacity:
            raise synth.EngineError("Snapshot belongs to a different voice capacity")
        if snapshot.action_capacity != self.action_capacity:
            raise synth.EngineError("Snapshot belongs to a different action capacity")
        if snapshot.context_capacity != self.context_capacity:
            raise synth.EngineError("Snapshot belongs to a different context capacity")
        super().restore(snapshot.state)
        self.native_voices = snapshot.native_voices.copy()
        self.native_contexts = snapshot.native_contexts.copy()
        self._native_loop_values = {
            p: v.copy() for p, v in snapshot.native_loop_values.items()
        }
        self._pending_native_loop_values = {}

    def add_to_native_live(
        self, runtime: object, batch_capacity: int, maximum_block_frames: int
    ) -> None:
        if not isinstance(runtime, _native.LiveRuntime):
            raise synth.EngineError("Invalid native live runtime")
        authored_buses = self.definition.document.body.effect_buses
        if authored_buses and (self.frame or self._native_bus_owner):
            raise synth.EngineError("Live sampler effect buses require a fresh sampler")
        for bus in authored_buses:
            graph = bus.graph
            if graph.maximum_block_frames < maximum_block_frames:
                raise synth.EngineError(
                    f"Sampler effect bus {bus.name} cannot fit the live block capacity"
                )
            if (
                graph.envelfos
                or graph.bindings
                or graph.modulation.routes
                or graph.modulation.parameters
                or any(
                    not isinstance(
                        p,
                        (
                            audio_effects.Gain,
                            audio_effects.Filter,
                            audio_effects.Equalizer,
                            audio_effects.Rectifier,
                            audio_effects.Lofi,
                            audio_effects.AutoPan,
                            audio_effects.PeakFollowerLimiter,
                            audio_effects.OversampledGate,
                            audio_effects.OversampledCompressor,
                            audio_effects.SympatheticStrings,
                            audio_effects.HysteresisDistortion,
                            audio_effects.PlateReverb,
                            audio_effects.TapDelay,
                            audio_effects.ChannelMatrix,
                        ),
                    )
                    for p in graph.processors
                )
            ):
                raise synth.EngineError(
                    f"Sampler effect bus {bus.name} supports static gain, filter, "
                    "equalizer, rectifier, LoFi, auto-pan, peak follower limiter, "
                    "oversampled gate and compressor, sympathetic strings, hysteresis "
                    "distortion, plate reverb, tap delay, "
                    "and channel matrices"
                )
        common = self.common_settings
        for slot in self.definition.document.body.slots:
            sample = self.definition.samples.get(slot.name)
            settings = self.slot_settings[slot.name]
            envelope = settings.envelope or common.envelope
            assert envelope is not None
            routes = np.array(
                self.definition.routes[slot.name],
                dtype=np.float64,
            )
            filter_definitions = [
                *settings.processing.filters,
                *common.processing.filters,
            ]
            filter_values = filters.parameters(
                filter_definitions,
                self.definition.sample_rate,
                1,
                backend="native",
            )
            filter_states = filters.initial_states(
                filter_definitions,
                1 if sample is None else sample.samples.shape[1],
                len(self.definition.equalizer[slot.name]),
            )
            filter_order = (
                settings.processing.filter_order
                if settings.processing.filters or settings.processing.equalizer
                else common.processing.filter_order
            )
            rows = []
            smoothing = []
            parameters = [0.0] * 12
            filter_groups: list[list[tuple[int, int, int, bool, float, float]]] = []
            equalizer_routes: list[tuple[int, int, int, int, str]] = []
            spatial = self.definition.spatial_targets.get(slot.name)
            spatial_indices: list[range] = []
            oscillator_pair_indices = None
            maps = []
            names = []
            scopes = []
            events: dict[int, str] = {}
            callback_controls: list[
                tuple[int, str, list[float], float, float, float | None, str | None]
            ] = []
            key_pressure_controls: dict[int, int] = {}
            per_key_pressure_controls: list[int] = []
            lfo_parameter_count = 0
            lfo_parameters: dict[int, dict[str, int]] = {}
            route_depth_parameters: list[tuple[int, int, int]] = []
            generator_groups: list[
                tuple[
                    processing.SoundSettings,
                    synth.PersistentModulation,
                    list[int],
                    list[tuple[str, str, int]],
                    int,
                ]
            ] = []
            for group, template in enumerate((common, settings)):
                bindings = {
                    b.name: b
                    for b in template.bindings
                    if isinstance(b, processing.ControlBinding)
                }
                eq_owners = {p.target.name for p in template.modulation.parameters}
                eq_targets = []
                band_offset = len(settings.processing.equalizer) if group == 0 else 0
                for band_index, band in enumerate(
                    template.processing.equalizer, band_offset
                ):
                    owner = f"eq-{band.name}"
                    if owner not in eq_owners:
                        continue
                    width = (
                        "resonance"
                        if band.bandwidth_octaves is None
                        else "bandwidth_octaves"
                    )
                    index = len(parameters) // 3 + len(eq_targets)
                    eq_targets.extend(
                        [(owner, "frequency_hz"), (owner, "gain_db"), (owner, width)]
                    )
                    equalizer_routes.append(
                        (
                            band_index,
                            index,
                            index + 1,
                            index + 2,
                            band.model_dump_json(),
                        )
                    )
                additional_targets = eq_targets.copy()
                if spatial is not None:
                    start = len(parameters) // 3 + len(eq_targets)
                    spatial_indices.append(range(start, start + len(spatial.targets)))
                    additional_targets.extend(
                        ("processing", n) for n in spatial.targets
                    )
                pair_targets = []
                if any(
                    p.target.name == "oscillator-pair"
                    for p in template.modulation.parameters
                ):
                    start = len(parameters) // 3 + len(additional_targets)
                    oscillator_pair_indices = (start, start + 1)
                    pair_targets = [
                        ("oscillator-pair", "detune_cents", 0.0),
                        ("oscillator-pair", "depth_scale", 1.0),
                    ]
                authored = (
                    self.definition.authored_settings
                    if group == 0
                    else self.definition.authored_slot_settings.get(slot.name)
                )
                lfo_targets = [
                    (p.target.name, p.target.parameter, p.default)
                    for p in template.modulation.parameters
                    if p.target.is_lfo_parameter()
                ]
                depth_targets = [
                    (p.target.name, p.target.parameter, p.default)
                    for p in template.modulation.parameters
                    if processing.route_depth_name(p.target) is not None
                ]
                lfo_parameter_count += len(lfo_targets) + len(depth_targets)
                prepared = synth._persistent_modulation(
                    self.definition.sample_rate,
                    common.controls,
                    authored if authored is not None else template,
                    patch_binding_order=[b.name for b in template.bindings]
                    if authored is not None
                    else None,
                    additional_targets=[
                        *((name, field, None) for name, field in additional_targets),
                        *pair_targets,
                        *lfo_targets,
                        *depth_targets,
                    ],
                )
                controls = prepared[0]
                filter_offset = len(parameters) // 3
                first_lfo = filter_offset + len(additional_targets) + len(pair_targets)
                first_filter = first_lfo + len(lfo_targets) + len(depth_targets)
                if template.envelfos:
                    generator_groups.append(
                        (
                            template,
                            prepared,
                            [
                                2 * group,
                                2 * group + 1,
                                *range(
                                    filter_offset,
                                    filter_offset + len(prepared[2]) // 3 - 2,
                                ),
                            ],
                            [
                                (n.removeprefix("envelfo-"), p, first_lfo + i)
                                for i, (n, p, _) in enumerate(lfo_targets)
                            ],
                            len(maps),
                        )
                    )
                controls[:, 2] = np.where(
                    controls[:, 2] < 2,
                    controls[:, 2] + 2 * group,
                    controls[:, 2] + filter_offset - 2,
                )
                rows.append(controls)
                events.update({len(names) + i: k for i, k in prepared[19].items()})
                for (
                    i,
                    name,
                    points,
                    step,
                    duration,
                    initial,
                    pressure_binding,
                ) in prepared[24]:
                    index = len(names) + i
                    pressure_group = None
                    if pressure_binding is not None:
                        key = control.callback_control_key(bindings[pressure_binding])
                        lane = self._callback_depth_lanes[key]
                        key_pressure_controls[index] = lane
                        pressure_group = str(lane)
                    elif prepared[4][i] == "trigger":
                        per_key_pressure_controls.append(index)
                    callback_controls.append(
                        (index, name, points, step, duration, initial, pressure_group)
                    )
                smoothing.extend(prepared[1])
                parameters[group * 6 : group * 6 + 6] = prepared[2][:6]
                parameters.extend(prepared[2][6:])
                filter_groups.append(
                    [
                        (
                            first_filter + 2 * i,
                            first_filter + 2 * i + 1,
                            int(stages),
                            bool(boundary),
                            float(minimum),
                            float(maximum),
                        )
                        for i, (
                            _,
                            stages,
                            boundary,
                            minimum,
                            maximum,
                            _,
                            _,
                        ) in enumerate(prepared[14])
                    ]
                )
                scopes.extend(prepared[4])
                names.extend(prepared[5])
                maps.extend(prepared[18][0])
            fades = []
            for (
                name,
                scope,
                facts,
                duration,
                interval,
                shape,
            ) in self.native_fade_routes[slot.name]:
                default, scope_index, minimum = facts
                start, end = interval
                rows.append(
                    np.array(
                        [
                            [
                                default,
                                scope_index,
                                len(parameters) // 3,
                                0,
                                minimum,
                                1,
                            ]
                        ],
                        dtype=np.float64,
                    )
                )
                smoothing.append(duration)
                parameters.extend([0, 0, 1])
                scopes.append(scope)
                names.append(name)
                maps.append((0, [(start, 0.0), (end, 1.0)]))
                fades.append(shape)
            stage_names = self.stage_control_names.get(slot.name, [])
            named_stage_names = sorted(
                {
                    name
                    for template in (common, settings)
                    for stage in template.modulation_stage_controls()
                    for name in stage.duration_depths.keys()
                    | stage.target_depths.keys()
                }
                - set(stage_names)
            )
            if self._callback_control_names:
                # Callback timing sums depths in physical MIDI controller order.
                ordered = sorted(
                    [*stage_names, *named_stage_names],
                    key=lambda n: (self.envelope_controller_numbers.get(n, 128), n),
                )
                if stage_names:
                    stage_names, named_stage_names = ordered, []
                else:
                    named_stage_names = ordered
            stage_controls = (len(names), stage_names) if stage_names else None
            stage_indices = {
                name: len(names) + i
                for i, name in enumerate((*stage_names, *named_stage_names))
            }
            declarations = self.definition.document.body.settings.controls
            for name in stage_indices:
                # Raw stage inputs occupy a suffix without modulation routes.
                rows.append(np.array([[declarations[name].default, 1, 0, 0, 0, 1]]))
                smoothing.append((0, 1))
                scopes.append("part")
                names.append(name)
            voice_arguments = (
                self.voice_capacity,
                batch_capacity,
                filters.native_inputs(
                    filter_definitions,
                    filter_states,
                    filter_values,
                    self.definition.sample_rate,
                    self.definition.equalizer[slot.name],
                ),
                filter_order == processing.FilterOrder.after_amplitude,
            )
            envelope_json = envelope.model_dump_json()
            if isinstance(slot, instrument.GeneratedSampleSlot):
                source = runtime.add_generated_sample(
                    slot.source.model_dump_json(),
                    slot.mapping.reference_pitch_hz,
                    routes,
                    envelope_json,
                    *voice_arguments,
                    direct_gain=slot.direct_gain,
                    stage_controls=stage_controls,
                )
            else:
                assert sample is not None
                source = runtime.add_sample(
                    sample.native_traversal,
                    routes,
                    envelope_json,
                    0,
                    *voice_arguments,
                    direct_gain=slot.direct_gain,
                    stage_controls=stage_controls,
                )
            self.native_sources[slot.name] = source
            runtime.set_sample_controls(
                source,
                np.concatenate(rows),
                smoothing,
                parameters,
                maps,
                self.context_capacity,
                fades,
                [f for g in reversed(filter_groups) for f in g],
                sorted(equalizer_routes),
                spatial=(
                    (
                        self.definition.document.body.pan_law,
                        list(zip(*spatial_indices, strict=True)),
                    )
                    if spatial is not None
                    else None
                ),
                spatial_pair_start=spatial.pair_start if spatial is not None else 0,
                oscillator_pair=oscillator_pair_indices,
                lfo_parameter_count=lfo_parameter_count,
                named_stage_controls=len(named_stage_names),
                callback_controls=callback_controls,
            )
            self.native_controls[source] = NativeSampleControls(
                names=names,
                scopes=scopes,
                events=events,
                callback_depths=len(callback_controls) > len(per_key_pressure_controls),
                key_pressure_controls=key_pressure_controls,
                per_key_pressure_controls=per_key_pressure_controls,
            )
            if generator_groups:
                bank = _native.GeneratorBank(
                    self.definition.sample_rate,
                    self.voice_capacity,
                    len(parameters) // 3,
                    np.empty((0, 4)),
                    [],
                    [],
                    [],
                )
                generator_maps: list[list[tuple[int, list[tuple[float, float]]]]] = [
                    [],
                    [],
                    [],
                    [],
                ]
                metadata = NativeSampleGenerators(
                    lfos={},
                    voice_lfos={},
                    envelopes={},
                    stages={},
                    scopes=[],
                    patch_targets=[],
                )
                route_order: list[tuple[int, int]] = []
                for (
                    template,
                    prepared,
                    parameter_map,
                    lfo_slots,
                    control_offset,
                ) in generator_groups:
                    generators, _, transforms = synth._prepare_native_generators(
                        self.definition.sample_rate,
                        self.voice_capacity,
                        template,
                        prepared,
                        self.controls.tempo_map,
                        stage_controls=stage_indices,
                    )
                    lfo, envelope, stage, _ = bank.append(generators, parameter_map)
                    offsets = [control_offset, *(len(m) for m in generator_maps)]
                    route_depth_parameters.extend(
                        (kind, offsets[kind] + route, parameter_map[index])
                        for kind, route, index in prepared[22]
                    )
                    for name, parameter, index in lfo_slots:
                        if name in prepared[9]:
                            lfo_parameters.setdefault(lfo + prepared[9][name], {})[
                                parameter
                            ] = index
                    for target, sources, base in (
                        (
                            metadata.lfos,
                            {
                                n: v
                                for n, v in prepared[8].items()
                                if template.envelfos[n].scope == "instrument"
                            },
                            lfo,
                        ),
                        (metadata.voice_lfos, prepared[9], lfo),
                        (metadata.envelopes, prepared[12], envelope),
                        (metadata.stages, prepared[16], stage),
                    ):
                        for name, index in sources.items():
                            target.setdefault(name, []).append(base + index)
                    metadata.scopes.extend(sorted(prepared[13]))
                    metadata.patch_targets.extend(
                        sorted(synth._patch_child_names(template))
                    )
                    metadata.patch_targets.extend(
                        n for n, v in template.envelfos.items() if isinstance(v, Patch)
                    )
                    route_order.extend((k, offsets[k] + i) for k, i in prepared[23])
                    for target, mappings in zip(
                        generator_maps, [*prepared[18][1:], transforms], strict=True
                    ):
                        target.extend(mappings)
                ordered_controls = {i for k, i in route_order if k == 0}
                route_order.extend(
                    (0, i) for i in range(len(maps)) if i not in ordered_controls
                )
                runtime.set_sample_generators(
                    source,
                    bank,
                    generator_maps,
                    [
                        (n, p.get("rate"), p.get("depth"))
                        for n, p in lfo_parameters.items()
                    ],
                    route_depth_parameters,
                    route_order=route_order,
                )
                self.native_generators[source] = metadata
        for bus in authored_buses:
            prepared = self.effect_buses[bus.name]
            sends = [
                (self.native_sources[slot.name], send.gain)
                for slot in self.slots.values()
                for send in slot.sends
                if send.bus == bus.name
            ]
            runtime.set_effect_graph(
                *effects.native_live_graph(prepared.renderer.definition),
                batch_capacity,
                sampler_bus=(
                    dumps(bus.model_dump(mode="json"), sort_keys=True),
                    bus.graph.maximum_block_frames,
                    (prepared.input_channels[0], prepared.input_channels[1]),
                    sends,
                    prepared.returns,
                ),
            )
        if authored_buses:
            self.effect_buses.clear()
            self._native_bus_owner = True

    def native_live_actions(
        self,
        actions: list[instrument_trace.TraceAction],
        start: int,
        end: int,
        runtime: object,
    ) -> dict[int, np.ndarray]:
        if not isinstance(runtime, _native.LiveRuntime):
            raise synth.EngineError("Invalid native live runtime")
        if start != self.frame or end <= start:
            raise synth.EngineError(
                "advance must continue from the current nonempty interval"
            )
        ordered = sorted(actions, key=lambda a: (a.tick, a.ordinal))
        if len(ordered) > self.action_capacity:
            raise synth.EngineError("Persistent sampler action capacity exceeded")
        if any(a.tick < start or a.tick >= end for a in ordered):
            raise synth.EngineError("actions must belong to the rendered interval")
        active = {
            source: runtime.active_slots(source)
            for source in self.native_sources.values()
        }
        contexts = {s: runtime.active_contexts(s) for s in self.native_sources.values()}
        self.native_contexts = [
            c for c in self.native_contexts if contexts[c.source][c.index]
        ]
        self.native_voices = {
            name: voice
            for name, voice in self.native_voices.items()
            if active[voice.source][voice.slot]
        }
        encoded: dict[int, list[list[float]]] = {
            source: [] for source in self.native_sources.values()
        }
        # A late controller event also changes the loop geometry for earlier frames.
        loop_values = {p: v.copy() for p, v in self._native_loop_values.items()}
        declarations = self.common_settings.controls
        if self._loop_control_names:
            for action in ordered:
                if (
                    isinstance(action, instrument_trace.ControlObservation)
                    and action.scope == "part"
                    and action.control in self._loop_control_names
                ):
                    assert action.part is not None
                    declarations[action.control].validate_value(action.value)
                    loop_values.setdefault(action.part, {})[action.control] = (
                        action.value
                    )
        loop_templates = {
            self.native_sources[name]: name for name in self._callback_loop_controls
        }
        loop_points: dict[tuple[str, str], tuple[int, int, int]] = {}

        def append_loop_points(source: int, voice: int, part: str, offset: int) -> None:
            if (template := loop_templates.get(source)) is None:
                return
            key = (template, part)
            if key not in loop_points:
                controls = self._callback_loop_controls[template]
                carried = loop_values.get(part, {})
                sample = self.definition.samples[template]
                points = controls.resolve(
                    sample.slice,
                    sample.playback.direction,
                    len(sample.samples),
                    {
                        n: carried.get(n, declarations[n].default)
                        for n in controls.start_depths.keys()
                        | controls.end_depths.keys()
                    },
                )
                loop_points[key] = (
                    points.start_frame,
                    points.end_frame,
                    points.pre_entry_fade_frames,
                )
            encoded[source].append([offset, 19, voice, *loop_points[key]])

        for voice in self.native_voices.values():
            if loop_values.get(voice.part) != self._native_loop_values.get(voice.part):
                append_loop_points(voice.source, voice.slot, voice.part, 0)
        pressure_carried = (
            {p: v.copy() for p, v in self._key_pressures.items()}
            if self._per_key_pressure
            else None
        )
        pressures = (
            self._prepare_callback_pressure(
                ordered,
                end,
                self._native_pressure_voices() if self._key_pressure_lanes else {},
                pressure_carried,
            )
            if self._uses_callback_pressure
            else {}
        )
        for action in ordered:
            offset = action.tick - start
            if isinstance(action, instrument_trace.Diagnostic):
                continue
            if (
                self._callback_depth_lanes
                and isinstance(
                    action,
                    (instrument_trace.VoiceStart, instrument_trace.ControlObservation),
                )
                and (part := action.part) is not None
                and (
                    isinstance(action, instrument_trace.VoiceStart)
                    or action.scope == "part"
                )
            ):
                for source, controls in self.native_controls.items():
                    if controls.callback_depths:
                        self._native_context(
                            source,
                            part,
                            None,
                            contexts[source],
                            encoded[source],
                            0 if controls.key_pressure_controls else offset,
                        )
            if isinstance(action, instrument_trace.TriggerContext):
                declarations = self.definition.document.body.settings.controls
                if action.controls.keys() != declarations.keys():
                    raise synth.EngineError(
                        "Trigger context must contain all declared controls"
                    )
                for name, value in action.controls.items():
                    declarations[name].validate_value(value)
                for source, controls in self.native_controls.items():
                    if "trigger" not in controls.scopes:
                        continue
                    context = self._native_context(
                        source,
                        action.part,
                        action.trigger_id,
                        contexts[source],
                        encoded[source],
                        offset,
                        key=action.key,
                    )
                    for index, (name, scope) in enumerate(
                        zip(controls.names, controls.scopes, strict=True)
                    ):
                        if (
                            scope == "trigger"
                            and index not in controls.per_key_pressure_controls
                        ):
                            encoded[source].append(
                                [offset, 10, context, index, action.controls[name], 0]
                            )
                continue
            if isinstance(
                action,
                (
                    instrument_trace.ControlObservation,
                    instrument_trace.KeyPressureObservation,
                ),
            ):
                declaration = self.definition.document.body.settings.controls.get(
                    action.control
                )
                if declaration is None:
                    raise synth.EngineError(f"Unknown control: {action.control}")
                declaration.validate_value(action.value)
                scope = (
                    "trigger"
                    if isinstance(action, instrument_trace.KeyPressureObservation)
                    else action.scope
                )
                for source, controls in self.native_controls.items():
                    indices = [
                        i
                        for i, (n, s) in enumerate(
                            zip(controls.names, controls.scopes, strict=True)
                        )
                        if (n, s) == (action.control, scope)
                        and i not in controls.key_pressure_controls
                        and i not in controls.per_key_pressure_controls
                    ]
                    if not indices:
                        continue
                    if isinstance(action, instrument_trace.KeyPressureObservation):
                        targets = [
                            c.index
                            for c in self.native_contexts
                            if (c.source, c.part, c.key)
                            == (source, action.part, action.key)
                        ]
                    elif action.scope == "part":
                        assert action.part is not None
                        targets = [
                            self._native_context(
                                source,
                                action.part,
                                None,
                                contexts[source],
                                encoded[source],
                                offset,
                            )
                        ]
                    elif action.scope == "trigger":
                        context = next(
                            (
                                c.index
                                for c in reversed(self.native_contexts)
                                if (c.source, c.part, c.trigger_id)
                                == (source, action.part, action.trigger_id)
                            ),
                            None,
                        )
                        targets = [] if context is None else [context]
                    else:
                        targets = [-1]
                    for context in targets:
                        for index in indices:
                            encoded[source].append(
                                [offset, 7, index, action.value, context, 0]
                            )
                continue
            if isinstance(action, instrument_trace.LFOObservation):
                found = False
                for source, generators in self.native_generators.items():
                    for index in generators.lfos.get(action.name, []):
                        found = True
                        encoded[source].append(
                            [
                                offset,
                                12,
                                index,
                                (
                                    "reset",
                                    "rate",
                                    "pause",
                                    "resume",
                                    "reverse",
                                    "seek",
                                    "shift",
                                ).index(action.action),
                                action.rate
                                if action.rate is not None
                                else action.position
                                if action.position is not None
                                else action.offset
                                if action.offset is not None
                                else 0,
                                0,
                            ]
                        )
                if not found:
                    raise synth.EngineError(f"Unknown instrument LFO: {action.name}")
                continue
            if (
                isinstance(action, instrument_trace.EnvelfoObservation)
                and action.target == "envelfo"
            ):
                assert action.name is not None
                if any(
                    action.name in g.patch_targets
                    for g in self.native_generators.values()
                ):
                    raise synth.EngineError(
                        "Patch-level Envelfo commands are not implemented"
                    )
                command = (
                    "pause",
                    "resume",
                    "reverse",
                    "seek",
                    "shift",
                    "advance",
                ).index(action.action)
                for voice in self.native_voices.values():
                    if voice.started_frame > action.tick or (
                        voice.part,
                        voice.trigger_id,
                    ) != (action.part, action.trigger_id):
                        continue
                    if (generators := self.native_generators.get(voice.source)) is None:
                        continue
                    for kind, sources in (
                        (13, generators.envelopes),
                        (14, generators.stages),
                        (15, generators.voice_lfos),
                    ):
                        for index in sources.get(action.name, []):
                            encoded[voice.source].append(
                                [
                                    offset,
                                    kind,
                                    voice.slot,
                                    index,
                                    command,
                                    action.position
                                    if action.position is not None
                                    else action.offset
                                    if action.offset is not None
                                    else 0,
                                ]
                            )
                continue
            if isinstance(action, instrument_trace.TriggerRelease):
                for name, voice in list(self.native_voices.items()):
                    if (
                        (voice.part, voice.trigger_id)
                        == (action.part, action.trigger_id)
                        and voice.trigger == enums.TriggerKind.start
                        and action.tick < voice.started_frame
                    ):
                        encoded[voice.source].append([offset, 2, voice.slot, 0, 0, 0])
                        active[voice.source][voice.slot] = False
                        del self.native_voices[name]
                continue
            if isinstance(action, trace.VoiceStart):
                if action.voice_id in self.native_voices:
                    raise synth.EngineError(
                        f"Duplicate active voice: {action.voice_id}"
                    )
                slot, sample, definition = self._voice_definition(action)
                source = self.native_sources[slot.name]
                voice = next(
                    (i for i, value in enumerate(active[source]) if not value), None
                )
                if voice is None:
                    raise synth.EngineError(
                        "Persistent sampler voice capacity exceeded"
                    )
                active[source][voice] = True
                delay = self.definition.slot_playback[slot.name].delay_frames(
                    str(action.variation.delay_seconds), self.definition.sample_rate
                )
                if delay > 2**53:
                    raise synth.EngineError(
                        "Native sample delay is not exactly representable"
                    )
                step = definition.pitch_ratio
                position_offset = action.oscillator_phase_cycles or 0.0
                if isinstance(slot, instrument.SampleSlot):
                    assert sample is not None
                    step *= sample.native_rate
                    position_offset = sample.native_traversal.start_offset(
                        slot.alignment_frames, action.variation.offset_frames
                    )
                if abs(position_offset) > 2**53:
                    raise synth.EngineError(
                        "Native sample offset is not exactly representable"
                    )
                window = action.window
                if window is not None and (
                    window.end_frame > 2**53
                    or (
                        window.terminal_frame is not None
                        and window.terminal_frame >= 2**53
                    )
                ):
                    raise synth.EngineError(
                        "Native sample source window is not exactly representable"
                    )
                self.native_voices[action.voice_id] = NativeSampleVoice(
                    source=source,
                    slot=voice,
                    part=action.part,
                    trigger_id=action.trigger_id,
                    started_frame=action.tick + delay,
                    trigger=slot.trigger,
                    key=action.key if self._key_pressure_lanes else None,
                    attack=self._callback_attack(action, slot.trigger),
                )
                if source in self.native_generators:
                    encoded[source].append(
                        [
                            offset,
                            16,
                            voice,
                            action.envelfo_key & 0xFFFF_FFFF,
                            action.envelfo_key >> 32,
                            0,
                        ]
                    )
                if (noise_key := action.noise_key) is None:
                    encoded[source].append(
                        [offset, 0, voice, step, definition.gain, position_offset]
                    )
                else:
                    encoded[source].append(
                        [
                            offset,
                            0,
                            voice,
                            noise_key & 0xFFFF_FFFF,
                            noise_key >> 32,
                            definition.gain,
                        ]
                    )
                if window is not None:
                    encoded[source].append(
                        [
                            offset,
                            18,
                            voice,
                            window.start_frame,
                            window.end_frame,
                            0
                            if window.terminal_frame is None
                            else window.terminal_frame + 1,
                        ]
                    )
                append_loop_points(source, voice, action.part, offset)
                scopes = set(self.native_controls[source].scopes)
                if source in self.native_generators:
                    scopes.update(self.native_generators[source].scopes)
                for index, kind in self.native_controls[source].events.items():
                    if kind == "note_velocity":
                        value = 2.0 if action.key is None else action.velocity
                    else:
                        value = action.key if kind == "key" else action.velocity
                    if value is None:
                        raise synth.EngineError(
                            f"{kind.title()} binding requires resolved onset {kind}"
                        )
                    encoded[source].append([offset, 11, voice, index, value, 0])
                part_context = -1
                if "part" in scopes:
                    part_context = self._native_context(
                        source,
                        action.part,
                        None,
                        contexts[source],
                        encoded[source],
                        offset,
                    )
                trigger_context = next(
                    (
                        c.index
                        for c in reversed(self.native_contexts)
                        if "trigger" in scopes
                        and (c.source, c.part, c.trigger_id)
                        == (source, action.part, action.trigger_id)
                    ),
                    -1,
                )
                if "trigger" in scopes and trigger_context == -1:
                    raise synth.EngineError(
                        "Voice is missing its trigger control context"
                    )
                if part_context != -1 or trigger_context != -1:
                    encoded[source].append(
                        [offset, 8, voice, part_context, trigger_context, 0]
                    )
                if delay:
                    encoded[source].append([offset, 6, voice, delay, 0, 0])
            elif isinstance(action, instrument_trace.VoiceRetirement):
                if (voice := self.native_voices.get(action.voice_id)) is not None:
                    kind = {"release": 1, "stop": 2, "fade": 5}[action.action]
                    if action.tick < voice.started_frame:
                        kind = 2
                    value = 0.0
                    if kind == 5:
                        assert action.fade_seconds is not None
                        value = action.fade_seconds * self.definition.sample_rate
                    elif kind == 1 and action.release_time_constant_seconds is not None:
                        kind = 17
                        value = action.release_time_constant_seconds
                    encoded[voice.source].append(
                        [offset, kind, voice.slot, value, 0, 0]
                    )
                    if kind == 2:
                        active[voice.source][voice.slot] = False
                        del self.native_voices[action.voice_id]
            elif (
                isinstance(action, instrument_trace.EnvelfoObservation)
                and action.target == "envelope"
            ):
                if action.op is not None:
                    raise synth.EngineError("op requires an FM voice")
                command = (
                    "pause",
                    "resume",
                    "reverse",
                    "seek",
                    "shift",
                    "advance",
                ).index(action.action)
                for voice in self.native_voices.values():
                    if voice.started_frame <= action.tick and (
                        voice.part,
                        voice.trigger_id,
                    ) == (
                        action.part,
                        action.trigger_id,
                    ):
                        encoded[voice.source].append(
                            [
                                offset,
                                4,
                                voice.slot,
                                command,
                                action.position
                                if action.position is not None
                                else action.offset
                                if action.offset is not None
                                else 0,
                                0,
                            ]
                        )
            else:
                raise synth.EngineError(
                    f"Unsupported native live sampler action at frame {action.tick}: "
                    f"{type(action).__name__}"
                )
        if self._uses_callback_pressure:
            self._encode_callback_pressure(
                pressures, pressure_carried, ordered, start, encoded
            )
        if any(len(r) > self.action_capacity for r in encoded.values()):
            raise synth.EngineError("Persistent sampler action capacity exceeded")
        self._pending_native_loop_values = loop_values
        return {
            source: np.asarray(rows, dtype=np.float64).reshape(-1, 6)
            for source, rows in encoded.items()
        }

    def _native_pressure_voices(self) -> dict[str, CallbackPressureVoice]:
        templates = {source: name for name, source in self.native_sources.items()}
        return {
            name: CallbackPressureVoice(
                part=voice.part,
                trigger_id=voice.trigger_id,
                template=templates[voice.source],
                key=voice.key,
                start=voice.started_frame,
            )
            for name, voice in self.native_voices.items()
        }

    def _encode_callback_pressure(
        self,
        pressures: dict[str, dict[int, float]],
        carried: dict[str, dict[int, float]] | None,
        actions: list[instrument_trace.TraceAction],
        start: int,
        encoded: dict[int, list[list[float]]],
    ) -> None:
        tracks: dict[tuple[str, int], list[tuple[int, float]]] = {}
        if carried is not None:
            name = self.common_settings.key_pressure_control
            for action in actions:
                if (
                    isinstance(action, instrument_trace.KeyPressureObservation)
                    and action.control == name
                ):
                    tracks.setdefault((action.part, action.key), []).append(
                        (action.tick - start, action.value)
                    )
        for context in self.native_contexts:
            controls = self.native_controls[context.source]
            rows = encoded[context.source]
            if context.trigger_id is not None:
                if carried is not None and context.key is not None:
                    track = tracks.get((context.part, context.key), [])
                    initial = carried.get(context.part, {}).get(context.key, 0.0)
                    for index in controls.per_key_pressure_controls:
                        rows.append([0, 20, index, initial, context.index, 0])
                        rows.extend(
                            [offset, 20, index, pressure, context.index, 0]
                            for offset, pressure in track
                        )
                continue
            for index, lane in controls.key_pressure_controls.items():
                pressure = pressures.get(context.part, {}).get(lane, 0.0)
                # Offset zero holds the selected raw value for the whole callback.
                rows.append([0, 7, index, pressure, context.index, 0])
        for source, rows in encoded.items():
            controls = self.native_controls[source]
            if controls.key_pressure_controls or controls.per_key_pressure_controls:
                rows.sort(key=lambda row: row[0])

    def finish_native_live_block(
        self, end: int, runtime: object, staged: "PersistentSampler | None" = None
    ) -> None:
        if not isinstance(runtime, _native.LiveRuntime):
            raise synth.EngineError("Invalid native live runtime")
        active = {
            source: runtime.active_slots(source)
            for source in self.native_sources.values()
        }
        if staged is None:
            staged = self
        self.native_voices = {
            name: voice
            for name, voice in staged.native_voices.items()
            if active[voice.source][voice.slot]
        }
        self.native_contexts = staged.native_contexts
        self._key_pressures = staged._key_pressures
        self._callback_voice_slots = staged._callback_voice_slots
        self._native_loop_values = staged._pending_native_loop_values
        self._pending_native_loop_values = {}
        self.frame = end

    def _native_context(
        self,
        source: int,
        part: str,
        trigger_id: str | None,
        used: list[bool],
        rows: list[list[float]],
        offset: int,
        *,
        key: int | None = None,
    ) -> int:
        previous = next(
            (
                c
                for c in reversed(self.native_contexts)
                if (c.source, c.part, c.trigger_id) == (source, part, trigger_id)
            ),
            None,
        )
        if previous is not None and trigger_id is None:
            return previous.index
        index = next((i for i, u in enumerate(used) if not u), None)
        if index is None:
            raise synth.EngineError("Persistent sampler context capacity exceeded")
        used[index] = True
        if previous is not None and previous.key is None:
            self.native_contexts.remove(previous)
        self.native_contexts.append(
            NativeSampleContext(
                source=source, index=index, part=part, trigger_id=trigger_id, key=key
            )
        )
        rows.append([offset, 9, index, 1 if trigger_id is None else 2, 0, 0])
        return index

    def _apply(self, action: instrument_trace.TraceAction) -> None:
        if (
            isinstance(action, trace.VoiceStart)
            and len(self.voices) + len(self.pending) >= self.voice_capacity
        ):
            raise synth.EngineError("Persistent sampler voice capacity exceeded")
        super()._apply(action)


def _validate_settings(settings: processing.SoundSettings) -> None:
    if settings.envelope is not None:
        synth.validate_envelope(settings.envelope)
    if settings.processing != processing.Processing(
        volume_db=settings.processing.volume_db,
        tuning_cents=settings.processing.tuning_cents,
        pan=settings.processing.pan,
        stereo_balance=settings.processing.stereo_balance,
        stereo_width=settings.processing.stereo_width,
        stereo_position=settings.processing.stereo_position,
        equalizer=settings.processing.equalizer,
        filters=settings.processing.filters,
        filter_order=settings.processing.filter_order,
    ):
        raise synth.EngineError(
            "Only sample volume, tuning, spatial, EQ and filter processing "
            "are implemented"
        )
    synth.validate_generators(
        settings,
        allow_velocity_bindings=True,
        allow_key_bindings=True,
        allow_stopped_transport=True,
        allow_note_velocity_bindings=True,
    )
    synth.validate_modulation(
        settings,
        tuple(
            (p.target.name, p.target.parameter)
            for p in settings.modulation.parameters
            if p.target.name.startswith("eq-")
            or p.target.name == "oscillator-pair"
            or p.target.name == "processing"
            and p.target.parameter in ("pan", *STEREO_TARGETS)
            or p.target.is_lfo_parameter()
            or processing.route_depth_name(p.target) is not None
        ),
    )


def _equalizer_coefficients(
    slot: processing.SoundSettings,
    common: processing.SoundSettings,
    slot_values: dict[tuple[str, str], np.ndarray],
    common_values: dict[tuple[str, str], np.ndarray],
    prepared: list[processing.BiquadCoefficients],
    rate: int,
    frames: int,
) -> np.ndarray | None:
    if not any(
        n.startswith("eq-")
        for values in (slot_values, common_values)
        for n, _ in values
    ):
        return None
    result = np.tile(
        np.array([[c.b0, c.b1, c.b2, c.a1, c.a2] for c in prepared]),
        (frames, 1, 1),
    )
    offset = 0
    for settings, values in ((slot, slot_values), (common, common_values)):
        for i, band in enumerate(settings.processing.equalizer, offset):
            owner = f"eq-{band.name}"
            width_name = (
                "resonance" if band.bandwidth_octaves is None else "bandwidth_octaves"
            )
            frequency = values.get((owner, "frequency_hz"))
            gain = values.get((owner, "gain_db"))
            width = values.get((owner, width_name))
            if frequency is None and gain is None and width is None:
                continue
            previous = None
            coefficients = prepared[i]
            for j in range(frames):
                inputs = (
                    None if frequency is None else float(frequency[j]),
                    None if gain is None else float(gain[j]),
                    None if width is None else float(width[j]),
                )
                if inputs != previous:
                    coefficients = band.biquad_coefficients(
                        rate, frequency_hz=inputs[0], gain_db=inputs[1], width=inputs[2]
                    )
                    previous = inputs
                result[j, i] = [
                    coefficients.b0,
                    coefficients.b1,
                    coefficients.b2,
                    coefficients.a1,
                    coefficients.a2,
                ]
        offset += len(settings.processing.equalizer)
    return result


def _layer_gain(slot: instrument.Slot, action: trace.VoiceStart) -> float:
    gain = 1.0
    for fade in slot.crossfades:
        if isinstance(fade, crossfade.ControlCrossfade):
            continue
        value = (
            action.key if fade.input == enums.CrossfadeInput.key else action.velocity
        )
        if value is None:
            raise synth.EngineError("Key crossfade requires resolved onset key")
        gain *= float(_crossfade_weight(fade, np.asarray(value)))
    return gain


def _crossfade_weight(fade: crossfade.Crossfade, values: np.ndarray) -> np.ndarray:
    if fade.start == fade.end:
        return (values >= fade.start).astype(float)
    position = np.clip((values - fade.start) / (fade.end - fade.start), 0, 1)
    inward = fade.direction == enums.FadeDirection.fade_in
    weight = position if inward else 1 - position
    if fade.curve == enums.FadeCurve.equal_power:
        curved = np.sin(pi * position / 2) if inward else np.cos(pi * position / 2)
        weight = np.where((position == 0) | (position == 1), weight, curved)
    elif fade.curve == enums.FadeCurve.square_root:
        weight = np.sqrt(weight)
    return weight


def _maximum_tuning(settings: processing.SoundSettings) -> float:
    return next(
        (
            parameter.maximum
            for parameter in settings.modulation.parameters
            if parameter.target.name == "processing"
            and parameter.target.parameter == "tuning_cents"
        ),
        settings.processing.tuning_cents,
    )
