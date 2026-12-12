"""Deterministic noise with shared envelope, filter, and control processing."""

from fractions import Fraction
from typing import Literal, Self, cast

import numpy as np
from envelfo import patch
from pydantic import ConfigDict, Field, model_validator
from ufor import instrument_trace, modulation
from ufor.base import Model
from ufor.noise import (
    Lfsr,
    NoiseKind,
    Pitched,
    RandomSteps,
    coefficients,
    memory_size,
    parameter,
    sample,
)
from ufor.samples.processing import FilterOrder, Processing, ResonantFilter
from ufor.synth import NoiseVoice, SynthInstrumentScore
from ufor.synth_trace import VoiceStart

from . import _native, filters, modal, native, synth


class PreparedVoice(synth.PreparedVoiceEnvelope, frozen=True):
    noise: NoiseKind = "white"
    routes: list[list[float]]
    filters: list[ResonantFilter] = Field(default_factory=list)

    @model_validator(mode="after")
    def noise_profile(self) -> Self:
        if len(self.routes) != 1 or not self.routes[0]:
            raise synth.EngineError("Noise routes require one mono source")
        filters.parameters(self.filters, self.sample_rate, 1)
        coefficients(self.noise, self.sample_rate)
        return self


class VoiceRenderer(synth.VoiceEnvelopeRenderer):
    definition: PreparedVoice
    backend: Literal["numpy", "native"] = "numpy"
    stream_key: int = Field(strict=True, ge=0, lt=2**64)
    frame_count: int = Field(default=0, strict=True, ge=0, le=2**64)
    brown_previous: float | None = Field(default=None, ge=-1, le=1)
    source_state: list[float] = Field(default_factory=list)
    filter_states: list[filters.FilterState] = Field(default_factory=list)

    @model_validator(mode="after")
    def noise_state(self) -> Self:
        source = self.definition.noise
        if source == "brown":
            if self.brown_previous is None or (
                self.frame_count == 0 and self.brown_previous != 0
            ):
                raise ValueError(
                    "Brown noise requires a previous sample, zero at onset"
                )
        elif self.brown_previous is not None:
            raise ValueError("Only brown noise retains a previous sample")
        size = 0 if source == "brown" else memory_size(source)
        if len(self.source_state) != size or (
            not self.frame_count and any(self.source_state)
        ):
            raise ValueError("Invalid noise source state")
        if (
            isinstance(source, (Pitched, RandomSteps))
            and not 0 <= self.source_state[0] < self.definition.sample_rate
        ):
            raise ValueError("Invalid noise phase")
        if (
            isinstance(source, Lfsr)
            and self.frame_count
            and not (
                self.source_state[0].is_integer()
                and 0 < self.source_state[0] < 2**source.bits
            )
        ):
            raise ValueError("Invalid noise shift register")
        return self

    @classmethod
    def start(
        cls,
        definition: PreparedVoice,
        stream_key: int,
        backend: Literal["numpy", "native"] = "numpy",
    ) -> "VoiceRenderer":
        return cls(
            definition=definition.model_copy(deep=True),
            stream_key=stream_key,
            backend=backend,
            brown_previous=0.0 if definition.noise == "brown" else None,
            source_state=[]
            if definition.noise == "brown"
            else [0.0] * memory_size(definition.noise),
            filter_states=filters.initial_states(definition.filters, 1),
        )

    def render(
        self,
        frames: int,
        gains: np.ndarray,
        filter_values: np.ndarray | None = None,
        source_values: np.ndarray | None = None,
    ) -> np.ndarray:
        if frames < 0:
            raise synth.EngineError("Noise frame count must be nonnegative")
        count = self.active_frames(frames)
        if (
            gains.shape != (count,)
            or not np.all(np.isfinite(gains))
            or np.any(gains < 0)
        ):
            raise synth.EngineError(
                "Noise gains must be finite, nonnegative, and match active frames"
            )
        if self.frame_count + count > 2**64:
            raise synth.EngineError("Noise counter exhausted")
        output = np.zeros((frames, len(self.definition.routes[0])))
        if count == 0:
            return output
        definition = self.definition
        if source_values is not None:
            low, high = _bounds(definition.noise, definition.sample_rate)
            if (
                parameter(definition.noise) is None
                or source_values.shape != (count,)
                or not np.all((source_values >= low) & (source_values <= high))
            ):
                raise synth.EngineError("Invalid noise modulation")
        history = (
            self.source_state.copy()
            if self.brown_previous is None
            else [self.brown_previous]
        )
        values = filters.parameters(
            definition.filters,
            definition.sample_rate,
            count,
            filter_values,
            self.frame_count,
            backend=self.backend,
        )
        if self.backend == "native":
            audio, memory, history = _native.render_noise(
                self.stream_key,
                self.frame_count,
                definition.sample_rate,
                gains,
                self.amplitude_spans(count),
                np.array(definition.routes[0]),
                filters.native_inputs(
                    definition.filters,
                    self.filter_states,
                    values,
                    definition.sample_rate,
                ),
                definition.filter_order == FilterOrder.after_amplitude,
                noise=_document(definition.noise),
                state=history,
                values=source_values,
            )
            states = filters.restored_states(memory)
        else:
            audio = self._source_samples(count, history, source_values)
            amplitudes = self.amplitude_samples(count) * gains
            if definition.filter_order == FilterOrder.after_amplitude:
                audio *= amplitudes[:, None]
            audio, states = filters.filter_samples(
                definition.filters,
                self.filter_states,
                audio,
                values,
                definition.sample_rate,
            )
            if definition.filter_order == FilterOrder.before_amplitude:
                audio *= amplitudes[:, None]
            audio = synth.route_samples(audio, definition.routes)
        if not np.all(np.isfinite(audio)):
            raise synth.EngineError("Non-finite noise output")
        output[:count] = audio
        self.filter_states = states
        if definition.noise == "brown":
            self.brown_previous = history[0]
        else:
            self.source_state = history
        self.frame_count += count
        return output

    def _source_samples(
        self, count: int, history: list[float], values: np.ndarray | None
    ) -> np.ndarray:
        if self.definition.noise == "white":
            return noise_samples(self.stream_key, self.frame_count, count)
        source = self.definition.noise
        rate = self.definition.sample_rate
        constants = coefficients(source, rate)
        samples = np.empty((count, 1))
        for i in range(count):
            samples[i, 0] = sample(
                source,
                self.stream_key,
                self.frame_count + i,
                rate,
                constants,
                history,
                None if values is None else float(values[i]),
            )
        return samples


class PreparedNoise(Model, frozen=True):
    sample_rate: int
    channels: list[str]
    score: SynthInstrumentScore


class VoiceSnapshot(Model, frozen=True):
    voice_id: str
    part: str
    trigger_id: str | None
    template: str
    renderer: VoiceRenderer
    sources: dict[str, int]
    modal_state: list[list[float]] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )


class NoiseSnapshot(Model, frozen=True):
    control_interval: int = Field(strict=True, gt=0)
    backend: Literal["numpy", "native"]
    definition: PreparedNoise
    frame: int
    voices: list[VoiceSnapshot]
    contexts: list[synth.ControlContext]
    lfos: list[synth.LFOSource]
    envelopes: list[synth.EnvelopeSource]
    graphs: dict[str, patch.PatchState]


class PersistentNoiseSnapshot(Model, frozen=True):
    definition: PreparedNoise
    action_capacity: int
    context_capacity: int
    frame: int
    voices: dict[str, int]
    voice_triggers: dict[str, synth.VoiceAddress]
    part_contexts: dict[str, int]
    trigger_contexts: dict[tuple[str, str], int]
    trigger_velocities: dict[int, float | None]
    state: _native.SynthRuntimeSnapshot

    model_config = ConfigDict(arbitrary_types_allowed=True)


class OfflineNoise:
    """Consume uFor prepared synth actions for a noise-only instrument instance."""

    live_owned = False

    def __init__(
        self,
        definition: PreparedNoise,
        backend: Literal["numpy", "native"] = "numpy",
        control_interval: int = 1,
    ) -> None:
        if backend not in ("numpy", "native"):
            raise synth.EngineError(f"Unknown noise backend: {backend}")
        self.backend: Literal["numpy", "native"] = backend
        self.definition = definition.model_copy(deep=True)
        self.frame = 0
        self.voices: dict[str, VoiceSnapshot] = {}
        self.templates = {
            v.name: v
            for v in self.definition.score.body.voices
            if isinstance(v, NoiseVoice)
        }
        self.controls = synth.ControlRenderer(
            definition.sample_rate,
            definition.score.body.controls,
            list(self.templates.values()),
            backend,
            control_interval,
        )

    def advance(
        self,
        actions: list[instrument_trace.TraceAction],
        start: int,
        end: int,
    ) -> np.ndarray:
        output = synth.render_actions(
            actions,
            start,
            end,
            self.frame,
            len(self.definition.channels),
            self._render,
            self._apply,
        )
        self.frame = end
        return output

    def snapshot(self) -> NoiseSnapshot:
        return NoiseSnapshot(
            control_interval=self.controls.control_interval,
            backend=self.backend,
            definition=self.definition,
            frame=self.frame,
            voices=list(self.voices.values()),
            contexts=self.controls.contexts,
            lfos=self.controls.lfos,
            envelopes=self.controls.envelopes,
            graphs=self.controls.graphs,
        ).model_copy(deep=True)

    def restore(self, snapshot: NoiseSnapshot) -> None:
        if snapshot.control_interval != self.controls.control_interval:
            raise synth.EngineError("Snapshot belongs to a different control interval")
        if snapshot.definition != self.definition:
            raise synth.EngineError(
                "Snapshot belongs to a different prepared noise synth"
            )
        if snapshot.backend != self.backend or any(
            v.renderer.backend != self.backend for v in snapshot.voices
        ):
            raise synth.EngineError("Snapshot belongs to a different noise backend")
        snapshot = snapshot.model_copy(deep=True)
        for voice in snapshot.voices:
            bank = self.templates[voice.template].processing.modal_bank
            if len(voice.modal_state) != (len(bank.modes) if bank else 0) or any(
                len(m) != 2 for m in voice.modal_state
            ):
                raise synth.EngineError("Invalid modal bank snapshot")
        self.frame = snapshot.frame
        self.voices = {v.voice_id: v for v in snapshot.voices}
        self.controls.clear_cache()
        self.controls.contexts = snapshot.contexts
        self.controls.lfos = snapshot.lfos
        self.controls.envelopes = snapshot.envelopes
        self.controls.graphs = snapshot.graphs

    def _apply(self, action: instrument_trace.TraceAction) -> None:
        if synth.apply_amplitude_event(
            action, ((v.renderer, v.part, v.trigger_id) for v in self.voices.values())
        ):
            return
        if self.controls.apply(action, self.voices):
            return
        if isinstance(action, instrument_trace.VoiceRetirement):
            if action.action == "fade":
                raise synth.EngineError("Fade retirement is not implemented")
            if action.action == "stop":
                self.voices.pop(action.voice_id, None)
                self.controls.stop(action.voice_id)
            elif voice := self.voices.get(action.voice_id):
                if voice.renderer.release():
                    assert voice.renderer.release_frame is not None
                    self.controls.release(
                        self.templates[voice.template],
                        voice.sources,
                        action,
                        Fraction(action.tick, self.definition.sample_rate)
                        + (voice.renderer.release_frame - voice.renderer.frame_count)
                        / self.definition.sample_rate,
                    )
            return
        if not isinstance(action, VoiceStart):
            raise synth.EngineError(f"Unsupported noise action at frame {action.tick}")
        template = self.templates.get(action.template)
        if (
            template is None
            or action.settings != template
            or action.oscillator is not None
            or action.channels != template.channels
        ):
            raise synth.EngineError(
                "Voice start must match its prepared noise template"
            )
        if action.noise_key is None:
            raise synth.EngineError("Noise voice requires a resolved stream key")
        if action.voice_id in self.voices:
            raise synth.EngineError(f"Duplicate active voice: {action.voice_id}")
        bank = template.processing.modal_bank
        self.voices[action.voice_id] = VoiceSnapshot(
            voice_id=action.voice_id,
            part=action.part,
            trigger_id=action.trigger_id,
            template=template.name,
            sources=self.controls.sources(template, action),
            modal_state=[[0.0, 0.0] for _ in bank.modes] if bank else [],
            renderer=VoiceRenderer.start(
                PreparedVoice(
                    noise=template.noise,
                    sample_rate=self.definition.sample_rate,
                    envelope=template.envelope,
                    minimum_hold_seconds=template.minimum_hold_seconds,
                    filters=template.processing.filters,
                    filter_order=template.processing.filter_order,
                    routes=[[1.0]]
                    if bank
                    else native.channel_routes(
                        ["mono"], self.definition.channels, template.channels
                    ),
                ),
                stream_key=action.noise_key,
                backend=self.backend,
            ),
        )

    def _render(self, start: int, frames: int) -> np.ndarray:
        output = np.zeros((frames, len(self.definition.channels)))
        for voice in list(self.voices.values()):
            renderer = voice.renderer
            count = renderer.active_frames(frames)
            template = self.templates[voice.template]
            bank = template.processing.modal_bank
            values = self.controls.values(
                template, voice.sources, start, frames if bank else count
            )
            _, gains, filter_values = synth.processing_parameters(
                template,
                {k: v[:count] for k, v in values.items()}
                if bank and count < frames
                else values,
                self.definition.sample_rate,
                start,
                count,
                backend=self.backend,
            )
            p = parameter(template.noise)
            source_values = values.get(("noise", p[0])) if p else None
            audio = renderer.render(
                frames,
                gains * 10 ** (template.processing.volume_db / 20),
                filter_values,
                None if source_values is None else source_values[:count],
            )
            if bank:
                audio, complete = modal.render_voice(
                    bank,
                    voice.modal_state,
                    audio,
                    values,
                    self.definition.sample_rate,
                    count,
                    self.backend,
                )
                routes = native.channel_routes(
                    ["mono"], self.definition.channels, template.channels
                )
                audio = synth.route_samples(audio, routes)
            else:
                complete = renderer.complete
            output += audio
            if complete:
                del self.voices[voice.voice_id]
                self.controls.stop(voice.voice_id)
        return output


class PersistentNoise(synth.PersistentSynth):
    """Bounded native noise-v1 runtime for one static voice template."""

    def __init__(
        self,
        definition: PreparedNoise,
        voices: int = 16,
        action_capacity: int = 64,
        context_capacity: int = 64,
    ) -> None:
        if type(voices) is not int or voices <= 0:
            raise synth.EngineError("Persistent noise voice capacity must be positive")
        if type(action_capacity) is not int or action_capacity <= 0:
            raise synth.EngineError("Persistent noise action capacity must be positive")
        if type(context_capacity) is not int or context_capacity <= 0:
            raise synth.EngineError(
                "Persistent noise context capacity must be positive"
            )
        templates = definition.score.body.voices
        if len(templates) != 1 or not isinstance(templates[0], NoiseVoice):
            raise synth.EngineError(
                "Persistent noise requires one noise voice template"
            )
        template = templates[0]
        if template.processing != Processing(
            modal_bank=template.processing.modal_bank,
            volume_db=template.processing.volume_db,
            filters=template.processing.filters,
            filter_order=template.processing.filter_order,
        ):
            raise synth.EngineError(
                "Persistent noise spatial processing is not implemented"
            )
        route = native.channel_routes(["mono"], definition.channels, template.channels)[
            0
        ]
        rate = definition.sample_rate
        shared = synth.PreparedSynth(
            sample_rate=rate,
            channels=definition.channels,
            instrument=definition.score.body,
        )
        source_parameters: list[
            tuple[
                tuple[str, str], int, modulation.Operation, float | None, float, float
            ]
        ] = [
            (
                ("processing", "amplitude"),
                0,
                modulation.Operation.multiply,
                None,
                0.0,
                1e300,
            )
        ]
        bank = template.processing.modal_bank
        if bank:
            for index, target in enumerate(modal.TARGETS, 1):
                low, high = (-12700.0, 12700.0) if index == 1 else (0.0, 1.0)
                source_parameters.append(
                    (target, index, modulation.Operation.add, None, low, high)
                )
        if p := parameter(template.noise):
            source_parameters.append(
                (
                    ("noise", p[0]),
                    len(source_parameters),
                    modulation.Operation.add,
                    p[2],
                    *_bounds(template.noise, rate),
                )
            )
        self.definition = definition.model_copy(deep=True)
        self.instrument = self.definition.score.body
        self.template = template
        self.frame = 0
        self.voices: dict[str, int] = {}
        self.voice_triggers: dict[str, synth.VoiceAddress] = {}
        self.action_capacity = action_capacity
        self.context_capacity = context_capacity
        self._action_buffer = np.empty((action_capacity, 6), dtype=np.float64)
        prepared = synth._persistent_modulation(
            shared.sample_rate, shared.instrument.controls, template, source_parameters
        )
        (
            controls,
            smoothing,
            parameters,
            self.control_sources,
            self.control_scopes,
            self.source_controls,
            lfos,
            lfo_documents,
            self.lfo_sources,
            self.voice_lfo_sources,
            envelope_documents,
            envelope_parameters,
            self.named_envelfo_sources,
            self.source_scopes,
            runtime_filters,
            staged_envelfos,
            self.staged_envelfo_sources,
            event_connections,
            route_maps,
            self.event_bindings,
        ) = prepared[:20]
        if "velocity" in self.event_bindings.values():
            self.source_scopes.add("trigger")
        self.trigger_velocities: dict[int, float | None] = {}
        self.part_contexts: dict[str, int] = {}
        self.trigger_contexts: dict[tuple[str, str], int] = {}
        generators = _native.GeneratorBank(
            rate,
            voices,
            len(parameters) // 3,
            lfos,
            lfo_documents,
            envelope_documents,
            envelope_parameters,
        )
        generators.set_staged_envelfos(staged_envelfos, event_connections)
        generators.set_envelfo_state_owners(*prepared[21])
        self.runtime = _native.SynthRuntime.noise(
            rate,
            np.tile(np.asarray(route, dtype=np.float64), (voices, 1)),
            template.envelope.model_dump_json(),
            _native.prepare_hold_frames(str(template.minimum_hold_seconds), rate),
            controls,
            smoothing,
            generators,
            runtime_filters,
            parameters,
            context_capacity,
            template.processing.filter_order == FilterOrder.after_amplitude,
            noise=_document(template.noise),
            modal_bank=bank.model_dump_json() if bank else None,
        )
        for kind, mappings in enumerate(route_maps):
            self.runtime.set_route_maps(kind, mappings)
        self.runtime.set_route_order(prepared[23])

    def snapshot(self) -> PersistentNoiseSnapshot:  # ty: ignore[invalid-method-override]
        return PersistentNoiseSnapshot(
            definition=cast(PreparedNoise, self.definition).model_copy(deep=True),
            action_capacity=self.action_capacity,
            context_capacity=self.context_capacity,
            frame=self.frame,
            voices=self.voices.copy(),
            voice_triggers=self.voice_triggers.copy(),
            part_contexts=self.part_contexts.copy(),
            trigger_contexts=self.trigger_contexts.copy(),
            trigger_velocities=self.trigger_velocities.copy(),
            state=self.runtime.snapshot(),
        )

    def restore(  # ty: ignore[invalid-method-override]
        self, snapshot: PersistentNoiseSnapshot
    ) -> None:
        if snapshot.definition != self.definition:
            raise synth.EngineError(
                "Snapshot belongs to a different prepared noise synth"
            )
        if snapshot.action_capacity != self.action_capacity:
            raise synth.EngineError("Snapshot belongs to a different action capacity")
        if snapshot.context_capacity != self.context_capacity:
            raise synth.EngineError("Snapshot belongs to a different context capacity")
        self.runtime.restore(snapshot.state)
        self.frame = snapshot.frame
        self.voices = snapshot.voices.copy()
        self.voice_triggers = snapshot.voice_triggers.copy()
        self.part_contexts = snapshot.part_contexts.copy()
        self.trigger_contexts = snapshot.trigger_contexts.copy()
        self.trigger_velocities = snapshot.trigger_velocities.copy()

    def _start(
        self, action: VoiceStart, active: list[bool]
    ) -> tuple[int, float, float, float]:
        if action.voice_id in self.voices:
            raise synth.EngineError(f"Duplicate active voice: {action.voice_id}")
        if (
            action.template != self.template.name
            or action.settings != self.template
            or action.oscillator is not None
            or action.channels != self.template.channels
        ):
            raise synth.EngineError(
                "Voice start must match its prepared noise template"
            )
        if action.noise_key is None:
            raise synth.EngineError("Noise voice requires a resolved stream key")
        slot = next((i for i, value in enumerate(active) if not value), None)
        if slot is None:
            raise synth.EngineError("Persistent noise voice capacity exceeded")
        active[slot] = True
        self.voices[action.voice_id] = slot
        self.voice_triggers[action.voice_id] = synth.VoiceAddress(
            part=action.part, trigger_id=action.trigger_id
        )
        return (
            slot,
            action.noise_key & 0xFFFF_FFFF,
            action.noise_key >> 32,
            10 ** (self.template.processing.volume_db / 20),
        )


def prepare(score: SynthInstrumentScore | _native.PreparedSynthScore) -> PreparedNoise:
    """Validate the supported source profile without silently dropping settings."""
    score, rate, channels = synth.prepare_score_layout(score, "Noise")
    for voice in score.body.voices:
        if not isinstance(voice, NoiseVoice):
            raise synth.EngineError("Noise engine requires noise voice templates")
        synth.validate_generators(
            voice, allow_velocity_bindings=True, allow_key_bindings=True
        )
        if voice.processing != Processing(
            modal_bank=voice.processing.modal_bank,
            volume_db=voice.processing.volume_db,
            filters=voice.processing.filters,
            filter_order=voice.processing.filter_order,
        ):
            raise synth.EngineError(
                "Only noise volume, filters and modal banks are implemented"
            )
        if any(c.mode == "fade" for c in voice.chokes):
            raise synth.EngineError("Fade retirement is not implemented")
        synth.validate_envelope(voice.envelope)
        coefficients(voice.noise, rate)
        targets = modal.TARGETS if voice.processing.modal_bank else ()
        if p := parameter(voice.noise):
            targets = (*targets, ("noise", p[0]))
            low, high = _bounds(voice.noise, rate)
            if any(
                m.target.name == "noise" and (m.minimum < low or m.maximum > high)
                for m in voice.modulation.parameters
            ):
                raise synth.EngineError("Noise modulation exceeds source range")
        synth.validate_modulation(voice, targets)
        filters.parameters(voice.processing.filters, rate, 1)
    return PreparedNoise(sample_rate=rate, channels=channels, score=score)


def _document(source: NoiseKind) -> str:
    return source if isinstance(source, str) else source.model_dump_json()


def _bounds(source: NoiseKind, rate: int) -> tuple[float, float]:
    if isinstance(source, Pitched):
        return float(np.nextafter(0.0, 1.0)), rate / 2
    if isinstance(source, RandomSteps) or (
        not isinstance(source, str) and source.kind == "dust"
    ):
        return float(np.nextafter(0.0, 1.0)), float(rate)
    return -6.0, 6.0


def noise_samples(stream_key: int, start: int, frames: int) -> np.ndarray:
    """Vectorized noise-v1 samples; integer arithmetic wraps modulo 2**64."""
    if not 0 <= stream_key < 2**64 or start < 0 or frames < 0 or start + frames > 2**64:
        raise synth.EngineError("Invalid noise key or exhausted counter")
    if frames == 0:
        return np.empty((0, 1))
    indices = np.arange(frames, dtype=np.uint64) + np.uint64(start)
    words = np.uint64(stream_key) + (indices + np.uint64(1)) * np.uint64(
        0x9E3779B97F4A7C15
    )
    words = (words ^ (words >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    words = (words ^ (words >> 27)) * np.uint64(0x94D049BB133111EB)
    words ^= words >> 31
    return (2 * ((words >> 11).astype(np.float64) / 2**53) - 1)[:, None]
