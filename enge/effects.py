"""Prepared effect graphs with independent NumPy and persistent Rust rendering."""

from collections.abc import Callable
from fractions import Fraction
from functools import cached_property
from math import ceil, exp, floor, fsum, isfinite, pow, prod, sqrt
from typing import Literal

import numpy as np
from envelfo import patch
from pydantic import BaseModel, ConfigDict, Field
from ufor import audio_effects, instrument_trace, modulation
from ufor.control import TempoMap
from ufor.oscillator import Waveform
from ufor.samples import processing
from ufor.samples.processing import FilterBoundary, FilterResponse, FollowerBinding

from . import (
    _native,
    auto_pan,
    bitcrusher,
    captured_buffer,
    click_reducer,
    compressor,
    convolution,
    dynamic_eq,
    dynamics,
    effect_controls,
    filters,
    follower,
    frequency_shifter,
    highpass,
    limiter,
    lofi,
    looper,
    mixer,
    multiband,
    octave,
    oversampled_compressor,
    oversampled_gate,
    peak_follower_limiter,
    phaser,
    pitch_tracker,
    rectifier,
    resonant,
    routing,
    spectral_blur,
    spectral_delay,
    spectral_denoiser,
    spectral_freeze,
    spectral_morph,
    spectral_transform,
    sympathetic_strings,
    synth,
    transient,
    waveshaper,
)
from .bitcrusher import BitcrusherState
from .captured_buffer import CapturedBufferState
from .click_reducer import ClickReducerState
from .convolution import ConvolutionState
from .dynamics import GateState
from .effect_controls import EffectControlPlan
from .frequency_shifter import FrequencyShifterState
from .highpass import HighpassState
from .lfo import parabolic_wave
from .limiter import LimiterState
from .looper import LooperState
from .mixer import MixerState
from .multiband import MultibandState
from .octave import OctaveState
from .phaser import PhaserState
from .pitch_tracker import PitchTrackerState
from .spectral_blur import SpectralBlurState
from .spectral_delay import SpectralDelayState
from .spectral_freeze import SpectralFreezeState
from .spectral_morph import SpectralMorphState
from .spectral_transform import SpectralTransformState
from .synth import EngineError
from .transient import TransientState
from .waveshaper import WaveshaperState


class ParameterRamp(BaseModel):
    at: int
    start: float
    target: float
    duration: int = Field(ge=0)

    def value(self, frame: int) -> float:
        if frame >= self.at + self.duration or self.duration == 0:
            return self.target
        return self.start + (self.target - self.start) * (
            (frame - self.at) / self.duration
        )

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class GrainState(BaseModel):
    samples: list[list[float]]
    index: int = 0
    gain: float

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class GranulatorState(BaseModel):
    history: list[list[float]] = Field(default_factory=list)
    history_start: int = 0
    phase: float = 0
    launch_counter: int = 0
    grains: list[GrainState] = Field(default_factory=list)
    frozen: bool = False
    frozen_history: list[list[float]] = Field(default_factory=list)
    frozen_start: int = 0

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class DelayState(BaseModel):
    history: list[list[float]]
    write: int = 0

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class DelayHead(BaseModel):
    delay_frames: float = 1.0
    gain: float = 0.0
    step: float = 0.0
    remaining: int = 0
    active: bool = False

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TapDelayState(DelayState):
    damping: HighpassState | None = None
    heads: list[DelayHead]
    current: int = 0


class ModulatedDelayState(DelayState):
    phase: float = 0


class ResonantDelayState(DelayState):
    tuning: HighpassState
    damping: HighpassState


class AlignmentState(DelayState):
    remaining: int = Field(ge=0)


class ControlDelayState(BaseModel):
    history: list[float]
    write: int = 0
    remaining: int = Field(default=0, ge=0)

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ReverbState(BaseModel):
    predelay: TapDelayState
    lines: list[list[float]]
    writes: list[int]
    damping: list[float]
    non_silent: int = Field(default=0, ge=0)

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ProcessorState(BaseModel):
    parameters: dict[str, ParameterRamp]
    bypass: ParameterRamp
    filter_states: list[filters.FilterState] = Field(default_factory=list)
    granulator: GranulatorState | None = None
    captured_buffer: CapturedBufferState | None = None
    click_reducer: ClickReducerState | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    looper: LooperState | None = Field(default=None, exclude_if=lambda v: v is None)
    spectral_freeze: SpectralFreezeState | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    spectral_blur: SpectralBlurState | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    spectral_delay: SpectralDelayState | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    spectral_denoiser: SpectralTransformState | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    spectral_morph: SpectralMorphState | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    tap_delay: TapDelayState | None = None
    modulated_delay: ModulatedDelayState | None = None
    resonant_delay: ResonantDelayState | None = None
    reverb: ReverbState | None = None
    waveshaper: WaveshaperState | None = None
    rectifier: list[list[float]] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    lofi: list[list[float]] | None = Field(default=None, exclude_if=lambda v: v is None)
    auto_pan_phase: float | None = Field(
        default=None, ge=0, lt=1, exclude_if=lambda v: v is None
    )
    peak_follower_limiter: list[list[float]] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    oversampled_gate: list[list[float]] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    oversampled_compressor: list[list[float]] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    sympathetic_strings: list[list[float]] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    hysteresis_distortion: list[list[float]] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    plate_reverb: tuple[int, list[float], list[list[float]]] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    frequency_shifter: FrequencyShifterState | None = None
    phaser: PhaserState | None = None
    highpass: HighpassState | None = None
    mixer: MixerState | None = None
    gate: GateState | None = None
    convolution: ConvolutionState | None = None
    bitcrusher: BitcrusherState | None = None
    octave: OctaveState | None = None
    limiter: LimiterState | None = None
    transient: TransientState | None = None
    multiband: MultibandState | None = None
    expansion_gain: float = Field(default=1.0, ge=0, le=1)
    follower_level: float = Field(default=0.0, ge=0)
    held_follower_level: float | None = Field(
        default=None, ge=0, exclude_if=lambda v: v is None
    )
    pitch_tracker: PitchTrackerState | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    route_delays: dict[str, ControlDelayState] = Field(default_factory=dict)
    base_delays: dict[str, ControlDelayState] = Field(default_factory=dict)
    alignment: dict[str, AlignmentState] = Field(default_factory=dict)
    control_delays: dict[str, ControlDelayState] = Field(default_factory=dict)
    freeze_target: bool = False
    reduction_db: float = 0.0
    ended_at: int | None = None

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class EffectSnapshot(BaseModel, frozen=True):
    definition: audio_effects.EffectGraph
    sample_rate: int
    frame: int
    processors: dict[str, ProcessorState]
    ended_inputs: dict[str, int]
    stopped_at: int | None
    tempo_map: TempoMap | None = None
    lfos: list[synth.LFOSource] = Field(default_factory=list)
    envelopes: list[synth.EnvelopeSource] = Field(default_factory=list)
    patches: list[synth.PatchState] = Field(default_factory=list)
    graphs: dict[str, patch.PatchState] = Field(default_factory=dict)
    audio_digests: dict[str, str] = Field(default_factory=dict)
    native_generator_state: str | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    generator_release_ordinal: int = Field(default=0, exclude_if=lambda v: v == 0)


class PreparedEffects(BaseModel, frozen=True):
    definition: audio_effects.EffectGraph
    authored_definition: audio_effects.EffectGraph | None = Field(
        default=None, exclude=True
    )
    native_graph: _native.PreparedEffectGraph = Field(exclude=True)
    sample_rate: int = Field(gt=0)
    order: list[str]
    layouts: dict[str, list[str]]
    latencies: dict[str, int]
    channels: list[str]
    latency_frames: int = Field(ge=0)
    tempo_map: TempoMap | None = None
    audio: dict[str, np.ndarray] = Field(default_factory=dict)
    audio_digests: dict[str, str] = Field(default_factory=dict)

    @cached_property
    def parameter_slots(self) -> dict[str, dict[str, int]]:
        return self.native_graph.parameter_slots()

    @cached_property
    def auto_pan_advances(self) -> dict[str, np.float32]:
        return {
            p.name: np.float32(p.phase_increment(self.sample_rate))
            for p in self.definition.processors
            if isinstance(p, audio_effects.AutoPan)
        }

    @cached_property
    def plate_reverb_settings(self) -> dict[str, tuple[float, ...]]:
        return {
            p.name: (
                float(p.predelay_seconds),
                p.input_gain,
                p.dry_gain,
                p.wet_gain,
                p.tone_hz,
                p.damping_hz,
                p.tail_density,
                p.decay,
                p.modulation_hz,
                float(p.modulation_seconds),
            )
            for p in self.definition.processors
            if isinstance(p, audio_effects.PlateReverb)
        }

    @cached_property
    def hysteresis_distortion_kernels(self) -> dict[str, _native.HysteresisKernel]:
        return {
            p.name: _native.HysteresisKernel(
                self.sample_rate, p.input_gain, p.depth, p.tone, p.stages
            )
            for p in self.definition.processors
            if isinstance(p, audio_effects.HysteresisDistortion)
        }

    @cached_property
    def sympathetic_strings_settings(self) -> dict[str, np.ndarray]:
        return {
            p.name: np.array(
                _native.prepare_sympathetic_strings(
                    self.sample_rate, p.count if p.wet else 0
                ),
                dtype=np.float32,
            )
            for p in self.definition.processors
            if isinstance(p, audio_effects.SympatheticStrings)
        }

    @cached_property
    def oversampled_compressor_settings(
        self,
    ) -> dict[
        str,
        tuple[np.float32, np.float32, np.float32, np.float32, np.float32, np.float32],
    ]:
        return {
            p.name: oversampled_compressor.settings(p, self.sample_rate)
            for p in self.definition.processors
            if isinstance(p, audio_effects.OversampledCompressor)
        }

    @cached_property
    def oversampled_gate_settings(
        self,
    ) -> dict[str, tuple[np.float32, np.float32, np.float32, np.float32, int]]:
        return {
            p.name: oversampled_gate.settings(p, self.sample_rate)
            for p in self.definition.processors
            if isinstance(p, audio_effects.OversampledGate)
        }

    @cached_property
    def peak_follower_limiter_poles(self) -> tuple[np.float32, np.float32, np.float32]:
        return peak_follower_limiter.coefficients(self.sample_rate)

    @cached_property
    def lofi_settings(self) -> dict[str, tuple[np.float32, np.float32]]:
        return {
            p.name: lofi.settings(p, self.sample_rate)
            for p in self.definition.processors
            if isinstance(p, audio_effects.Lofi)
        }

    @cached_property
    def multiband_coefficients(
        self,
    ) -> dict[str, list[tuple[float, float, float, float, float]]]:
        return {
            p.name: multiband.coefficients(p, self.sample_rate)
            for p in self.definition.processors
            if isinstance(p, audio_effects.MultibandCompressor)
        }

    @cached_property
    def dynamic_eq_bands(self) -> dict[str, processing.ResonantFilter]:
        return {
            p.name: dynamic_eq.band_definition(p)
            for p in self.definition.processors
            if isinstance(p, audio_effects.DynamicEQ)
        }

    @cached_property
    def pitch_settings(self) -> dict[str, pitch_tracker.PitchTrackerSettings]:
        return {
            p.name: pitch_tracker.prepare(
                self.sample_rate, p.minimum_hz, p.maximum_hz, p.minimum_confidence
            )
            for p in self.definition.processors
            if isinstance(p, audio_effects.PitchTracker)
        }

    @cached_property
    def convolutions(self) -> dict[str, convolution.PreparedConvolution]:
        return {
            p.name: convolution.prepare(p, self.definition, self.audio)
            for p in self.definition.processors
            if isinstance(p, audio_effects.Convolution)
        }

    model_config = ConfigDict(arbitrary_types_allowed=True)


class OfflineEffects:
    """Process one graph with exact frame actions and explicit input endings."""

    @cached_property
    def resonant_tunings(self) -> dict[str, tuple[int, float]]:
        return {
            p.name: resonant.tuning(
                p.frequency_hz, p.damping_hz, self.definition.sample_rate
            )
            for p in self.definition.definition.processors
            if isinstance(p, audio_effects.ResonantDelay)
        }

    def __init__(
        self,
        definition: PreparedEffects,
        backend: Literal["numpy", "native"] = "numpy",
    ) -> None:
        if backend not in ("numpy", "native"):
            raise EngineError(f"Unknown effect backend: {backend}")
        self.definition = definition
        self.backend = backend
        self.frame = 0
        self.ended_inputs: dict[str, int] = {}
        self.stopped_at: int | None = None
        self._generator_release_ordinal = 0
        self._main_input = next(
            i.name
            for i in definition.definition.inputs
            if isinstance(i.source, audio_effects.MainStream)
        )
        layouts = definition.layouts
        self._processors = {
            p.name: _initial_state(
                p,
                len(layouts[p.name]),
                self.definition.sample_rate,
                definition.convolutions.get(p.name),
            )
            for p in definition.definition.processors
        }
        for name, kernel in definition.hysteresis_distortion_kernels.items():
            self._processors[name].hysteresis_distortion = [
                [0.0] * kernel.state_width for _ in layouts[name]
            ]
        latencies = definition.latencies
        inputs = {i.name: i.channels for i in definition.definition.inputs}
        connections = {
            (c.processor, c.port): c.source for c in definition.definition.connections
        }
        self._followers = {
            b.name: b.processor
            for b in definition.definition.bindings
            if isinstance(b, FollowerBinding)
        }
        self._source_domains = {
            s.name: s for s in definition.definition.modulation.sources
        }
        parameters = {
            (p.target.name, p.target.parameter): p
            for p in definition.definition.modulation.parameters
        }
        target_routes: dict[modulation.Target, list[modulation.Route]] = {}
        for route in sorted(
            definition.definition.modulation.routes, key=lambda r: (r.source, r.name)
        ):
            target_routes.setdefault(route.target, []).append(route)
        self._node_controls: dict[
            str, list[tuple[modulation.Parameter, list[modulation.Route]]]
        ] = {}
        for parameter in parameters.values():
            routes = target_routes.get(parameter.target, [])
            self._node_controls.setdefault(parameter.target.name, []).append(
                (parameter, routes)
            )
        processor_ports: dict[str, dict[str, audio_effects.AudioSource]] = {}
        self.command_delays: dict[str, int] = {}
        for processor in definition.definition.processors:
            ports = {
                p: connections[(processor.name, p)]
                for p in audio_effects.processor_ports(processor)
            }
            processor_ports[processor.name] = ports
            delays = {
                p: 0
                if isinstance(s, audio_effects.InputSource)
                else latencies[s.processor]
                for p, s in ports.items()
            }
            arrival = latencies[processor.name] - audio_effects.processor_latency(
                processor, definition.sample_rate
            )
            if isinstance(
                processor, (audio_effects.CapturedBuffer, audio_effects.Looper)
            ):
                self.command_delays[processor.name] = arrival
            self._processors[processor.name].alignment = {
                p: AlignmentState(
                    history=[
                        [0.0]
                        * len(
                            inputs[s.input]
                            if isinstance(s, audio_effects.InputSource)
                            else layouts[s.processor]
                        )
                        for _ in range(arrival - delays[p])
                    ],
                    remaining=arrival - delays[p],
                )
                for p, s in ports.items()
                if delays[p] < arrival
            }
            state = self._processors[processor.name]
            if isinstance(
                processor, (audio_effects.ChannelMatrix, audio_effects.Convolution)
            ):
                continue
            commands = (
                [("freeze", 0.0)]
                if state.granulator is not None or state.spectral_freeze is not None
                else []
            )
            for name, value in (
                [(n, r.value(0)) for n, r in state.parameters.items()]
                + (
                    []
                    if isinstance(
                        processor,
                        (
                            audio_effects.Mixer,
                            audio_effects.Crossfader,
                            audio_effects.Follower,
                            audio_effects.PitchTracker,
                        ),
                    )
                    else [("bypass", 1.0)]
                )
                + commands
            ):
                index = (
                    2
                    if name == "bypass"
                    else definition.parameter_slots[processor.name][name]
                )
                modulated = (processor.name, name) in parameters
                frames = 0 if modulated else arrival
                if isinstance(processor, audio_effects.Waveshaper):
                    frames += 24 if name in {"drive", "bias"} else 48
                elif isinstance(processor, audio_effects.FrequencyShifter) and name in {
                    "mix",
                    "bypass",
                }:
                    frames += 512
                elif isinstance(
                    processor,
                    (
                        audio_effects.SpectralFreeze,
                        audio_effects.SpectralBlur,
                        audio_effects.SpectralDelay,
                        audio_effects.SpectralDenoiser,
                        audio_effects.SpectralMorph,
                    ),
                ) and name in {"mix", "bypass"}:
                    frames += audio_effects.SPECTRAL_FREEZE_WINDOW_FRAMES
                elif isinstance(processor, audio_effects.ClickReducer):
                    frames += 1
                elif isinstance(processor, audio_effects.Limiter):
                    frames += audio_effects.processor_latency(
                        processor, definition.sample_rate
                    )
                if modulated and arrival:
                    state.base_delays[str(index)] = ControlDelayState(
                        history=[value] * arrival
                    )
                if frames:
                    state.control_delays[str(index)] = ControlDelayState(
                        history=[value] * frames
                    )
            for route in definition.definition.modulation.routes:
                if route.target.name != processor.name:
                    continue
                delay = arrival - (
                    latencies[self._followers[route.source]]
                    if route.source in self._followers
                    else 0
                )
                if delay:
                    state.route_delays[route.name] = ControlDelayState(
                        history=[
                            0.0 if route.operation == modulation.Operation.add else 1.0
                        ]
                        * delay,
                        remaining=delay,
                    )
        processors = {p.name: p for p in definition.definition.processors}
        self._reference_nodes = [
            (processors[n], processor_ports[n]) for n in definition.order
        ]
        self.waveshaper_coefficients = np.asarray(waveshaper.halfband_coefficients())
        self.frequency_shifter_coefficients = np.asarray(
            frequency_shifter.coefficients()
        )
        self.generator_graph = effect_controls.generator_graph(
            self.definition.definition
        )
        self.controls: synth.ControlRenderer | None = None
        self.sources: dict[str, int] = {}
        self.contributions: dict[str, float] = {}
        self.modulated: dict[tuple[str, str], float] = {}
        self.delayed: dict[tuple[str, str], float] = {}
        self.native_runtime: _native.EffectRuntime | None = None
        self._native_state_changed = False
        self._plate_reverbs: dict[str, _native.PlateReverb] = {}
        self._held_right: dict[str, np.float32] = {}
        if backend == "native":
            self.native_runtime = _native.EffectRuntime(
                *native_live_graph(definition),
                definition.sample_rate,
                maximum_block_frames=definition.definition.maximum_block_frames,
            )
            configure_native_generators(self.native_runtime, definition)
            self._native_state_changed = bool(definition.plate_reverb_settings)
        else:
            self.controls, self.sources = self._reference_generators()
            self._plate_reverbs = {
                n: _native.PlateReverb(definition.sample_rate, p)
                for n, p in definition.plate_reverb_settings.items()
            }

    def advance(
        self,
        inputs: dict[str, np.ndarray],
        actions: list[audio_effects.EffectAction],
        start: int,
        end: int,
    ) -> np.ndarray:
        """Process `[start, end)`; every input covers that exact frame interval."""
        if start != self.frame or end < start:
            raise EngineError("Effect advance must be contiguous")
        frames = end - start
        graph = self.definition.definition
        if frames > graph.maximum_block_frames:
            raise EngineError("Effect block exceeds its prepared maximum")
        expected = {i.name: len(i.channels) for i in graph.inputs}
        if inputs.keys() != expected.keys():
            raise EngineError("Effect inputs do not match the prepared graph")
        source_audio: dict[str, np.ndarray] = {}
        for name, channels in expected.items():
            value = np.asarray(inputs[name], dtype=np.float64)
            if value.shape != (frames, channels) or not np.all(np.isfinite(value)):
                raise EngineError(f"Invalid effect input {name}")
            source_audio[name] = value
        if frames == 0:
            if actions:
                raise EngineError("Zero-frame effect calls cannot contain actions")
            return np.zeros((0, len(self.definition.channels)))
        if any(a.tick < start or a.tick >= end for a in actions):
            raise EngineError("Effect action is outside the render interval")
        if any(
            (b.tick, b.ordinal) <= (a.tick, a.ordinal)
            for a, b in zip(actions, actions[1:], strict=False)
        ):
            raise EngineError("Effect actions must be strictly ordered")
        try:
            if self.native_runtime is not None:
                self._native_state_changed = True
                output, stopped_at = self.native_runtime.render_block(
                    start,
                    list(source_audio.values()),
                    self.definition.native_graph,
                    [a.model_dump_json() for a in actions],
                    self.drained,
                )
                for action in actions:
                    self._apply(action)
                if self.stopped_at is None:
                    self.stopped_at = stopped_at
            else:
                action_index = 0
                output = np.zeros((frames, len(self.definition.channels)))
                for i in range(frames):
                    frame = start + i
                    while (
                        action_index < len(actions)
                        and actions[action_index].tick == frame
                    ):
                        self._apply(actions[action_index])
                        action_index += 1
                    if self.stopped_at is not None:
                        for action in actions[action_index:]:
                            self._apply(action)
                        break
                    self._modulate(frame)
                    audio, ended = self._process_frame(source_audio, i, frame)
                    if ended:
                        self.stopped_at = frame
                    else:
                        output[i] = audio
        except (ValueError, FloatingPointError) as error:
            self.stopped_at = start
            raise EngineError(
                f"Effect processing failed in block at frame {start}"
            ) from error
        if not np.all(np.isfinite(output)):
            self.stopped_at = start
            output.fill(0)
            raise EngineError(f"Non-finite effect output in block at frame {start}")
        self.frame = end
        return output

    def snapshot(self) -> EffectSnapshot:
        controls = self.controls
        processors = self.processors
        if self._plate_reverbs:
            processors = processors | {
                n: processors[n].model_copy(update={"plate_reverb": p.export_state()})
                for n, p in self._plate_reverbs.items()
            }
        return EffectSnapshot(
            definition=self.definition.definition,
            sample_rate=self.definition.sample_rate,
            frame=self.frame,
            processors=processors,
            ended_inputs=self.ended_inputs,
            stopped_at=self.stopped_at,
            tempo_map=self.definition.tempo_map,
            lfos=controls.lfos if controls is not None else [],
            envelopes=controls.envelopes if controls is not None else [],
            patches=controls.patches if controls is not None else [],
            graphs=controls.graphs if controls is not None else {},
            audio_digests=self.definition.audio_digests,
            native_generator_state=self.native_runtime.export_generator_state()
            if self.native_runtime is not None
            else None,
            generator_release_ordinal=self._generator_release_ordinal,
        ).model_copy(deep=True)

    def restore(self, snapshot: EffectSnapshot) -> None:
        if (
            snapshot.definition != self.definition.definition
            or snapshot.sample_rate != self.definition.sample_rate
            or snapshot.tempo_map != self.definition.tempo_map
            or snapshot.audio_digests != self.definition.audio_digests
        ):
            raise EngineError("Snapshot belongs to different prepared effects")
        layouts = self.definition.layouts
        for processor in self.definition.definition.processors:
            if isinstance(processor, audio_effects.HysteresisDistortion):
                memory = snapshot.processors[processor.name].hysteresis_distortion
                width = self.definition.hysteresis_distortion_kernels[
                    processor.name
                ].state_width
                if (
                    memory is None
                    or len(memory) != len(layouts[processor.name])
                    or any(len(row) != width for row in memory)
                ):
                    raise EngineError("Invalid hysteresis distortion snapshot")
            if isinstance(processor, audio_effects.Rectifier):
                memory = snapshot.processors[processor.name].rectifier
                if (
                    memory is None
                    or len(memory) != len(layouts[processor.name])
                    or any(len(row) != rectifier.STATE_WIDTH for row in memory)
                ):
                    raise EngineError("Invalid rectifier snapshot")
            if isinstance(processor, audio_effects.SympatheticStrings):
                memory = snapshot.processors[processor.name].sympathetic_strings
                if (
                    memory is None
                    or len(memory)
                    != len(self.definition.sympathetic_strings_settings[processor.name])
                    or any(
                        len(row) != sympathetic_strings.STATE_WIDTH for row in memory
                    )
                ):
                    raise EngineError("Invalid sympathetic strings snapshot")
            if isinstance(processor, audio_effects.OversampledCompressor):
                memory = snapshot.processors[processor.name].oversampled_compressor
                if (
                    memory is None
                    or len(memory) != len(layouts[processor.name])
                    or any(
                        len(row) != oversampled_compressor.STATE_WIDTH for row in memory
                    )
                ):
                    raise EngineError("Invalid oversampled compressor snapshot")
            if isinstance(processor, audio_effects.OversampledGate):
                memory = snapshot.processors[processor.name].oversampled_gate
                if (
                    memory is None
                    or len(memory) != len(layouts[processor.name])
                    or any(
                        len(row) != oversampled_gate.STATE_WIDTH
                        or row[-2] not in (0, 1)
                        or not (row[-1].is_integer() and 0 <= row[-1] < 2**31)
                        for row in memory
                    )
                ):
                    raise EngineError("Invalid oversampled gate snapshot")
            if isinstance(processor, audio_effects.PeakFollowerLimiter):
                memory = snapshot.processors[processor.name].peak_follower_limiter
                if (
                    memory is None
                    or len(memory) != len(layouts[processor.name])
                    or any(
                        len(row) != peak_follower_limiter.STATE_WIDTH for row in memory
                    )
                ):
                    raise EngineError("Invalid peak follower limiter snapshot")
            if isinstance(processor, audio_effects.AutoPan):
                phase = snapshot.processors[processor.name].auto_pan_phase
                if phase is None or not 0 <= np.float32(phase) < 1:
                    raise EngineError("Invalid auto-pan snapshot")
            if isinstance(processor, audio_effects.Lofi):
                memory = snapshot.processors[processor.name].lofi
                if (
                    memory is None
                    or len(memory) != len(layouts[processor.name])
                    or any(
                        len(row) != lofi.STATE_WIDTH or not 0 <= row[-1] < 1
                        for row in memory
                    )
                ):
                    raise EngineError("Invalid LoFi snapshot")
            if isinstance(processor, audio_effects.Equalizer):
                memory = snapshot.processors[processor.name].filter_states
                channels = len(layouts[processor.name])
                if len(memory) != len(processor.bands) or any(
                    len(b.integrators) != channels
                    or any(
                        len(row) != 2 or not all(map(isfinite, row))
                        for row in b.integrators
                    )
                    for b in memory
                ):
                    raise EngineError("Invalid equalizer snapshot")
                continue
            if isinstance(processor, audio_effects.DynamicEQ):
                state = snapshot.processors[processor.name]
                dynamic_eq.validate_state(
                    state.filter_states,
                    state.reduction_db,
                    len(layouts[processor.name]),
                )
                continue
            if isinstance(processor, audio_effects.MultibandCompressor):
                state = snapshot.processors[processor.name].multiband
                if state is None:
                    raise EngineError("Missing multiband snapshot")
                multiband.validate_state(state, len(layouts[processor.name]))
                continue
            if isinstance(processor, audio_effects.CapturedBuffer):
                state = snapshot.processors[processor.name].captured_buffer
                if state is None:
                    raise EngineError("Missing captured buffer snapshot")
                captured_buffer.validate_state(
                    state,
                    captured_buffer.window_frames(
                        processor.window_seconds, self.definition.sample_rate
                    ),
                    len(layouts[processor.name]),
                    processor.mode,
                    processor.maximum_pending_actions,
                    snapshot.frame,
                )
                continue
            if isinstance(processor, audio_effects.Looper):
                state = snapshot.processors[processor.name].looper
                if state is None:
                    raise EngineError("Missing looper snapshot")
                looper.validate_state(
                    state,
                    looper.recording_frames(
                        processor.maximum_recording_seconds, self.definition.sample_rate
                    ),
                    len(layouts[processor.name]),
                    processor.maximum_pending_actions,
                    snapshot.frame,
                )
                continue
            if isinstance(processor, audio_effects.SpectralFreeze):
                state = snapshot.processors[processor.name].spectral_freeze
                if state is None:
                    raise EngineError("Missing spectral freeze snapshot")
                spectral_freeze.validate_state(
                    state, len(layouts[processor.name]), snapshot.frame
                )
                continue
            if isinstance(processor, audio_effects.SpectralBlur):
                state = snapshot.processors[processor.name].spectral_blur
                if state is None:
                    raise EngineError("Missing spectral blur snapshot")
                spectral_blur.validate_state(
                    state,
                    len(layouts[processor.name]),
                    snapshot.frame,
                    processor.time_hops,
                )
                continue
            if isinstance(processor, audio_effects.TransientShaper):
                state = snapshot.processors[processor.name].transient
                if state is None:
                    raise EngineError("Missing transient shaper snapshot")
                TransientState.model_validate(state.model_dump())
                continue
            if isinstance(processor, audio_effects.Limiter):
                state = snapshot.processors[processor.name].limiter
                if state is None:
                    raise EngineError("Missing limiter snapshot")
                limiter.validate_state(
                    state,
                    audio_effects.processor_latency(
                        processor, self.definition.sample_rate
                    ),
                    len(layouts[processor.name]),
                )
                continue
            if isinstance(processor, audio_effects.OctaveDivider):
                state = snapshot.processors[processor.name].octave
                if state is None:
                    raise EngineError("Missing octave divider snapshot")
                octave.validate_state(state, len(layouts[processor.name]))
                continue
            if isinstance(processor, audio_effects.SpectralDelay):
                state = snapshot.processors[processor.name].spectral_delay
                if state is None:
                    raise EngineError("Missing spectral delay snapshot")
                spectral_delay.validate_state(
                    state, len(layouts[processor.name]), snapshot.frame, processor.bands
                )
                continue
            if isinstance(processor, audio_effects.SpectralMorph):
                state = snapshot.processors[processor.name].spectral_morph
                if state is None:
                    raise EngineError("Missing spectral morph snapshot")
                spectral_morph.validate_state(
                    state, len(layouts[processor.name]), snapshot.frame
                )
                continue
            if isinstance(processor, audio_effects.ClickReducer):
                memory = snapshot.processors[processor.name].click_reducer
                channels = len(layouts[processor.name])
                if (
                    memory is None
                    or len(memory.previous) != channels
                    or len(memory.center) != channels
                ):
                    raise EngineError("Invalid click reducer snapshot")
                continue
            if isinstance(processor, audio_effects.PitchTracker):
                memory = snapshot.processors[processor.name].pitch_tracker
                settings = self.definition.pitch_settings[processor.name]
                if (
                    memory is None
                    or len(memory.history) != pitch_tracker.WINDOW
                    or memory.samples_in_group >= settings.group
                ):
                    raise EngineError("Invalid pitch tracker snapshot")
                continue
            if isinstance(processor, audio_effects.SpectralDenoiser):
                memory = snapshot.processors[processor.name].spectral_denoiser
                if memory is None:
                    raise EngineError("Missing spectral denoiser snapshot")
                spectral_transform.validate_state(
                    memory, len(layouts[processor.name]), snapshot.frame
                )
                continue
            if isinstance(processor, audio_effects.Bitcrusher):
                state = snapshot.processors[processor.name].bitcrusher
                if (
                    state is None
                    or type(state.remaining) is not int
                    or len(state.held) != len(layouts[processor.name])
                    or not 0 <= state.remaining <= 65535
                    or any(not isfinite(v) or abs(v) > 1 for v in state.held)
                ):
                    raise EngineError("Invalid bitcrusher snapshot")
                continue
            if isinstance(processor, audio_effects.Convolution):
                state = snapshot.processors[processor.name].convolution
                if state is None:
                    raise EngineError("Missing convolution snapshot")
                convolution.validate_state(
                    state, self.definition.convolutions[processor.name]
                )
                continue
            if isinstance(processor, audio_effects.ResonantDelay):
                state = snapshot.processors[processor.name].resonant_delay
                frames, _ = self.resonant_tunings[processor.name]
                channels = len(layouts[processor.name])
                if (
                    state is None
                    or len(state.history) != frames
                    or not 0 <= state.write < frames
                    or any(
                        len(r) != channels or not all(isfinite(v) for v in r)
                        for r in state.history
                    )
                    or any(
                        len(f.memory) != channels
                        or not all(isfinite(v) for v in f.memory)
                        for f in (state.tuning, state.damping)
                    )
                ):
                    raise EngineError("Invalid resonant delay snapshot")
                continue
            if not isinstance(
                processor, (audio_effects.TapDelay, audio_effects.MatrixDelay)
            ):
                continue
            state = snapshot.processors[processor.name].tap_delay
            if state is None or (state.damping is not None) != (
                processor.damping_hz is not None
            ):
                raise EngineError("Tap damping preparation differs from snapshot")
            if state.damping is not None and (
                len(state.damping.memory) != len(layouts[processor.name])
                or not all(isfinite(v) for v in state.damping.memory)
            ):
                raise EngineError("Invalid tap damping memory")
        snapshot = snapshot.model_copy(deep=True)
        if self.native_runtime is not None:
            ramps: list[tuple[int, int, float, float, int, int]] = []
            for node, name in enumerate(self.definition.order):
                state = snapshot.processors[name]
                slots = self.definition.parameter_slots.get(name, {})
                parameters = [
                    (slots[parameter], ramp)
                    for parameter, ramp in state.parameters.items()
                ]
                parameters.append((2, state.bypass))
                if state.granulator is not None or state.spectral_freeze is not None:
                    frozen = float(state.freeze_target)
                    ramps.append((node, 9, frozen, frozen, 0, 0))
                for index, ramp in parameters:
                    remaining = max(0, ramp.at + ramp.duration - snapshot.frame)
                    ramps.append(
                        (node, index, ramp.start, ramp.target, ramp.duration, remaining)
                    )
            self.native_runtime.import_state(
                [snapshot.processors[n].model_dump() for n in self.definition.order],
                snapshot.frame,
                ramps,
                [
                    snapshot.ended_inputs.get(i.name)
                    for i in self.definition.definition.inputs
                ],
                snapshot.stopped_at,
                snapshot.native_generator_state,
            )
        else:
            plates = {}
            for name, parameters in self.definition.plate_reverb_settings.items():
                memory = snapshot.processors[name].plate_reverb
                if memory is None:
                    raise EngineError("Missing plate reverb snapshot")
                plate = _native.PlateReverb(self.definition.sample_rate, parameters)
                plate.import_state(memory)
                plates[name] = plate
            controls, sources = self._reference_generators()
            if snapshot.native_generator_state is not None:
                self._replay_reference(controls, sources, snapshot)
            else:
                controls.lfos = snapshot.lfos
                controls.envelopes = snapshot.envelopes
                controls.patches = snapshot.patches
                controls.graphs = snapshot.graphs
            self.controls, self.sources = controls, sources
            self._plate_reverbs = plates
        self.frame = snapshot.frame
        self._processors = snapshot.processors
        self._native_state_changed = False
        self.ended_inputs = snapshot.ended_inputs
        self.stopped_at = snapshot.stopped_at
        self._generator_release_ordinal = snapshot.generator_release_ordinal
        self.modulated = {}
        self.delayed = {}

    @property
    def drained(self) -> bool:
        return self.stopped_at is not None

    @property
    def processors(self) -> dict[str, ProcessorState]:
        if self.native_runtime is not None and self._native_state_changed:
            self._processors = {
                n: ProcessorState.model_validate(self._processors[n].model_dump() | s)
                for n, s in zip(
                    self.definition.order,
                    self.native_runtime.export_state(),
                    strict=True,
                )
            }
            self._native_state_changed = False
        return self._processors

    def _reference_generators(self) -> tuple[synth.ControlRenderer, dict[str, int]]:
        controls = synth.ControlRenderer(
            self.definition.sample_rate,
            {},
            [self.generator_graph],
            tempo_map=self.definition.tempo_map,
        )
        sources = controls.sources(
            self.generator_graph,
            instrument_trace.VoiceStart(
                tick=0,
                ordinal=0,
                voice_id="effects",
                part="effects",
                trigger_id=None,
                template="effects",
                key=None,
            ),
        )
        return controls, sources

    def _replay_reference(
        self,
        controls: synth.ControlRenderer,
        sources: dict[str, int],
        snapshot: EffectSnapshot,
    ) -> None:
        # Generator observations depend on the clock and main-input release.
        # Processor state is restored separately, without replaying audio.
        end = snapshot.frame if snapshot.stopped_at is None else snapshot.stopped_at
        release = snapshot.ended_inputs.get(self._main_input)
        for frame in range(end):
            if frame == release:
                self._release_generators(
                    controls, sources, frame, snapshot.generator_release_ordinal
                )
            controls.values(self.generator_graph, sources, frame, 1)
        if release is not None and release >= end:
            self._release_generators(
                controls, sources, release, snapshot.generator_release_ordinal
            )

    def _release_generators(
        self,
        controls: synth.ControlRenderer,
        sources: dict[str, int],
        frame: int,
        ordinal: int,
    ) -> None:
        controls.release(
            self.generator_graph,
            sources,
            instrument_trace.VoiceRetirement(
                tick=frame,
                ordinal=ordinal,
                voice_id="effects",
                cause=instrument_trace.RetirementCause.logical_release,
                action="release",
            ),
            Fraction(frame, self.definition.sample_rate),
        )

    def _apply(self, action: audio_effects.EffectAction) -> None:
        graph = self.definition.definition
        if self.native_runtime is None:
            self.definition.native_graph.validate_actions([action.model_dump_json()])
        if isinstance(action, audio_effects.InputEndAction):
            if action.input in self.ended_inputs:
                raise ValueError(f"Effect input {action.input} already ended")
            self.ended_inputs[action.input] = action.tick
            if action.input == self._main_input:
                self._generator_release_ordinal = action.ordinal + 1
                if self.controls is not None:
                    self._release_generators(
                        self.controls,
                        self.sources,
                        action.tick,
                        self._generator_release_ordinal,
                    )
        elif isinstance(action, audio_effects.StopAction):
            self.stopped_at = action.tick
        elif isinstance(
            action, (audio_effects.CaptureAction, audio_effects.CaptureReleaseAction)
        ):
            if self.native_runtime is not None:
                return
            release = isinstance(action, audio_effects.CaptureReleaseAction)
            if self.stopped_at is not None:
                if release:
                    return
                raise ValueError("Capture requires live input")
            processor = _processor(graph, action.processor)
            state = self._processors[action.processor]
            if isinstance(
                processor, (audio_effects.Follower, audio_effects.PitchTracker)
            ):
                state.parameters["hold_command"] = ParameterRamp(
                    at=action.tick,
                    start=2.0 if release else 1.0,
                    target=0.0,
                    duration=1,
                )
                return
            assert isinstance(processor, audio_effects.CapturedBuffer)
            assert state.captured_buffer is not None
            captured_buffer.enqueue(
                state.captured_buffer,
                action.tick + self.command_delays[action.processor],
                release,
                processor.maximum_pending_actions,
            )
        elif isinstance(action, audio_effects.LooperAction):
            if self.native_runtime is not None:
                return
            if self.stopped_at is not None:
                if action.command == audio_effects.LooperCommand.stop:
                    return
                raise ValueError("Looper requires a running graph")
            state = self._processors[action.processor].looper
            assert state is not None
            processor = _processor(graph, action.processor)
            assert isinstance(processor, audio_effects.Looper)
            state.enqueue(
                action.tick + self.command_delays[action.processor],
                action.command,
                processor.maximum_pending_actions,
            )
        elif isinstance(action, audio_effects.ParameterAction):
            state = self._processors[action.processor]
            current = state.parameters[action.parameter]
            state.parameters[action.parameter] = ParameterRamp(
                at=action.tick,
                start=current.value(action.tick),
                target=action.value,
                duration=action.duration_frames,
            )
        elif isinstance(action, audio_effects.BypassAction):
            state = self._processors[action.processor]
            processor = _processor(graph, action.processor)
            assert not isinstance(
                processor,
                (
                    audio_effects.ChannelMatrix,
                    audio_effects.Convolution,
                    audio_effects.Mixer,
                    audio_effects.Crossfader,
                    audio_effects.Follower,
                    audio_effects.PitchTracker,
                ),
            )
            assert not isinstance(processor, audio_effects.MultibandCompressor)
            state.bypass = ParameterRamp(
                at=action.tick,
                start=state.bypass.value(action.tick),
                target=0.0 if action.bypassed else 1.0,
                duration=processor.bypass_fade_frames,
            )
        elif isinstance(action, audio_effects.FreezeAction):
            state = self._processors[action.processor]
            if state.granulator is None and state.spectral_freeze is None:
                raise ValueError("Freeze requires a granulator or spectral freeze")
            state.freeze_target = action.frozen
        else:
            raise ValueError("Unknown effect action")

    def _modulate(self, frame: int) -> None:
        self.modulated.clear()
        if not self.generator_graph.bindings:
            return
        assert self.controls is not None
        values = self.controls.values(
            self.generator_graph,
            self.sources,
            frame,
            1,
        )
        self.contributions = {n[0]: float(v[0]) for n, v in values.items()}

    def _value(
        self, processor: audio_effects.Processor, name: str, frame: int
    ) -> float:
        target = (processor.name, name)
        value = self.delayed.get(target, self.modulated.get(target))
        if value is not None:
            return value
        return self.processors[processor.name].parameters[name].value(frame)

    def _process_frame(
        self, input_audio: dict[str, np.ndarray], index: int, frame: int
    ) -> tuple[np.ndarray, bool]:
        graph = self.definition.definition
        self.delayed.clear()
        audio: dict[str, np.ndarray] = {}
        ended: dict[str, bool] = {}
        for input in graph.inputs:
            audio[input.name] = (
                np.zeros(len(input.channels))
                if input.name in self.ended_inputs
                else input_audio[input.name][index]
            )
            ended[input.name] = input.name in self.ended_inputs
        processor_audio: dict[str, np.ndarray] = {}
        processor_ended: dict[str, bool] = {}
        for processor, connections in self._reference_nodes:
            name = processor.name
            controls_ended = self._resolve_node_controls(
                processor, processor_audio, processor_ended, frame
            )
            ports = {}
            port_ended = {}
            for port, source in connections.items():
                if isinstance(source, audio_effects.InputSource):
                    ports[port] = audio[source.input]
                    port_ended[port] = ended[source.input]
                else:
                    ports[port] = processor_audio[source.processor]
                    port_ended[port] = processor_ended[source.processor]
                if (delay := self.processors[name].alignment.get(port)) is not None:
                    value = ports[port]
                    ports[port] = np.asarray(delay.history[delay.write])
                    delay.history[delay.write] = value.tolist()
                    delay.write = (delay.write + 1) % len(delay.history)
                    incoming_ended = port_ended[port]
                    port_ended[port] = incoming_ended and delay.remaining == 0
                    if incoming_ended:
                        delay.remaining = max(0, delay.remaining - 1)
                    else:
                        delay.remaining = len(delay.history)
            if not controls_ended and not isinstance(
                processor,
                (
                    audio_effects.CapturedBuffer,
                    audio_effects.ClickReducer,
                    audio_effects.Looper,
                    audio_effects.SpectralFreeze,
                    audio_effects.SpectralBlur,
                    audio_effects.SpectralDelay,
                    audio_effects.SpectralDenoiser,
                    audio_effects.SpectralMorph,
                ),
            ):
                port_ended = {p: False for p in port_ended}
            processor_audio[name], processor_ended[name] = self._processor_frame(
                processor, ports, port_ended, frame, callback_start=index == 0
            )
        if isinstance(graph.output, audio_effects.InputSource):
            return audio[graph.output.input], ended[graph.output.input]
        return (
            processor_audio[graph.output.processor],
            processor_ended[graph.output.processor],
        )

    def _resolve_node_controls(
        self,
        processor: audio_effects.Processor,
        audio: dict[str, np.ndarray],
        ended: dict[str, bool],
        frame: int,
    ) -> bool:
        state = self.processors[processor.name]
        controls_ended = True
        for parameter, routes in self._node_controls.get(processor.name, ()):
            terms = []
            for route in routes:
                route_ended = True
                origin = self._followers.get(route.source)
                if origin is not None:
                    value = float(audio[origin][0])
                    source = self._source_domains[route.source]
                    if not source.minimum <= value <= source.maximum:
                        raise ValueError("Follower source value is outside its domain")
                    amount = modulation.map_value(route, value)
                    route_ended = ended[origin]
                else:
                    amount = self.contributions[route.name]
                if (delay := state.route_delays.get(route.name)) is not None:
                    amount = _control_delay(amount, delay)
                    if origin is not None:
                        aligned_end = route_ended and delay.remaining == 0
                        delay.remaining = (
                            max(0, delay.remaining - 1)
                            if route_ended
                            else len(delay.history)
                        )
                        route_ended = aligned_end
                controls_ended &= route_ended
                terms.append((route.operation, amount))
            name = parameter.target.parameter
            base = state.parameters[name].value(frame)
            if (
                delay := state.base_delays.get(
                    str(self.definition.parameter_slots[processor.name][name])
                )
            ) is not None:
                base = _control_delay(base, delay)
            value = (
                base + fsum(v for o, v in terms if o == modulation.Operation.add)
            ) * prod(v for o, v in terms if o == modulation.Operation.multiply)
            if not parameter.minimum <= value <= parameter.maximum:
                raise ValueError("Modulated effect parameter is outside its domain")
            self.modulated[(processor.name, name)] = value
        if not state.control_delays:
            return controls_ended
        parameters = [*state.parameters, "bypass"]
        if state.granulator is not None or state.spectral_freeze is not None:
            parameters.append("freeze")
        for name in parameters:
            index = (
                2
                if name == "bypass"
                else self.definition.parameter_slots[processor.name][name]
            )
            if (delay := state.control_delays.get(str(index))) is not None:
                value = (
                    state.bypass.value(frame)
                    if name == "bypass"
                    else float(state.freeze_target)
                    if name == "freeze"
                    else self._value(processor, name, frame)
                )
                self.delayed[(processor.name, name)] = _control_delay(value, delay)
        return controls_ended

    def _processor_frame(
        self,
        processor: audio_effects.Processor,
        ports: dict[str, np.ndarray],
        ended: dict[str, bool],
        frame: int,
        *,
        callback_start: bool,
    ) -> tuple[np.ndarray, bool]:
        state = self.processors[processor.name]
        if isinstance(processor, audio_effects.DynamicEQ):
            dry = ports["input"]
            values = {n: self._value(processor, n, frame) for n in state.parameters}
            wet, state.filter_states, state.reduction_db, drained = dynamic_eq.process(
                processor,
                self.definition.dynamic_eq_bands[processor.name],
                state.filter_states,
                state.reduction_db,
                dry,
                values,
                self.definition.sample_rate,
                ended["input"],
            )
            mix = values["mix"] * self.delayed.get(
                (processor.name, "bypass"), state.bypass.value(frame)
            )
            return _mix(dry, wet, mix), drained
        if isinstance(processor, audio_effects.MultibandCompressor):
            assert state.multiband is not None
            values = [
                [
                    self._value(processor, f"{b}-{p}", frame)
                    for p in audio_effects.CompressorBand.model_fields
                ]
                for b in ("low", "mid", "high")
            ]
            return multiband.process(
                state.multiband,
                ports["input"],
                values,
                self.definition.multiband_coefficients[processor.name],
                processor,
                self.definition.sample_rate,
                ended["input"],
            )
        if isinstance(processor, audio_effects.TransientShaper):
            assert state.transient is not None
            dry = ports["input"]
            wet, drained = transient.process(
                state.transient,
                dry,
                self._value(processor, "attack_gain_db", frame),
                self._value(processor, "sustain_gain_db", frame),
                self.definition.sample_rate,
                ended["input"],
            )
            mix = self._value(processor, "mix", frame) * self.delayed.get(
                (processor.name, "bypass"), state.bypass.value(frame)
            )
            return _mix(dry, wet, mix), drained
        if isinstance(processor, audio_effects.Limiter):
            assert state.limiter is not None
            dry, wet, drained = limiter.process(
                state.limiter,
                ports["input"],
                self._value(processor, "ceiling_db", frame),
                self._value(processor, "release_seconds", frame),
                self.definition.sample_rate,
                ended["input"],
            )
            mix = self._value(processor, "mix", frame) * self.delayed.get(
                (processor.name, "bypass"), state.bypass.value(frame)
            )
            return _mix(dry, wet, mix), drained
        if isinstance(processor, audio_effects.OctaveDivider):
            assert state.octave is not None
            dry = ports["input"]
            wet, drained = octave.process(
                state.octave,
                dry,
                self._value(processor, "threshold", frame),
                self._value(processor, "attack_seconds", frame),
                self._value(processor, "release_seconds", frame),
                self.definition.sample_rate,
                processor.state_floor,
                processor.tail_threshold,
                ended["input"],
            )
            mix = self._value(processor, "mix", frame) * self.delayed.get(
                (processor.name, "bypass"), state.bypass.value(frame)
            )
            return _mix(dry, wet, mix), drained
        if isinstance(processor, audio_effects.Bitcrusher):
            assert state.bitcrusher is not None
            dry = ports["input"]
            wet, drained = bitcrusher.process(
                state.bitcrusher,
                dry,
                self._value(processor, "bits", frame),
                self._value(processor, "hold_frames", frame),
                ended["input"],
            )
            mix = self._value(processor, "mix", frame) * self.delayed.get(
                (processor.name, "bypass"), state.bypass.value(frame)
            )
            return _mix(dry, wet, mix), drained
        if isinstance(processor, audio_effects.Convolution):
            assert state.convolution is not None
            return convolution.process(
                state.convolution,
                self.definition.convolutions[processor.name],
                ports["input"],
                ended["input"],
            )
        if isinstance(processor, (audio_effects.Follower, audio_effects.PitchTracker)):
            drained = ended["input"]
            if isinstance(processor, audio_effects.Follower):
                state.follower_level = follower.process(
                    state.follower_level,
                    ports["input"],
                    self._value(processor, "attack_seconds", frame),
                    self._value(processor, "release_seconds", frame),
                    self.definition.sample_rate,
                    processor.state_floor,
                )
                drained &= state.follower_level < processor.tail_threshold
                if drained:
                    state.follower_level = 0.0
                level = state.follower_level
            else:
                assert state.pitch_tracker is not None
                level = pitch_tracker.process(
                    state.pitch_tracker,
                    float(ports["input"][0]),
                    self.definition.pitch_settings[processor.name],
                    drained,
                )
            if processor.sample_and_hold:
                match self._value(processor, "hold_command", frame):
                    case 1.0:
                        state.held_follower_level = level
                    case 2.0:
                        state.held_follower_level = None
                if state.held_follower_level is not None:
                    return np.array([state.held_follower_level]), drained
            return np.array([level]), drained
        if isinstance(processor, audio_effects.ChannelMatrix):
            return routing.process(processor.coefficients, ports["input"]), ended[
                "input"
            ]
        if isinstance(processor, audio_effects.Mixer):
            assert state.mixer is not None
            values = [
                [
                    self._value(processor, f"{i.name}-{p}", frame)
                    for p in ("gain_db", "muted", "solo")
                ]
                for i in processor.inputs
            ]
            return mixer.process(
                state.mixer,
                [ports[i.name] for i in processor.inputs],
                values,
                processor.switch_fade_frames,
            ), all(ended.values())
        if isinstance(processor, audio_effects.Crossfader):
            return routing.crossfade(
                ports["first"],
                ports["second"],
                self._value(processor, "position", frame),
                processor.law == "equal_power",
            ), all(ended.values())
        authored_mix = self._value(processor, "mix", frame)
        mix = authored_mix * self.delayed.get(
            (processor.name, "bypass"), state.bypass.value(frame)
        )
        if isinstance(processor, audio_effects.CapturedBuffer):
            assert state.captured_buffer is not None
            dry = ports["input"]
            wet, drained = captured_buffer.process(
                state.captured_buffer,
                dry,
                self._value(processor, "position", frame)
                if processor.mode == "scrub"
                else 0,
                processor.mode,
                frame,
                ended["input"],
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.Looper):
            assert state.looper is not None
            dry = ports["input"]
            wet, drained = state.looper.process(dry, frame, input_ended=ended["input"])
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.SpectralFreeze):
            assert state.spectral_freeze is not None
            target = bool(
                self.delayed.get((processor.name, "freeze"), float(state.freeze_target))
            )
            dry, wet, drained = spectral_freeze.process(
                state.spectral_freeze,
                ports["input"],
                frame,
                target,
                ended["input"],
                processor.octave_up,
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.SpectralBlur):
            assert state.spectral_blur is not None
            dry, wet, drained = spectral_blur.process(
                state.spectral_blur,
                ports["input"],
                frame,
                processor.frequency_radius_bins,
                ended["input"],
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.SpectralDelay):
            assert state.spectral_delay is not None
            dry, wet, drained = spectral_delay.process(
                state.spectral_delay,
                ports["input"],
                frame,
                processor.bands,
                ended["input"],
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.SpectralMorph):
            assert state.spectral_morph is not None
            dry, wet, drained = spectral_morph.process(
                state.spectral_morph,
                ports["carrier"],
                ports["modulator"],
                frame,
                self._value(processor, "morph", frame),
                ended["carrier"],
                ended["modulator"],
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.ClickReducer):
            assert state.click_reducer is not None
            dry, wet, drained = click_reducer.process(
                state.click_reducer, ports["input"], processor.threshold, ended["input"]
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.SpectralDenoiser):
            assert state.spectral_denoiser is not None
            dry, wet, drained = spectral_denoiser.process(
                state.spectral_denoiser,
                ports["input"],
                frame,
                processor.noise_magnitude,
                processor.minimum_gain,
                ended["input"],
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, (audio_effects.Gate, audio_effects.Expander)):
            peak = max(abs(float(v)) for v in ports["detector"])
            if isinstance(processor, audio_effects.Gate):
                assert state.gate is not None
                gain = dynamics.gate_gain(
                    state.gate,
                    peak,
                    self._value(processor, "threshold_db", frame),
                    self._value(processor, "hysteresis_db", frame),
                    self._value(processor, "hold_seconds", frame),
                    self._value(processor, "attack_seconds", frame),
                    self._value(processor, "release_seconds", frame),
                    self.definition.sample_rate,
                )
            else:
                gain = state.expansion_gain = dynamics.expander_gain(
                    state.expansion_gain,
                    peak,
                    self._value(processor, "threshold_db", frame),
                    self._value(processor, "ratio", frame),
                    self._value(processor, "attack_seconds", frame),
                    self._value(processor, "release_seconds", frame),
                    self.definition.sample_rate,
                )
            dry = ports["input"]
            return _mix(dry, dry * gain, mix), ended["input"]
        if isinstance(processor, audio_effects.Gain):
            dry = ports["input"]
            wet = dry * pow(10, self._value(processor, "gain_db", frame) / 20)
            return _mix(dry, wet, mix), ended["input"]
        if isinstance(processor, audio_effects.FrequencyShifter):
            assert state.frequency_shifter is not None
            dry, wet, drained = frequency_shifter.process(
                state.frequency_shifter,
                ports["input"],
                self._value(processor, "shift_hz", frame),
                self.definition.sample_rate,
                self.frequency_shifter_coefficients,
                ended["input"],
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.Waveshaper):
            assert state.waveshaper is not None
            dry, wet, drained = waveshaper.process(
                state.waveshaper,
                ports["input"],
                self._value(processor, "drive", frame),
                self._value(processor, "bias", frame),
                self._value(processor, "output_gain_db", frame),
                processor.curve,
                self.waveshaper_coefficients,
                ended["input"],
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.Rectifier):
            dry = ports["input"]
            assert state.rectifier is not None
            wet, drained = rectifier.process(
                state.rectifier, dry, processor.amount, ended["input"]
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.Lofi):
            dry = ports["input"]
            assert state.lofi is not None
            steps, advance = self.definition.lofi_settings[processor.name]
            wet, drained = lofi.process(state.lofi, dry, steps, advance, ended["input"])
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.PlateReverb):
            dry = ports["input"]
            wet, drained = self._plate_reverbs[processor.name].advance(
                dry.tolist(), ended["input"]
            )
            return (
                np.zeros_like(dry) if drained else _mix(dry, np.asarray(wet), mix),
                drained,
            )
        if isinstance(processor, audio_effects.HysteresisDistortion):
            dry = ports["input"]
            assert state.hysteresis_distortion is not None
            kernel = self.definition.hysteresis_distortion_kernels[processor.name]
            wet, state.hysteresis_distortion, drained = kernel.process(
                dry.tolist(), state.hysteresis_distortion, ended["input"]
            )
            return (
                np.zeros_like(dry) if drained else _mix(dry, np.asarray(wet), mix),
                drained,
            )
        if isinstance(processor, audio_effects.SympatheticStrings):
            dry = ports["input"]
            assert state.sympathetic_strings is not None
            wet, drained = sympathetic_strings.process(
                state.sympathetic_strings,
                dry,
                self.definition.sympathetic_strings_settings[processor.name],
                processor.wet,
                ended["input"],
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.OversampledCompressor):
            dry = ports["input"]
            assert state.oversampled_compressor is not None
            config = self.definition.oversampled_compressor_settings[processor.name]
            if (
                callback_start
                and processor.detector_link
                == audio_effects.OversampledDetectorLink.callback_held_right
            ):
                self._held_right[processor.name] = abs(
                    np.float32(state.oversampled_compressor[1][25]) * config[1]
                )
            wet, drained = oversampled_compressor.process(
                state.oversampled_compressor,
                dry,
                config,
                ended["input"],
                self._held_right.get(processor.name),
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.OversampledGate):
            dry = ports["input"]
            assert state.oversampled_gate is not None
            if (
                callback_start
                and processor.detector_link
                == audio_effects.OversampledDetectorLink.callback_held_right
            ):
                self._held_right[processor.name] = abs(
                    np.float32(state.oversampled_gate[1][25])
                )
            wet, drained = oversampled_gate.process(
                state.oversampled_gate,
                dry,
                self.definition.oversampled_gate_settings[processor.name],
                ended["input"],
                self._held_right.get(processor.name),
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.PeakFollowerLimiter):
            dry = ports["input"]
            assert state.peak_follower_limiter is not None
            wet, drained = peak_follower_limiter.process(
                state.peak_follower_limiter,
                dry,
                self.definition.peak_follower_limiter_poles,
                ended["input"],
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.AutoPan):
            dry = ports["input"]
            assert state.auto_pan_phase is not None
            wet, state.auto_pan_phase = auto_pan.process(
                processor,
                state.auto_pan_phase,
                self.definition.auto_pan_advances[processor.name],
                dry,
            )
            return _mix(dry, wet, mix), ended["input"]
        if isinstance(processor, audio_effects.Phaser):
            dry = ports["input"]
            assert state.phaser is not None
            a = phaser.coefficient(
                self._value(processor, "center_hz", frame),
                self._value(processor, "depth_cents", frame),
                self._value(processor, "sweep", frame),
                self.definition.sample_rate,
            )
            wet = phaser.process(
                state.phaser,
                dry,
                a,
                self._value(processor, "feedback", frame),
                processor.state_floor,
            )
            drained = ended["input"] and all(
                abs(v) < processor.tail_threshold
                for s in [*state.phaser.stages, state.phaser.feedback]
                for v in s
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.Highpass):
            dry = ports["input"]
            assert state.highpass is not None
            a = highpass.coefficient(
                self._value(processor, "cutoff_hz", frame), self.definition.sample_rate
            )
            wet = highpass.process(state.highpass, dry, a, processor.state_floor)
            drained = ended["input"] and all(
                abs(v) < processor.tail_threshold for v in state.highpass.memory
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.Multiply):
            dry = ports["carrier"]
            wet = dry * ports["modulator"]
            return _mix(dry, wet, mix), ended["carrier"]
        if isinstance(processor, audio_effects.Compressor):
            dry = ports["input"]
            peak = float(np.max(np.abs(ports["detector"])))
            parameters = [
                self._value(processor, p, frame)
                for p in (
                    "threshold_db",
                    "ratio",
                    "knee_db",
                    "attack_seconds",
                    "release_seconds",
                    "makeup_db",
                )
            ]
            gain, reduction = compressor.gain(
                peak,
                parameters,
                state.reduction_db,
                self.definition.sample_rate,
                -float("inf"),
            )
            state.reduction_db = reduction
            return _mix(dry, dry * gain, mix), ended["input"]
        if isinstance(processor, audio_effects.Reverb):
            dry = ports["input"]
            if len(dry) == 1:
                dry = np.repeat(dry / sqrt(2), 2)
            reverb = state.reverb
            assert reverb is not None
            predelay = reverb.predelay
            reverb.non_silent -= sum(
                abs(v) >= processor.tail_threshold
                for v in predelay.history[predelay.write]
            )
            reverb.non_silent += sum(
                int(abs(v) >= processor.tail_threshold) for v in dry
            )
            predelay.history[predelay.write] = dry.tolist()
            _retime_delay(
                predelay,
                self._value(processor, "predelay_seconds", frame)
                * self.definition.sample_rate,
                processor.retime_fade_frames,
            )
            delayed = _tap_read(predelay, 2)
            predelay.write = (predelay.write + 1) % len(predelay.history)
            _advance_heads(predelay)
            a, gains = _reverb_coefficients(
                self._value(processor, "decay_seconds", frame),
                self._value(processor, "damping_hz", frame),
                self.definition.sample_rate,
                [len(r) for r in reverb.lines],
            )
            values = [r[w] for r, w in zip(reverb.lines, reverb.writes, strict=True)]
            scale = 1 / sqrt(8)
            wet = np.array(
                [
                    sum((-1) ** (i % 2) * scale * v for i, v in enumerate(values)),
                    sum(
                        (-1) ** i.bit_count() * scale * v for i, v in enumerate(values)
                    ),
                ]
            )
            reverb.damping = [
                (1 - a) * v + a * d for v, d in zip(values, reverb.damping, strict=True)
            ]
            reverb.damping = [
                0.0 if abs(v) < processor.state_floor else v for v in reverb.damping
            ]
            total = sum(reverb.damping)
            for i, (line, write, gain) in enumerate(
                zip(reverb.lines, reverb.writes, gains, strict=True)
            ):
                value = (
                    (-1) ** (i // 4) * scale * delayed[0]
                    + (-1) ** (i // 2) * scale * delayed[1]
                    + gain * (reverb.damping[i] - total / 4)
                )
                reverb.non_silent -= int(abs(line[write]) >= processor.tail_threshold)
                reverb.non_silent += int(abs(value) >= processor.tail_threshold)
                line[write] = 0.0 if abs(value) < processor.state_floor else value
                reverb.writes[i] = (write + 1) % len(line)
            drained = (
                ended["input"]
                and reverb.non_silent == 0
                and all(abs(v) < processor.tail_threshold for v in reverb.damping)
            )
            return (np.zeros(2) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, (audio_effects.Filter, audio_effects.Equalizer)):
            dry = ports["input"]
            rate = self.definition.sample_rate
            coefficients = None
            if isinstance(processor, audio_effects.Equalizer):
                coefficients = [
                    b.biquad_coefficients(
                        rate,
                        frequency_hz=self._value(
                            processor, f"{b.name}-frequency_hz", frame
                        ),
                        gain_db=self._value(processor, f"{b.name}-gain_db", frame),
                        width=self._value(
                            processor, f"{b.name}-{_equalizer_width(b)[0]}", frame
                        ),
                    )
                    for b in processor.bands
                ]
                if any(abs(c.a2) >= 1 or abs(c.a1) >= 1 + c.a2 for c in coefficients):
                    raise EngineError(
                        f"Unstable coefficients for equalizer {processor.name}"
                    )
                sections = []
                values = np.empty((1, 0, 2))
            else:
                sections = processor.filters
                requested = np.array(
                    [
                        [
                            self._value(processor, f"{f.name}-cutoff_hz", frame),
                            self._value(processor, f"{f.name}-q", frame),
                        ]
                        for f in sections
                    ]
                )[None, :, :]
                values = filters.parameters(sections, rate, 1, requested, frame)
            wet, filter_states = filters.filter_samples(
                sections,
                state.filter_states,
                dry[None, :],
                values,
                rate,
                equalizer=coefficients,
            )
            state.filter_states = [
                s.model_copy(
                    update={
                        "integrators": [
                            [0 if abs(v) < processor.state_floor else v for v in row]
                            for row in s.integrators
                        ]
                    }
                )
                for s in filter_states
            ]
            drained = ended["input"] and all(
                abs(v) < processor.tail_threshold
                for s in state.filter_states
                for row in s.integrators
                for v in row
            )
            return (
                np.zeros_like(dry) if drained else _mix(dry, wet[0], mix),
                drained,
            )
        if isinstance(processor, audio_effects.Granulator):
            dry = ports["input"]
            granular = state.granulator
            assert granular is not None
            frozen = bool(
                self.delayed.get((processor.name, "freeze"), float(state.freeze_target))
            )
            if frozen and not granular.frozen:
                granular.frozen_history = [list(v) for v in granular.history]
                granular.frozen_start = granular.history_start
            elif not frozen:
                granular.frozen_history = []
            granular.frozen = frozen
            drained = ended["input"] and not frozen and not granular.grains
            wet = self._granulator_frame(processor, state, dry, frame, ended["input"])
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.ResonantDelay):
            dry = ports["input"]
            delay = state.resonant_delay
            assert delay is not None
            gain = resonant.loss(
                processor.frequency_hz, self._value(processor, "decay_seconds", frame)
            )
            _, a = self.resonant_tunings[processor.name]
            wet = highpass.process_allpass(
                delay.tuning,
                np.asarray(delay.history[delay.write]),
                a,
                processor.state_floor,
            )
            filtered = wet - highpass.process(
                delay.damping,
                wet,
                highpass.coefficient(processor.damping_hz, self.definition.sample_rate),
                processor.state_floor,
            )
            stored = (
                dry if not ended["input"] else np.zeros_like(dry)
            ) + gain * filtered
            if not np.all(np.isfinite(stored)):
                raise ValueError("Non-finite resonant feedback")
            stored[np.abs(stored) < processor.state_floor] = 0
            delay.history[delay.write] = stored.tolist()
            delay.write = (delay.write + 1) % len(delay.history)
            drained = (
                ended["input"]
                and all(
                    abs(v) < processor.tail_threshold for r in delay.history for v in r
                )
                and all(
                    abs(v) < processor.tail_threshold
                    for f in (delay.tuning, delay.damping)
                    for v in f.memory
                )
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, (audio_effects.TapDelay, audio_effects.MatrixDelay)):
            dry = ports["input"]
            delay = state.tap_delay
            assert delay is not None
            frames = len(delay.history)
            delay_frames = max(
                1.0,
                self._value(processor, "delay_seconds", frame)
                * self.definition.sample_rate,
            )
            _retime_delay(delay, delay_frames, processor.retime_fade_frames)
            wet = _tap_read(delay, len(dry))
            feedback = self._value(processor, "feedback", frame)
            filtered = wet
            if delay.damping is not None:
                a = highpass.coefficient(
                    self._value(processor, "damping_hz", frame),
                    self.definition.sample_rate,
                )
                filtered = wet - highpass.process(
                    delay.damping, wet, a, processor.state_floor
                )
            if isinstance(processor, audio_effects.MatrixDelay):
                filtered = routing.process(processor.feedback_matrix, filtered)
            value = dry if not ended["input"] else np.zeros_like(dry)
            history = value + feedback * filtered
            if not np.all(np.isfinite(history)):
                raise ValueError("Non-finite tap delay feedback")
            history[np.abs(history) < processor.state_floor] = 0
            delay.history[delay.write] = history.tolist()
            delay.write = (delay.write + 1) % frames
            _advance_heads(delay)
            drained = (
                ended["input"]
                and bool(np.all(np.abs(wet) < processor.tail_threshold))
                and all(
                    abs(v) < processor.tail_threshold
                    for row in delay.history
                    for v in row
                )
                and (
                    delay.damping is None
                    or all(
                        abs(v) < processor.tail_threshold for v in delay.damping.memory
                    )
                )
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        if isinstance(processor, audio_effects.ModulatedDelay):
            dry = ports["input"]
            delay = state.modulated_delay
            assert delay is not None
            frames = len(delay.history)
            phase_offsets = _channel_phase_offsets(processor, len(dry))
            phase = (delay.phase + phase_offsets) % 1
            lfo = _delay_waveform(processor.waveform, phase)
            delays = np.maximum(
                1,
                (
                    self._value(processor, "base_delay_seconds", frame)
                    + self._value(processor, "depth_seconds", frame) * lfo
                )
                * self.definition.sample_rate,
            )
            wet = np.asarray(
                [
                    _delay_read(delay, float(value), channel)
                    for channel, value in enumerate(delays)
                ]
            )
            feedback = self._value(processor, "feedback", frame)
            value = dry if not ended["input"] else np.zeros_like(dry)
            history = value + feedback * wet
            history[np.abs(history) < processor.state_floor] = 0
            delay.history[delay.write] = history.tolist()
            delay.write = (delay.write + 1) % frames
            delay.phase = (
                delay.phase
                + self._value(processor, "rate_hz", frame) / self.definition.sample_rate
            ) % 1
            drained = ended["input"] and all(
                abs(v) < processor.tail_threshold for row in delay.history for v in row
            )
            return (np.zeros_like(dry) if drained else _mix(dry, wet, mix), drained)
        raise ValueError("Unknown effect processor")

    def _granulator_frame(
        self,
        processor: audio_effects.Granulator,
        state: ProcessorState,
        dry: np.ndarray,
        frame: int,
        ended: bool,
    ) -> np.ndarray:
        granular = state.granulator
        assert granular is not None
        rate = self.definition.sample_rate
        if not granular.frozen and not ended:
            granular.history.append(dry.tolist())
            maximum = max(2, round(processor.history_seconds * rate))
            if len(granular.history) > maximum:
                granular.history.pop(0)
                granular.history_start += 1
        density = self._value(processor, "density_hz", frame)
        launch, granular.phase = audio_effects.grain_launches(
            granular.phase, density, rate
        )
        if launch:
            counter = granular.launch_counter
            granular.launch_counter += 1
            if (not ended or granular.frozen) and len(
                granular.grains
            ) < processor.maximum_grains:
                history = (
                    granular.frozen_history if granular.frozen else granular.history
                )
                history_start = (
                    granular.frozen_start if granular.frozen else granular.history_start
                )
                duration = max(
                    2, round(self._value(processor, "duration_seconds", frame) * rate)
                )
                ratio = self._value(processor, "playback_ratio", frame)
                lookback = self._value(processor, "lookback_seconds", frame) * rate
                jitter = (
                    self._value(processor, "position_jitter_seconds", frame)
                    * rate
                    * audio_effects.grain_jitter(counter)
                )
                end_position = frame - lookback + jitter
                start_position = end_position - (duration - 1) * ratio
                captured = _capture_grain(
                    history,
                    history_start,
                    start_position,
                    ratio,
                    duration,
                    processor.freeze_crossfade_frames if granular.frozen else None,
                )
                if captured is not None:
                    granular.grains.append(
                        GrainState(
                            samples=captured,
                            gain=audio_effects.grain_gain(
                                density,
                                self._value(processor, "duration_seconds", frame),
                            ),
                        )
                    )
        wet = np.zeros_like(dry)
        active: list[GrainState] = []
        for grain in granular.grains:
            wet += (
                np.asarray(grain.samples[grain.index])
                * audio_effects.grain_window(grain.index, len(grain.samples))
                * grain.gain
            )
            grain.index += 1
            if grain.index < len(grain.samples):
                active.append(grain)
        granular.grains = active
        return wet


class OfflineEffectAttachment:
    """Apply a one-input graph to any offline engine with `advance`."""

    def __init__(self, source: object, effects: OfflineEffects) -> None:
        graph = effects.definition.definition
        main = [
            i for i in graph.inputs if isinstance(i.source, audio_effects.MainStream)
        ]
        if len(graph.inputs) != 1 or len(main) != 1:
            raise EngineError("Offline attachment requires a main-only effect graph")
        self.source = source
        self.effects = effects
        self.input = main[0].name

    def advance(
        self,
        source_actions: list[object],
        effect_actions: list[audio_effects.EffectAction],
        start: int,
        end: int,
    ) -> np.ndarray:
        advance = getattr(self.source, "advance", None)
        if not isinstance(advance, Callable):
            raise EngineError("Attached source has no advance method")
        return self.effects.advance(
            {self.input: advance(source_actions, start, end)},
            effect_actions,
            start,
            end,
        )


def process_audio(
    definition: PreparedEffects,
    inputs: dict[str, np.ndarray],
    actions: list[audio_effects.EffectAction] | None = None,
    backend: Literal["numpy", "native"] = "numpy",
    block_frames: int | None = None,
) -> np.ndarray:
    """Process complete named streams through one prepared graph in blocks."""
    frames = {v.shape[0] for v in inputs.values()}
    if len(frames) != 1:
        raise EngineError("Effect input streams must have equal lengths")
    total = frames.pop()
    block_frames = block_frames or definition.definition.maximum_block_frames
    if block_frames <= 0 or block_frames > definition.definition.maximum_block_frames:
        raise EngineError("Effect block size exceeds its prepared maximum")
    renderer = OfflineEffects(definition, backend)
    actions = actions or []
    output = np.zeros((total, len(definition.channels)))
    cursor = 0
    for start in range(0, total, block_frames):
        end = min(total, start + block_frames)
        first = cursor
        while cursor < len(actions) and actions[cursor].tick < end:
            cursor += 1
        output[start:end] = renderer.advance(
            {n: v[start:end] for n, v in inputs.items()},
            actions[first:cursor],
            start,
            end,
        )
    return output


def prepare(
    definition: audio_effects.EffectGraph,
    sample_rate: int,
    tempo_map: TempoMap | None = None,
    audio: dict[str, np.ndarray] | None = None,
) -> PreparedEffects:
    if sample_rate <= 0:
        raise EngineError("Effect sample rate must be positive")
    if synth.has_stopped_transport(definition):
        raise EngineError("Stopped-rate transport LFOs require a sampler")
    authored = definition
    native_graph = _native.PreparedEffectGraph(authored.model_dump_json())
    definition = synth.expand_patch_outputs(authored)
    order, layouts, channels, latencies = native_graph.topology(sample_rate)
    if tempo_map is None and any(
        g.clock == "beats" for g in definition.envelfos.values()
    ):
        raise EngineError("Beat-clock Envelfo requires a host tempo map")
    for processor in definition.processors:
        if isinstance(processor, audio_effects.CapturedBuffer):
            captured_buffer.window_frames(processor.window_seconds, sample_rate)
        elif isinstance(processor, audio_effects.Looper):
            looper.recording_frames(processor.maximum_recording_seconds, sample_rate)
        elif isinstance(processor, audio_effects.DynamicEQ):
            band = dynamic_eq.band_definition(processor)
            filters.parameters([band], sample_rate, 1)
            for parameter in definition.modulation.parameters:
                if (
                    parameter.target.name == processor.name
                    and parameter.target.parameter in {"center_hz", "q"}
                ):
                    for value in (parameter.minimum, parameter.maximum):
                        row = (
                            [value, processor.q]
                            if parameter.target.parameter == "center_hz"
                            else [processor.center_hz, value]
                        )
                        filters.parameters([band], sample_rate, 1, np.array([[row]]))
        elif isinstance(processor, audio_effects.Filter):
            filters.parameters(processor.filters, sample_rate, 1)
        elif isinstance(processor, audio_effects.Equalizer):
            for band in processor.bands:
                c = band.biquad_coefficients(sample_rate)
                if abs(c.a2) >= 1 or abs(c.a1) >= 1 + c.a2:
                    raise EngineError(
                        f"Unstable coefficients for equalizer {processor.name}"
                    )
        elif isinstance(processor, audio_effects.ModulatedDelay):
            _channel_phase_offsets(processor, len(layouts[processor.name]))
        elif isinstance(processor, audio_effects.Reverb):
            _reverb_coefficients(
                processor.decay_seconds,
                processor.damping_hz,
                sample_rate,
                audio_effects.reverb_delay_frames(sample_rate),
            )
        elif isinstance(processor, audio_effects.Phaser):
            phaser.coefficient(
                processor.center_hz, processor.depth_cents, processor.sweep, sample_rate
            )
        elif isinstance(processor, audio_effects.Highpass):
            highpass.coefficient(processor.cutoff_hz, sample_rate)
        elif isinstance(processor, audio_effects.ResonantDelay):
            resonant.tuning(processor.frequency_hz, processor.damping_hz, sample_rate)
            resonant.loss(processor.frequency_hz, processor.decay_seconds)
            for parameter in definition.modulation.parameters:
                if (
                    parameter.target.name == processor.name
                    and parameter.target.parameter == "decay_seconds"
                ):
                    resonant.loss(processor.frequency_hz, parameter.minimum)
                    resonant.loss(processor.frequency_hz, parameter.maximum)
        elif (
            isinstance(processor, (audio_effects.TapDelay, audio_effects.MatrixDelay))
            and processor.damping_hz is not None
        ):
            highpass.coefficient(processor.damping_hz, sample_rate)
            for parameter in definition.modulation.parameters:
                if (
                    parameter.target.name == processor.name
                    and parameter.target.parameter == "damping_hz"
                ):
                    highpass.coefficient(parameter.minimum, sample_rate)
                    highpass.coefficient(parameter.maximum, sample_rate)
        elif isinstance(processor, audio_effects.Gate):
            dynamics.gate_gain(
                GateState(),
                0.0,
                processor.threshold_db,
                processor.hysteresis_db,
                processor.hold_seconds,
                processor.attack_seconds,
                processor.release_seconds,
                sample_rate,
            )
            for parameter in definition.modulation.parameters:
                if (
                    parameter.target.name == processor.name
                    and parameter.target.parameter == "hold_seconds"
                ):
                    dynamics.hold_frames(parameter.maximum, sample_rate)
        elif isinstance(processor, audio_effects.Mixer):
            duration = processor.switch_fade_frames
            if duration > np.iinfo(np.intp).max or int(float(duration)) != duration:
                raise EngineError(
                    "Mixer fade duration cannot use the native frame format"
                )
    buffers, digests = convolution.prepare_audio(definition, sample_rate, audio)
    prepared = PreparedEffects(
        definition=definition,
        authored_definition=authored if authored is not definition else None,
        native_graph=native_graph,
        sample_rate=sample_rate,
        order=order,
        layouts=layouts,
        latencies=latencies,
        channels=channels,
        latency_frames=(
            0
            if isinstance(definition.output, audio_effects.InputSource)
            else latencies[definition.output.processor]
        ),
        tempo_map=tempo_map,
        audio=buffers,
        audio_digests=digests,
    )
    _ = prepared.convolutions
    _ = prepared.auto_pan_advances
    _ = prepared.oversampled_gate_settings
    _ = prepared.oversampled_compressor_settings
    _ = prepared.sympathetic_strings_settings
    _ = prepared.hysteresis_distortion_kernels
    _ = prepared.lofi_settings
    _ = prepared.multiband_coefficients
    _ = prepared.pitch_settings
    return prepared


def native_live_graph(
    definition: PreparedEffects,
) -> tuple[
    list[int],
    np.ndarray,
    np.ndarray,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[int],
    int,
    list[float],
    list[list[str]],
    EffectControlPlan,
    convolution.NativeConvolutionPlan,
]:
    """Encode a supported prepared graph for the allocation-free live owner."""
    graph = definition.definition
    processors = {p.name: p for p in graph.processors}
    ordered = [processors[n] for n in definition.order]
    input_indices = {p.name: i for i, p in enumerate(graph.inputs)}
    processor_indices = {p.name: i + len(graph.inputs) for i, p in enumerate(ordered)}
    layouts = definition.layouts
    channel_widths = [len(p.channels) for p in graph.inputs] + [
        len(layouts[p.name]) for p in ordered
    ]
    connections = {(c.processor, c.port): c.source for c in graph.connections}
    widths = [
        3 + 3 * len(p.bands)
        if isinstance(p, (audio_effects.Equalizer, audio_effects.SpectralDelay))
        else 10
        if isinstance(p, audio_effects.DynamicEQ)
        else 25
        if isinstance(p, audio_effects.MultibandCompressor)
        else 7
        if isinstance(p, audio_effects.Gate)
        else 6 + len(p.feedback_matrix) ** 2
        if isinstance(p, audio_effects.MatrixDelay)
        else 6
        if isinstance(p, audio_effects.ResonantDelay)
        else 6
        if isinstance(p, audio_effects.Expander)
        else (7 if p.sample_and_hold else 5)
        if isinstance(p, audio_effects.Follower)
        else 7
        if isinstance(p, audio_effects.PitchTracker)
        else 3 + 3 * len(p.inputs)
        if isinstance(p, audio_effects.Mixer)
        else 4
        if isinstance(p, audio_effects.Crossfader)
        else 3 + len(p.input_channels) * len(p.output_channels)
        if isinstance(p, audio_effects.ChannelMatrix)
        else 3 + 2 * len(p.filters)
        if isinstance(p, audio_effects.Filter)
        else 10
        if isinstance(p, (audio_effects.Granulator, audio_effects.SpectralFreeze))
        else 16
        if isinstance(p, audio_effects.Reverb)
        else 12
        if isinstance(p, audio_effects.PlateReverb)
        else 6
        if isinstance(p, audio_effects.Waveshaper)
        else 8
        if isinstance(p, audio_effects.OversampledGate)
        else 9
        if isinstance(p, audio_effects.OversampledCompressor)
        else 8
        if isinstance(p, audio_effects.Compressor)
        else 6
        if isinstance(
            p,
            (
                audio_effects.TapDelay,
                audio_effects.OctaveDivider,
                audio_effects.CapturedBuffer,
                audio_effects.HysteresisDistortion,
            ),
        )
        else 8
        if isinstance(p, audio_effects.AutoPan)
        else 7
        if isinstance(p, (audio_effects.ModulatedDelay, audio_effects.Phaser))
        else 4
        if isinstance(
            p,
            (
                audio_effects.Highpass,
                audio_effects.Bitcrusher,
                audio_effects.Lofi,
                audio_effects.SpectralDenoiser,
                audio_effects.SympatheticStrings,
                audio_effects.TransientShaper,
            ),
        )
        else 5
        if isinstance(
            p,
            (
                audio_effects.Limiter,
                audio_effects.Looper,
                audio_effects.PeakFollowerLimiter,
                audio_effects.SpectralBlur,
            ),
        )
        else 3
        for p in ordered
    ]
    parameters = np.zeros((len(ordered), max(widths, default=3)), dtype=np.float64)
    port_names = [
        [i.name for i in p.inputs]
        if isinstance(p, audio_effects.Mixer)
        else ["first", "second"]
        if isinstance(p, audio_effects.Crossfader)
        else ["carrier", "modulator"]
        if isinstance(p, (audio_effects.Multiply, audio_effects.SpectralMorph))
        else ["input", "detector"]
        if isinstance(
            p, (audio_effects.Compressor, audio_effects.Gate, audio_effects.Expander)
        )
        else ["input"]
        for p in ordered
    ]
    sources = np.full(
        (len(ordered), max(2, max(map(len, port_names), default=0))), -1, dtype=np.int64
    )
    kinds: list[int] = []
    filter_rows: list[list[float]] = []
    granulator_rows: list[list[int]] = []
    tap_delay_rows: list[list[int]] = []
    modulated_delay_rows: list[list[float]] = []
    impulses: convolution.NativeConvolutionPlan = []
    for node, processor in enumerate(ordered):
        ports = port_names[node]
        for port, name in enumerate(ports):
            source = connections[(processor.name, name)]
            if isinstance(source, audio_effects.InputSource):
                sources[node, port] = input_indices[source.input]
            else:
                sources[node, port] = processor_indices[source.processor]
        parameters[node, 1:3] = [
            1
            if isinstance(
                processor,
                (
                    audio_effects.ChannelMatrix,
                    audio_effects.Convolution,
                    audio_effects.Mixer,
                    audio_effects.Crossfader,
                    audio_effects.Follower,
                    audio_effects.PitchTracker,
                    audio_effects.MultibandCompressor,
                ),
            )
            else processor.mix,
            1,
        ]
        if isinstance(processor, audio_effects.DynamicEQ):
            kinds.append(25)
            parameters[node, [0, 3, 4, 5, 6, 7, 8, 9]] = [
                processor.threshold_db,
                processor.center_hz,
                processor.q,
                processor.ratio,
                processor.knee_db,
                processor.attack_seconds,
                processor.release_seconds,
                processor.maximum_cut_db,
            ]
            band = definition.dynamic_eq_bands[processor.name]
            filter_rows.append(
                [
                    node,
                    2,
                    3,
                    processor.state_floor,
                    band.minimum_hz,
                    definition.sample_rate / 2 * band.nyquist_ratio,
                    0,
                ]
            )
        elif isinstance(processor, audio_effects.MultibandCompressor):
            kinds.append(24)
            parameters[node, [0, 3, 4]] = [
                processor.lower_crossover_hz,
                processor.upper_crossover_hz,
                processor.state_floor,
            ]
            for b, band in enumerate((processor.low, processor.mid, processor.high)):
                parameters[node, 7 + 6 * b : 13 + 6 * b] = list(
                    band.model_dump().values()
                )
        elif isinstance(processor, audio_effects.TransientShaper):
            kinds.append(23)
            parameters[node, [0, 3]] = [
                processor.attack_gain_db,
                processor.sustain_gain_db,
            ]
        elif isinstance(processor, audio_effects.Limiter):
            kinds.append(22)
            parameters[node, [0, 3, 4]] = [
                processor.ceiling_db,
                processor.release_seconds,
                audio_effects.processor_latency(processor, definition.sample_rate),
            ]
        elif isinstance(processor, audio_effects.OctaveDivider):
            kinds.append(21)
            parameters[node, [0, 3, 4, 5]] = [
                processor.threshold,
                processor.attack_seconds,
                processor.release_seconds,
                processor.state_floor,
            ]
        elif isinstance(processor, audio_effects.Bitcrusher):
            kinds.append(20)
            parameters[node, [0, 3]] = [processor.bits, processor.hold_frames]
        elif isinstance(processor, audio_effects.Convolution):
            kinds.append(19)
            parameters[node, 0] = processor.partition_frames
            assets = {a.name: a for a in graph.assets}
            impulses.append(
                (
                    node,
                    [
                        (
                            processor.input_channels.index(k.input_channel),
                            processor.output_channels.index(k.output_channel),
                            definition.audio[k.asset][
                                :, assets[k.asset].audio.channels.index(k.channel)
                            ],
                        )
                        for k in processor.kernels
                    ],
                )
            )
        elif isinstance(processor, audio_effects.Gate):
            kinds.append(15)
            parameters[node, [0, 3, 4, 5, 6]] = [
                processor.threshold_db,
                processor.hysteresis_db,
                processor.hold_seconds,
                processor.attack_seconds,
                processor.release_seconds,
            ]
        elif isinstance(processor, audio_effects.Expander):
            kinds.append(16)
            parameters[node, [0, 3, 4, 5]] = [
                processor.threshold_db,
                processor.ratio,
                processor.attack_seconds,
                processor.release_seconds,
            ]
        elif isinstance(processor, audio_effects.Follower):
            kinds.append(14)
            parameters[node, [0, 3, 4]] = [
                processor.attack_seconds,
                processor.release_seconds,
                processor.state_floor,
            ]
            if processor.sample_and_hold:
                parameters[node, 6] = 1.0
        elif isinstance(processor, audio_effects.PitchTracker):
            kinds.append(45)
            parameters[node, [0, 3, 4, 6]] = [
                processor.minimum_hz,
                processor.maximum_hz,
                processor.minimum_confidence,
                float(processor.sample_and_hold),
            ]
        elif isinstance(processor, audio_effects.Mixer):
            kinds.append(12)
            parameters[node, 0] = processor.switch_fade_frames
            for port, value in enumerate(processor.inputs):
                parameters[node, 3 + 3 * port : 6 + 3 * port] = [
                    value.gain_db,
                    float(value.muted),
                    float(value.solo),
                ]
        elif isinstance(processor, audio_effects.Crossfader):
            kinds.append(13)
            parameters[node, [0, 3]] = [
                processor.position,
                float(processor.law == "equal_power"),
            ]
        elif isinstance(processor, audio_effects.ChannelMatrix):
            kinds.append(11)
            coefficients = np.asarray(processor.coefficients).ravel()
            parameters[node, 3 : 3 + len(coefficients)] = coefficients
        elif isinstance(processor, audio_effects.Gain):
            kinds.append(0)
            parameters[node, 0] = processor.gain_db
        elif isinstance(processor, audio_effects.Multiply):
            kinds.append(1)
        elif isinstance(processor, audio_effects.CapturedBuffer):
            kinds.append(27)
            parameters[node, [0, 3, 4, 5]] = [
                processor.position,
                {"reverse": 0, "scrub": 1, "stutter": 2}[processor.mode],
                captured_buffer.window_frames(
                    processor.window_seconds, definition.sample_rate
                ),
                processor.maximum_pending_actions,
            ]
        elif isinstance(processor, audio_effects.Looper):
            kinds.append(28)
            parameters[node, [3, 4]] = [
                looper.recording_frames(
                    processor.maximum_recording_seconds, definition.sample_rate
                ),
                processor.maximum_pending_actions,
            ]
        elif isinstance(processor, audio_effects.SpectralFreeze):
            kinds.append(29)
            parameters[node, 8] = float(processor.octave_up)
        elif isinstance(processor, audio_effects.SpectralBlur):
            kinds.append(40)
            parameters[node, [3, 4]] = [
                processor.time_hops,
                processor.frequency_radius_bins,
            ]
        elif isinstance(processor, audio_effects.SpectralMorph):
            kinds.append(42)
            parameters[node, 0] = processor.morph
        elif isinstance(processor, audio_effects.ClickReducer):
            kinds.append(43)
            parameters[node, 0] = processor.threshold
        elif isinstance(processor, audio_effects.SpectralDenoiser):
            kinds.append(44)
            parameters[node, [0, 3]] = [
                processor.noise_magnitude,
                processor.minimum_gain,
            ]
        elif isinstance(processor, audio_effects.SpectralDelay):
            kinds.append(41)
            parameters[node, 0] = len(processor.bands)
            for index, band in enumerate(processor.bands):
                start = 3 + 3 * index
                parameters[node, start : start + 3] = [
                    band.upper_bin,
                    band.delay_hops,
                    band.feedback,
                ]
        elif isinstance(processor, audio_effects.FrequencyShifter):
            kinds.append(26)
            parameters[node, 0] = processor.shift_hz
        elif isinstance(processor, audio_effects.Waveshaper):
            kinds.append(4)
            parameters[node, [0, 3, 4, 5]] = [
                processor.drive,
                processor.bias,
                processor.output_gain_db,
                {"soft": 0, "hard": 1, "fold": 2, "half_wave": 3, "full_wave": 4}[
                    processor.curve
                ],
            ]
        elif isinstance(processor, audio_effects.Phaser):
            kinds.append(9)
            parameters[node, [0, 3, 4, 5, 6]] = [
                processor.center_hz,
                processor.depth_cents,
                processor.sweep,
                processor.feedback,
                processor.state_floor,
            ]
        elif isinstance(processor, audio_effects.Highpass):
            kinds.append(10)
            parameters[node, [0, 3]] = [processor.cutoff_hz, processor.state_floor]
        elif isinstance(processor, audio_effects.Compressor):
            kinds.append(7)
            parameters[node, [0, 3, 4, 5, 6, 7]] = [
                processor.threshold_db,
                processor.ratio,
                processor.knee_db,
                processor.attack_seconds,
                processor.release_seconds,
                processor.makeup_db,
            ]
        elif isinstance(processor, audio_effects.Reverb):
            kinds.append(8)
            parameters[node, [0, 3, 4, 5, 6]] = [
                processor.predelay_seconds,
                processor.decay_seconds,
                processor.state_floor,
                processor.damping_hz,
                processor.maximum_predelay_seconds,
            ]
            tap_delay_rows.append(
                [
                    node,
                    ceil(processor.maximum_predelay_seconds * definition.sample_rate)
                    + 1,
                    processor.retime_fade_frames,
                ]
            )
        elif isinstance(processor, audio_effects.Equalizer):
            kinds.append(2)
            for index, band in enumerate(processor.bands):
                parameter = 3 + 3 * index
                _, width = _equalizer_width(band)
                parameters[node, parameter : parameter + 3] = [
                    band.frequency_hz,
                    band.gain_db,
                    width,
                ]
                filter_rows.append(
                    [
                        node,
                        4 + list(processing.EqualizerResponse).index(band.response),
                        parameter,
                        processor.state_floor,
                        int(band.bandwidth_octaves is not None),
                        0,
                        0,
                    ]
                )
        elif isinstance(processor, audio_effects.Filter):
            kinds.append(2)
            values = filters.parameters(processor.filters, definition.sample_rate, 1)[0]
            for index, (filter_definition, value) in enumerate(
                zip(processor.filters, values, strict=True)
            ):
                parameter = 3 + 2 * index
                parameters[node, parameter : parameter + 2] = value
                response = list(FilterResponse).index(filter_definition.response)
                filter_rows.extend(
                    [
                        node,
                        response,
                        parameter,
                        processor.state_floor,
                        *filter_definition.cutoff_bounds(definition.sample_rate),
                        int(filter_definition.boundary == FilterBoundary.clamp),
                    ]
                    for _ in range(filter_definition.stages)
                )
        elif isinstance(processor, audio_effects.Rectifier):
            kinds.append(30)
            parameters[node, 0] = processor.amount
        elif isinstance(processor, audio_effects.Lofi):
            kinds.append(31)
            parameters[node, [0, 3]] = [processor.bit_reduction, processor.decimation]
        elif isinstance(processor, audio_effects.AutoPan):
            kinds.append(32)
            parameters[node, [0, 3, 4, 5, 6, 7]] = [
                list(audio_effects.AutoPanWave).index(processor.wave),
                definition.auto_pan_advances[processor.name],
                processor.phase_offset,
                processor.depth,
                processor.dry,
                processor.wet,
            ]
        elif isinstance(processor, audio_effects.PlateReverb):
            kinds.append(38)
            parameters[node, [0, *range(3, 12)]] = definition.plate_reverb_settings[
                processor.name
            ]
        elif isinstance(processor, audio_effects.HysteresisDistortion):
            kinds.append(37)
            parameters[node, [0, 3, 4, 5]] = [
                processor.stages,
                processor.input_gain,
                processor.depth,
                processor.tone,
            ]
        elif isinstance(processor, audio_effects.SympatheticStrings):
            kinds.append(36)
            parameters[node, [0, 3]] = [processor.count, processor.wet]
        elif isinstance(processor, audio_effects.OversampledCompressor):
            kinds.append(35)
            parameters[node, [0, 3, 4, 5, 6, 7]] = (
                definition.oversampled_compressor_settings[processor.name]
            )
            parameters[node, 8] = (
                processor.detector_link
                == audio_effects.OversampledDetectorLink.callback_held_right
            )
        elif isinstance(processor, audio_effects.OversampledGate):
            kinds.append(34)
            parameters[node, [0, 3, 4, 5, 6]] = definition.oversampled_gate_settings[
                processor.name
            ]
            parameters[node, 7] = (
                processor.detector_link
                == audio_effects.OversampledDetectorLink.callback_held_right
            )
        elif isinstance(processor, audio_effects.PeakFollowerLimiter):
            kinds.append(33)
            parameters[node, [0, 3, 4]] = definition.peak_follower_limiter_poles
        elif isinstance(processor, audio_effects.Granulator):
            kinds.append(3)
            parameters[node, 3:8] = [
                processor.duration_seconds,
                processor.density_hz,
                processor.lookback_seconds,
                processor.playback_ratio,
                processor.position_jitter_seconds,
            ]
            parameters[node, 8] = processor.maximum_duration_seconds
            granulator_rows.append(
                [
                    node,
                    max(2, round(processor.history_seconds * definition.sample_rate)),
                    processor.maximum_grains,
                    processor.freeze_crossfade_frames,
                ]
            )
        elif isinstance(processor, audio_effects.ResonantDelay):
            kinds.append(18)
            parameters[node, [0, 3, 4, 5]] = [
                processor.frequency_hz,
                processor.decay_seconds,
                processor.damping_hz,
                processor.state_floor,
            ]
        elif isinstance(processor, (audio_effects.TapDelay, audio_effects.MatrixDelay)):
            kinds.append(17 if isinstance(processor, audio_effects.MatrixDelay) else 5)
            parameters[node, [0, 3]] = [processor.delay_seconds, processor.feedback]
            parameters[node, 4] = processor.state_floor
            parameters[node, 5] = processor.damping_hz or 0.0
            if isinstance(processor, audio_effects.MatrixDelay):
                coefficients = [v for r in processor.feedback_matrix for v in r]
                parameters[node, 6 : 6 + len(coefficients)] = coefficients
            tap_delay_rows.append(
                [
                    node,
                    max(
                        1,
                        ceil(processor.maximum_delay_seconds * definition.sample_rate),
                    ),
                    processor.retime_fade_frames,
                ]
            )
        elif isinstance(processor, audio_effects.ModulatedDelay):
            kinds.append(6)
            parameters[node, [0, 3, 4, 5]] = [
                processor.base_delay_seconds,
                processor.depth_seconds,
                processor.rate_hz,
                processor.feedback,
            ]
            parameters[node, 6] = processor.state_floor
            phases = _channel_phase_offsets(processor, len(layouts[processor.name]))
            modulated_delay_rows.append(
                [
                    node,
                    max(
                        1,
                        ceil(processor.maximum_delay_seconds * definition.sample_rate),
                    ),
                    list(Waveform).index(processor.waveform),
                    *phases,
                    *([0.0] * (max(channel_widths) - len(phases))),
                ]
            )
        else:
            raise EngineError("Unsupported native live effect processor")
    output_source = (
        input_indices[graph.output.input]
        if isinstance(graph.output, audio_effects.InputSource)
        else processor_indices[graph.output.processor]
    )
    return (
        kinds,
        sources,
        parameters,
        output_source,
        np.asarray(filter_rows, dtype=np.float64).reshape(-1, 7),
        np.asarray(granulator_rows, dtype=np.int64).reshape(-1, 4),
        np.asarray(tap_delay_rows, dtype=np.int64).reshape(-1, 3),
        np.asarray(modulated_delay_rows, dtype=np.float64).reshape(
            -1, max(channel_widths) + 3
        ),
        channel_widths,
        next(
            i
            for i, v in enumerate(graph.inputs)
            if isinstance(v.source, audio_effects.MainStream)
        ),
        [
            p.tail_threshold
            if isinstance(
                p,
                (
                    audio_effects.Filter,
                    audio_effects.Equalizer,
                    audio_effects.TapDelay,
                    audio_effects.MatrixDelay,
                    audio_effects.ResonantDelay,
                    audio_effects.ModulatedDelay,
                    audio_effects.Reverb,
                    audio_effects.Phaser,
                    audio_effects.Highpass,
                    audio_effects.Follower,
                    audio_effects.OctaveDivider,
                    audio_effects.MultibandCompressor,
                    audio_effects.DynamicEQ,
                ),
            )
            else 0.0
            for p in ordered
        ],
        port_names,
        definition.native_graph.control_plan(),
        impulses,
    )


def configure_native_generators(
    runtime: _native.LiveRuntime | _native.EffectRuntime, definition: PreparedEffects
) -> None:
    """Prepare the shared Rust generator executor for one effect instance."""
    graph = definition.definition
    if not any(isinstance(b, processing.GeneratorBinding) for b in graph.bindings):
        return
    authored = definition.authored_definition
    prepared = synth._persistent_modulation(
        definition.sample_rate,
        {},
        authored if authored is not None else graph,
        effect_graph=definition.native_graph,
        patch_binding_order=[b.name for b in graph.bindings]
        if authored is not None
        else None,
    )
    bank, _, transforms = synth._prepare_native_generators(
        definition.sample_rate,
        1,
        graph,
        prepared,
        definition.tempo_map,
    )
    runtime.set_effect_generators(
        bank,
        [*prepared[18][1:], transforms],
        route_order=prepared[23],
    )


def native_live_actions(
    definition: PreparedEffects,
    actions: list[audio_effects.EffectAction],
    start: int,
    end: int,
) -> np.ndarray:
    """Encode one ordered block of portable effect actions for `LiveRuntime`."""
    try:
        return definition.native_graph.encode_actions(
            [a.model_dump_json() for a in actions], start, end
        )
    except IndexError as error:
        raise EngineError(str(error)) from error


def serial_graph(
    scope: audio_effects.AttachmentScope,
    input: audio_effects.GraphInput,
    processors: list[audio_effects.Processor],
    maximum_block_frames: int,
    owner: str | None = None,
) -> audio_effects.EffectGraph:
    """Normalize single-input processors into the canonical graph model."""
    connections: list[audio_effects.Connection] = []
    source: audio_effects.AudioSource = audio_effects.InputSource(input=input.name)
    for processor in processors:
        if audio_effects.processor_ports(processor) != {"input"}:
            raise EngineError("Serial shorthand requires one-input processors")
        connections.append(
            audio_effects.Connection(
                processor=processor.name, port="input", source=source
            )
        )
        source = audio_effects.ProcessorSource(processor=processor.name)
    return audio_effects.EffectGraph(
        scope=scope,
        owner=owner,
        inputs=[input],
        processors=processors,
        connections=connections,
        output=source,
        maximum_block_frames=maximum_block_frames,
    )


def _equalizer_width(band: processing.EqualizerBand) -> tuple[str, float]:
    if band.bandwidth_octaves is not None:
        return "bandwidth_octaves", band.bandwidth_octaves
    assert band.resonance is not None
    return "resonance", band.resonance


def _initial_state(
    processor: audio_effects.Processor,
    channels: int,
    sample_rate: int,
    impulse: convolution.PreparedConvolution | None,
) -> ProcessorState:
    values = (
        {}
        if isinstance(
            processor,
            (
                audio_effects.ChannelMatrix,
                audio_effects.Convolution,
                audio_effects.Mixer,
                audio_effects.Crossfader,
                audio_effects.Follower,
                audio_effects.PitchTracker,
                audio_effects.MultibandCompressor,
            ),
        )
        else {"mix": processor.mix}
    )
    filter_states: list[filters.FilterState] = []
    if isinstance(processor, audio_effects.DynamicEQ):
        values.update(
            {
                n: getattr(processor, n)
                for n in (
                    "center_hz",
                    "q",
                    "threshold_db",
                    "ratio",
                    "knee_db",
                    "attack_seconds",
                    "release_seconds",
                    "maximum_cut_db",
                )
            }
        )
        filter_states = filters.initial_states(
            [dynamic_eq.band_definition(processor)], channels
        )
    elif isinstance(processor, audio_effects.MultibandCompressor):
        values.update(
            {
                f"{b}-{p}": float(v)
                for b in ("low", "mid", "high")
                for p, v in getattr(processor, b).model_dump().items()
            }
        )
    elif isinstance(processor, audio_effects.TransientShaper):
        values.update(
            attack_gain_db=processor.attack_gain_db,
            sustain_gain_db=processor.sustain_gain_db,
        )
    elif isinstance(processor, audio_effects.Limiter):
        values.update(
            ceiling_db=processor.ceiling_db, release_seconds=processor.release_seconds
        )
    elif isinstance(processor, audio_effects.OctaveDivider):
        values.update(
            threshold=processor.threshold,
            attack_seconds=processor.attack_seconds,
            release_seconds=processor.release_seconds,
        )
    elif isinstance(processor, audio_effects.Bitcrusher):
        values.update(bits=processor.bits, hold_frames=processor.hold_frames)
    elif isinstance(processor, audio_effects.Follower):
        values.update(
            attack_seconds=processor.attack_seconds,
            release_seconds=processor.release_seconds,
        )
        if processor.sample_and_hold:
            values["hold_command"] = 0.0
    elif isinstance(processor, audio_effects.PitchTracker):
        if processor.sample_and_hold:
            values["hold_command"] = 0.0
    elif isinstance(processor, audio_effects.Mixer):
        values.update(
            {
                f"{i.name}-{p}": float(getattr(i, p))
                for i in processor.inputs
                for p in ("gain_db", "muted", "solo")
            }
        )
    elif isinstance(processor, audio_effects.Crossfader):
        values["position"] = processor.position
    elif isinstance(processor, audio_effects.Gain):
        values["gain_db"] = processor.gain_db
    elif isinstance(processor, audio_effects.CapturedBuffer):
        if processor.mode == "scrub":
            values["position"] = processor.position
    elif isinstance(processor, audio_effects.FrequencyShifter):
        values["shift_hz"] = processor.shift_hz
    elif isinstance(processor, audio_effects.Waveshaper):
        values.update(
            drive=processor.drive,
            bias=processor.bias,
            output_gain_db=processor.output_gain_db,
        )
    elif isinstance(processor, audio_effects.Phaser):
        values.update(
            center_hz=processor.center_hz,
            depth_cents=processor.depth_cents,
            sweep=processor.sweep,
            feedback=processor.feedback,
        )
    elif isinstance(processor, audio_effects.Highpass):
        values["cutoff_hz"] = processor.cutoff_hz
    elif isinstance(processor, audio_effects.Gate):
        values.update(
            threshold_db=processor.threshold_db,
            hysteresis_db=processor.hysteresis_db,
            hold_seconds=processor.hold_seconds,
            attack_seconds=processor.attack_seconds,
            release_seconds=processor.release_seconds,
        )
    elif isinstance(processor, audio_effects.Expander):
        values.update(
            threshold_db=processor.threshold_db,
            ratio=processor.ratio,
            attack_seconds=processor.attack_seconds,
            release_seconds=processor.release_seconds,
        )
    elif isinstance(processor, audio_effects.Compressor):
        values.update(
            threshold_db=processor.threshold_db,
            ratio=processor.ratio,
            knee_db=processor.knee_db,
            attack_seconds=processor.attack_seconds,
            release_seconds=processor.release_seconds,
            makeup_db=processor.makeup_db,
        )
    elif isinstance(processor, audio_effects.Reverb):
        values.update(
            predelay_seconds=processor.predelay_seconds,
            decay_seconds=processor.decay_seconds,
            damping_hz=processor.damping_hz,
        )
    elif isinstance(processor, audio_effects.Filter):
        filter_states = filters.initial_states(processor.filters, channels)
        for definition in processor.filters:
            values[f"{definition.name}-cutoff_hz"] = definition.cutoff_hz
            values[f"{definition.name}-q"] = definition.q
    elif isinstance(processor, audio_effects.Equalizer):
        filter_states = filters.initial_states([], channels, len(processor.bands))
        for band in processor.bands:
            width_name, width = _equalizer_width(band)
            values[f"{band.name}-frequency_hz"] = band.frequency_hz
            values[f"{band.name}-gain_db"] = band.gain_db
            values[f"{band.name}-{width_name}"] = width
    elif isinstance(processor, audio_effects.SpectralMorph):
        values["morph"] = processor.morph
    elif isinstance(processor, audio_effects.Granulator):
        values.update(
            duration_seconds=processor.duration_seconds,
            density_hz=processor.density_hz,
            lookback_seconds=processor.lookback_seconds,
            playback_ratio=processor.playback_ratio,
            position_jitter_seconds=processor.position_jitter_seconds,
        )
    elif isinstance(processor, audio_effects.ResonantDelay):
        values["decay_seconds"] = processor.decay_seconds
    elif isinstance(processor, (audio_effects.TapDelay, audio_effects.MatrixDelay)):
        values.update(
            delay_seconds=processor.delay_seconds,
            feedback=processor.feedback,
        )
        if processor.damping_hz is not None:
            values["damping_hz"] = processor.damping_hz
    elif isinstance(processor, audio_effects.ModulatedDelay):
        values.update(
            base_delay_seconds=processor.base_delay_seconds,
            depth_seconds=processor.depth_seconds,
            rate_hz=processor.rate_hz,
            feedback=processor.feedback,
        )
    return ProcessorState(
        parameters={
            name: ParameterRamp(at=0, start=value, target=value, duration=0)
            for name, value in values.items()
        },
        bypass=ParameterRamp(at=0, start=1, target=1, duration=0),
        filter_states=filter_states,
        multiband=multiband.initial_state(channels)
        if isinstance(processor, audio_effects.MultibandCompressor)
        else None,
        transient=TransientState()
        if isinstance(processor, audio_effects.TransientShaper)
        else None,
        limiter=limiter.initial_state(
            audio_effects.processor_latency(processor, sample_rate), channels
        )
        if isinstance(processor, audio_effects.Limiter)
        else None,
        octave=octave.initial_state(channels)
        if isinstance(processor, audio_effects.OctaveDivider)
        else None,
        bitcrusher=BitcrusherState(held=[0.0] * channels)
        if isinstance(processor, audio_effects.Bitcrusher)
        else None,
        convolution=convolution.initial_state(impulse) if impulse is not None else None,
        gate=GateState() if isinstance(processor, audio_effects.Gate) else None,
        waveshaper=waveshaper.initial_state(channels)
        if isinstance(processor, audio_effects.Waveshaper)
        else None,
        rectifier=[[0.0] * rectifier.STATE_WIDTH for _ in range(channels)]
        if isinstance(processor, audio_effects.Rectifier)
        else None,
        lofi=[[0.0] * lofi.STATE_WIDTH for _ in range(channels)]
        if isinstance(processor, audio_effects.Lofi)
        else None,
        auto_pan_phase=0.0 if isinstance(processor, audio_effects.AutoPan) else None,
        sympathetic_strings=[
            [0.0] * sympathetic_strings.STATE_WIDTH
            for _ in range(processor.count if processor.wet else 0)
        ]
        if isinstance(processor, audio_effects.SympatheticStrings)
        else None,
        oversampled_compressor=[
            [0.0] * oversampled_compressor.STATE_WIDTH for _ in range(channels)
        ]
        if isinstance(processor, audio_effects.OversampledCompressor)
        else None,
        oversampled_gate=[[0.0] * oversampled_gate.STATE_WIDTH for _ in range(channels)]
        if isinstance(processor, audio_effects.OversampledGate)
        else None,
        peak_follower_limiter=[
            [0.0] * peak_follower_limiter.STATE_WIDTH for _ in range(channels)
        ]
        if isinstance(processor, audio_effects.PeakFollowerLimiter)
        else None,
        frequency_shifter=frequency_shifter.initial_state(channels)
        if isinstance(processor, audio_effects.FrequencyShifter)
        else None,
        captured_buffer=captured_buffer.initial_state(
            captured_buffer.window_frames(processor.window_seconds, sample_rate),
            channels,
        )
        if isinstance(processor, audio_effects.CapturedBuffer)
        else None,
        looper=LooperState(
            samples=[
                [0.0] * channels
                for _ in range(
                    looper.recording_frames(
                        processor.maximum_recording_seconds, sample_rate
                    )
                )
            ]
        )
        if isinstance(processor, audio_effects.Looper)
        else None,
        spectral_freeze=spectral_freeze.initial_state(channels)
        if isinstance(processor, audio_effects.SpectralFreeze)
        else None,
        spectral_blur=spectral_blur.initial_state(channels, processor.time_hops)
        if isinstance(processor, audio_effects.SpectralBlur)
        else None,
        spectral_delay=spectral_delay.initial_state(channels, processor.bands)
        if isinstance(processor, audio_effects.SpectralDelay)
        else None,
        spectral_morph=spectral_morph.initial_state(channels)
        if isinstance(processor, audio_effects.SpectralMorph)
        else None,
        click_reducer=ClickReducerState(
            previous=[0.0] * channels, center=[0.0] * channels
        )
        if isinstance(processor, audio_effects.ClickReducer)
        else None,
        spectral_denoiser=spectral_transform.initial_state(channels)
        if isinstance(processor, audio_effects.SpectralDenoiser)
        else None,
        pitch_tracker=PitchTrackerState()
        if isinstance(processor, audio_effects.PitchTracker)
        else None,
        phaser=PhaserState(
            stages=[[0.0] * channels for _ in range(6)], feedback=[0.0] * channels
        )
        if isinstance(processor, audio_effects.Phaser)
        else None,
        highpass=HighpassState(memory=[0.0] * channels)
        if isinstance(processor, audio_effects.Highpass)
        else None,
        resonant_delay=ResonantDelayState(
            history=[
                [0.0] * channels
                for _ in range(
                    resonant.tuning(
                        processor.frequency_hz, processor.damping_hz, sample_rate
                    )[0]
                )
            ],
            tuning=HighpassState(memory=[0.0] * channels),
            damping=HighpassState(memory=[0.0] * channels),
        )
        if isinstance(processor, audio_effects.ResonantDelay)
        else None,
        mixer=mixer.initial_state(
            [i.muted for i in processor.inputs], [i.solo for i in processor.inputs]
        )
        if isinstance(processor, audio_effects.Mixer)
        else None,
        granulator=(
            GranulatorState()
            if isinstance(processor, audio_effects.Granulator)
            else None
        ),
        tap_delay=(
            TapDelayState(
                damping=HighpassState(memory=[0.0] * channels)
                if processor.damping_hz is not None
                else None,
                heads=[
                    DelayHead(
                        delay_frames=max(1.0, processor.delay_seconds * sample_rate),
                        gain=1.0,
                        active=True,
                    ),
                    *[DelayHead() for _ in range(processor.retime_fade_frames)],
                ],
                history=[
                    [0.0] * channels
                    for _ in range(
                        max(1, ceil(processor.maximum_delay_seconds * sample_rate))
                    )
                ],
            )
            if isinstance(
                processor, (audio_effects.TapDelay, audio_effects.MatrixDelay)
            )
            else None
        ),
        modulated_delay=(
            ModulatedDelayState(
                history=[
                    [0.0] * channels
                    for _ in range(
                        max(1, ceil(processor.maximum_delay_seconds * sample_rate))
                    )
                ]
            )
            if isinstance(processor, audio_effects.ModulatedDelay)
            else None
        ),
        reverb=(
            ReverbState(
                predelay=TapDelayState(
                    heads=[
                        DelayHead(
                            delay_frames=processor.predelay_seconds * sample_rate,
                            gain=1.0,
                            active=True,
                        ),
                        *[
                            DelayHead(delay_frames=0)
                            for _ in range(processor.retime_fade_frames)
                        ],
                    ],
                    history=[
                        [0.0, 0.0]
                        for _ in range(
                            ceil(processor.maximum_predelay_seconds * sample_rate) + 1
                        )
                    ],
                ),
                lines=[
                    [0.0] * n for n in audio_effects.reverb_delay_frames(sample_rate)
                ],
                writes=[0] * 8,
                damping=[0.0] * 8,
            )
            if isinstance(processor, audio_effects.Reverb)
            else None
        ),
    )


def _processor(graph: audio_effects.EffectGraph, name: str) -> audio_effects.Processor:
    return next(p for p in graph.processors if p.name == name)


def _mix(dry: np.ndarray, wet: np.ndarray, mix: float) -> np.ndarray:
    return (1 - mix) * dry + mix * wet


def _control_delay(value: float, state: ControlDelayState) -> float:
    previous = state.history[state.write]
    state.history[state.write] = value
    state.write = (state.write + 1) % len(state.history)
    return previous


def _capture_grain(
    history: list[list[float]],
    history_start: int,
    start: float,
    ratio: float,
    frames: int,
    freeze_crossfade_frames: int | None = None,
) -> list[list[float]] | None:
    if not history:
        return None
    positions = start + np.arange(frames) * ratio
    values = np.asarray(history)
    if freeze_crossfade_frames is not None:
        crossfade = min(freeze_crossfade_frames, (len(history) - 1) // 2)
        period = len(history) - crossfade
        offsets = np.remainder(positions - history_start, period)
        lower = np.floor(offsets).astype(np.int64)
        upper = (lower + 1) % period
        fraction = offsets - lower
        first = _frozen_history_values(values, lower, period, crossfade)
        second = _frozen_history_values(values, upper, period, crossfade)
        return (first + (second - first) * fraction[:, None]).tolist()
    lower = np.floor(positions).astype(np.int64)
    upper = lower + 1
    if lower[0] < history_start or upper[-1] >= history_start + len(history):
        return None
    fraction = positions - lower
    first = values[lower - history_start]
    second = values[upper - history_start]
    return (first + (second - first) * fraction[:, None]).tolist()


def _frozen_history_values(
    history: np.ndarray, offsets: np.ndarray, period: int, crossfade: int
) -> np.ndarray:
    output = history[offsets].copy()
    mask = offsets < crossfade
    if np.any(mask):
        weight = offsets[mask] / crossfade
        output[mask] = (1 - weight[:, None]) * history[period + offsets[mask]] + weight[
            :, None
        ] * history[offsets[mask]]
    return output


def _channel_phase_offsets(
    processor: audio_effects.ModulatedDelay, channels: int
) -> np.ndarray:
    if not processor.channel_phase_offsets:
        return np.zeros(channels)
    if len(processor.channel_phase_offsets) != channels:
        raise EngineError("Modulated delay phase offsets must match output channels")
    return np.asarray(processor.channel_phase_offsets)


def _delay_read(state: DelayState, delay_frames: float, channel: int) -> float:
    whole = floor(delay_frames)
    fraction = delay_frames - whole
    index = (state.write - whole) % len(state.history)
    older = (index - 1) % len(state.history)
    return (1 - fraction) * state.history[index][channel] + fraction * state.history[
        older
    ][channel]


def _retime_delay(state: TapDelayState, delay_frames: float, fade_frames: int) -> None:
    current = state.heads[state.current]
    current.gain = max(
        0.0,
        1
        - sum(
            h.gain for i, h in enumerate(state.heads) if h.active and i != state.current
        ),
    )
    if current.delay_frames == delay_frames:
        return
    current.remaining = fade_frames
    current.step = current.gain / fade_frames
    index = next((i for i, h in enumerate(state.heads) if not h.active), None)
    if index is None:
        raise EngineError("Tap retiming exceeds prepared read-head capacity")
    state.current = index
    state.heads[index] = DelayHead(delay_frames=delay_frames, active=True)


def _advance_heads(state: TapDelayState) -> None:
    for i, head in enumerate(state.heads):
        if not head.active or i == state.current:
            continue
        head.remaining -= 1
        if head.remaining == 0:
            head.active, head.gain = False, 0.0
        else:
            head.gain = max(0.0, head.gain - head.step)


def _tap_read(state: TapDelayState, channels: int) -> np.ndarray:
    return np.array(
        [
            sum(
                h.gain * _delay_read(state, h.delay_frames, c)
                for h in state.heads
                if h.active
            )
            for c in range(channels)
        ]
    )


def _reverb_coefficients(
    decay: float, damping_hz: float, sample_rate: int, lengths: list[int]
) -> tuple[float, list[float]]:
    a = exp(-2 * np.pi * damping_hz / sample_rate)
    gains = [pow(10, -3 * n / (sample_rate * decay)) for n in lengths]
    if not 0 <= a < 1 or any(not 0 <= g < 1 for g in gains):
        raise ValueError("Unrepresentable reverb decay or damping")
    return a, gains


def _delay_waveform(waveform: Waveform, phase: np.ndarray) -> np.ndarray:
    if waveform == Waveform.sine:
        return np.sin(2 * np.pi * phase)
    if waveform == Waveform.square:
        return np.where(phase < 0.5, 1.0, -1.0)
    if waveform == Waveform.parabolic:
        return parabolic_wave(phase)
    return np.where(phase < 0.5, 4 * phase - 1, 3 - 4 * phase)
