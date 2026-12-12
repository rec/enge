from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np

from .convolution import NativeConvolutionPlan
from .effect_controls import EffectControlPlan

class SynthRuntimeSnapshot: ...

def prepare_hold_frames(seconds: str, sample_rate: int) -> tuple[int, int]: ...

class PreparedEffectGraph:
    def __init__(self, document: str, *, max_records: int = 10000) -> None: ...
    def topology(
        self, sample_rate: int
    ) -> tuple[list[str], dict[str, list[str]], list[str], dict[str, int]]: ...
    def parameter_slots(self) -> dict[str, dict[str, int]]: ...
    def control_plan(self) -> EffectControlPlan: ...
    def encode_actions(
        self,
        documents: list[str],
        start: int,
        end: int,
    ) -> np.ndarray: ...

class MidiHeldNotes:
    def __init__(self, source: str, limit: int) -> None: ...
    def source(self) -> str: ...
    def stopped(self) -> bool: ...
    def note_on(
        self, channel: int, key: int, velocity: int, bindings: PreparedMidiBindings
    ) -> tuple[str, float, float]: ...
    def note_off(self, channel: int, key: int, oldest: bool) -> str: ...
    def report_loss(self) -> None: ...
    def restart(self) -> None: ...
    def finish(self) -> None: ...

class PreparedFm:
    def __init__(
        self, document: str, rate: float, *, max_records: int = 10000
    ) -> None: ...
    @property
    def carrier_index(self) -> int: ...

class PatchDeclarations: ...
class ValidatedGenerator: ...

def prepare_modulation(
    sample_rate: float,
    context: str,
    generators: list[tuple[str, str]],
    targets: Sequence[tuple[str, str, int, float | None, float, float]],
    *,
    sound_settings: str | None = None,
    sampler_settings: bool = False,
    fm: PreparedFm | None = None,
    effect_graph: PreparedEffectGraph | None = None,
    patch_binding_order: list[str] | None = None,
    max_records: int = 10000,
) -> tuple[
    np.ndarray,
    list[tuple[int, int]],
    list[float],
    dict[str, list[int]],
    list[str],
    list[str],
    np.ndarray,
    list[ValidatedGenerator],
    dict[str, int],
    dict[str, int],
    list[ValidatedGenerator],
    list[tuple[int, int, bool, int | None]],
    dict[str, int],
    set[str],
    np.ndarray,
    list[tuple[ValidatedGenerator, int | None, int]],
    dict[str, int],
    list[tuple[int, str, int, str, int, int, int, int, tuple[int, int]]],
    list[list[tuple[int, list[tuple[float, float]]]]],
    dict[int, str],
    PatchDeclarations,
    tuple[list[int], list[int], list[int]],
    list[tuple[int, int, int]],
    list[tuple[int, int]],
    list[tuple[int, str, list[float], float, float, float | None, str | None]],
]: ...

class RubberBandLiveShifter:
    def __init__(self, sample_rate: int, channels: int, pitch: float) -> None: ...
    @property
    def block_size(self) -> int: ...
    @property
    def start_delay(self) -> int: ...
    def shift(self, audio: np.ndarray) -> np.ndarray: ...

class RubberBandRealtimeStretcher:
    def __init__(
        self,
        sample_rate: int,
        channels: int,
        ratio: float,
        pitch: float,
        max_block_frames: int,
    ) -> None: ...
    @property
    def start_delay(self) -> int: ...
    def process(
        self, audio: np.ndarray, final_block: bool, max_output_frames: int | None = None
    ) -> np.ndarray: ...

def rubberband_stretch(audio: np.ndarray, ratio: float, pitch: float) -> np.ndarray: ...

class LiveRuntimeSnapshot:
    @property
    def frame(self) -> int: ...

def prepare_sympathetic_strings(rate: float, count: int) -> list[list[float]]: ...

class HysteresisKernel:
    def __init__(
        self, rate: float, input_gain: float, depth: float, tone: float, stages: int
    ) -> None: ...
    @property
    def state_width(self) -> int: ...
    def process(
        self, source: list[float], memory: list[list[float]], ended: bool
    ) -> tuple[list[float], list[list[float]], bool]: ...

class PlateReverb:
    def __init__(self, rate: float, values: tuple[float, ...]) -> None: ...
    def advance(self, source: list[float], ended: bool) -> tuple[list[float], bool]: ...
    def export_state(self) -> tuple[int, list[float], list[list[float]]]: ...
    def import_state(
        self, memory: tuple[int, list[float], list[list[float]]]
    ) -> None: ...

class EffectRuntime:
    def __init__(
        self,
        kinds: list[int],
        sources: np.ndarray,
        parameters: np.ndarray,
        output_source: int,
        filters: np.ndarray,
        granulators: np.ndarray,
        tap_delays: np.ndarray,
        modulated_delays: np.ndarray,
        widths: list[int],
        main_input: int,
        tail_thresholds: list[float],
        port_names: list[list[str]],
        control_plan: EffectControlPlan,
        impulses: NativeConvolutionPlan,
        rate: float,
        *,
        maximum_block_frames: int = 1,
    ) -> None: ...
    def set_effect_generators(
        self,
        generators: GeneratorBank,
        maps: list[list[tuple[int, list[tuple[float, float]]]]],
        *,
        route_order: list[tuple[int, int]] | None = None,
    ) -> None: ...
    def render_block(
        self,
        start: int,
        inputs: list[np.ndarray],
        actions: np.ndarray,
        stopped: bool,
    ) -> tuple[np.ndarray, int | None]: ...
    def export_state(self) -> list[dict[str, object]]: ...
    def export_generator_state(self) -> str | None: ...
    def import_state(
        self,
        values: list[dict[str, object]],
        frame: int,
        ramps: list[tuple[int, int, float, float, int, int]],
        ended: list[int | None],
        stopped_at: int | None,
        generator_state: str | None = None,
    ) -> None: ...

class LiveRuntime:
    def __init__(
        self,
        runtimes: list[SynthRuntime],
        maximum_block_frames: int,
        action_capacity: int,
        batch_capacity: int,
    ) -> None: ...
    @staticmethod
    def empty(
        rate: float,
        channels: int,
        maximum_block_frames: int,
        action_capacity: int,
    ) -> LiveRuntime: ...
    def set_effect_graph(
        self,
        kinds: list[int],
        sources: np.ndarray,
        parameters: np.ndarray,
        output_source: int,
        filters: np.ndarray,
        granulators: np.ndarray,
        tap_delays: np.ndarray,
        modulated_delays: np.ndarray,
        widths: list[int],
        main_input: int,
        tail_thresholds: list[float],
        port_names: list[list[str]],
        control_plan: EffectControlPlan,
        impulses: NativeConvolutionPlan,
        batch_capacity: int,
        input_routes: list[list[int]] | None = None,
        *,
        sampler_bus: tuple[
            str,
            int,
            tuple[int, int],
            list[tuple[int, float]],
            list[tuple[int, int, float]],
        ]
        | None = None,
    ) -> None: ...
    def submit_effects(self, actions: np.ndarray) -> None: ...
    def attach_instrument(
        self, slots: list[int], buses: list[int], identity: str, delay: int
    ) -> None: ...
    def set_mix_latency(self, frames: int) -> None: ...
    def submit_block(
        self,
        sources: dict[int, np.ndarray],
        effects: np.ndarray | None,
        instruments: dict[int, np.ndarray] | None = None,
    ) -> None: ...
    @property
    def effects_drained(self) -> bool: ...
    def set_effect_generators(
        self,
        generators: GeneratorBank,
        maps: list[list[tuple[int, list[tuple[float, float]]]]],
        *,
        route_order: list[tuple[int, int]] | None = None,
    ) -> None: ...
    def active_slots(self, source: int) -> list[bool]: ...
    def modular_faults(self, source: int) -> list[tuple[int, str]]: ...
    def active_contexts(self, source: int) -> list[bool]: ...
    def set_sample_controls(
        self,
        source: int,
        controls: np.ndarray,
        smoothing: list[tuple[int, int]],
        parameters: list[float],
        maps: list[tuple[int, list[tuple[float, float]]]],
        context_capacity: int,
        crossfades: list[tuple[bool, bool]],
        filters: list[tuple[int, int, int, bool, float, float]],
        equalizer: list[tuple[int, int, int, int, str]] | None = None,
        *,
        spatial: tuple[str, list[tuple[int, int]]] | None = None,
        spatial_pair_start: int = 0,
        oscillator_pair: tuple[int, int] | None = None,
        modal_bank: tuple[str, int] | None = None,
        lfo_parameter_count: int = 0,
        named_stage_controls: int = 0,
        callback_controls: list[
            tuple[int, str, list[float], float, float, float | None, str | None]
        ]
        | None = None,
    ) -> None: ...
    def set_sample_generators(
        self,
        source: int,
        generators: GeneratorBank,
        maps: list[list[tuple[int, list[tuple[float, float]]]]],
        lfo_parameters: list[tuple[int, int | None, int | None]] | None = None,
        route_depth_parameters: list[tuple[int, int, int]] | None = None,
        *,
        route_order: list[tuple[int, int]] | None = None,
    ) -> None: ...
    def add_sample(
        self,
        traversal: SampleTraversal,
        routes: np.ndarray,
        envelope: str,
        minimum_hold_frames: float,
        voices: int,
        batch_capacity: int,
        filters: tuple[list[int], np.ndarray, np.ndarray],
        filter_after_amplitude: bool,
        *,
        max_records: int = 10000,
        direct_gain: float = 1.0,
        stage_controls: tuple[int, list[str]] | None = None,
    ) -> int: ...
    def add_generated_sample(
        self,
        source: str,
        reference_hz: float | None,
        routes: np.ndarray,
        envelope: str,
        voices: int,
        batch_capacity: int,
        filters: tuple[list[int], np.ndarray, np.ndarray],
        filter_after_amplitude: bool,
        *,
        max_records: int = 10000,
        direct_gain: float = 1.0,
        stage_controls: tuple[int, list[str]] | None = None,
        wavetable: Wavetable | None = None,
        scan_target: int | None = None,
        residual: tuple[np.ndarray, int] | None = None,
        grains: tuple[np.ndarray, int, int, int] | None = None,
    ) -> int: ...
    def submit(self, source: int, actions: np.ndarray) -> None: ...
    def process_into(
        self, output: np.ndarray, inputs: Sequence[np.ndarray] | None = ...
    ) -> None: ...
    def snapshot(self) -> LiveRuntimeSnapshot: ...
    def validate_snapshot(self, snapshot: LiveRuntimeSnapshot) -> None: ...
    def restore(self, snapshot: LiveRuntimeSnapshot) -> None: ...
    def failed(self) -> bool: ...

class GeneratorBank:
    def append(
        self, other: GeneratorBank, parameters: list[int]
    ) -> tuple[int, int, int, int]: ...
    def __init__(
        self,
        rate: float,
        slots: int,
        parameter_count: int,
        lfo_routes: np.ndarray,
        lfo_documents: Sequence[str | ValidatedGenerator],
        envelope_documents: Sequence[str | ValidatedGenerator],
        envelope_routes: list[tuple[int, int, bool, int | None]],
        *,
        max_records: int = 10000,
        stage_controls: dict[str, int] | None = None,
    ) -> None: ...
    def set_beat_clock(self, document: str, *, max_records: int = 10000) -> None: ...
    def set_staged_envelfos(
        self,
        inputs: Sequence[tuple[str | ValidatedGenerator, int | None, int]],
        connections: list[
            tuple[int, str, int, str, int, int, int, int, tuple[int, int]]
        ],
        *,
        max_records: int = 10000,
    ) -> None: ...
    def set_envelfo_state_owners(
        self, lfos: list[int], envelopes: list[int], stages: list[int]
    ) -> None: ...
    def configure_patches(
        self,
        declarations: PatchDeclarations,
        slots: tuple[dict[str, int], dict[str, int], dict[str, int]],
    ) -> tuple[
        list[tuple[tuple[str, str], int]],
        list[tuple[int, list[tuple[float, float]]]],
    ]: ...

class ModularPatch:
    def __init__(
        self, document: str, rate: int, key: int, tables: dict[int, Wavetable]
    ) -> None: ...
    def snapshot(self) -> ModularPatch: ...
    def start_voice(self, key: int) -> ModularPatch: ...
    def fault(self) -> str | None: ...
    def fault_frame(self) -> int | None: ...
    def advance_into(self, inputs: np.ndarray, outputs: np.ndarray) -> None: ...

class SynthRuntime:
    def set_modular(self, document: str, tables: dict[int, Wavetable]) -> None: ...
    def modular_faults(self) -> list[tuple[int, str]]: ...
    def set_route_maps(
        self, kind: int, maps: list[tuple[int, list[tuple[float, float]]]]
    ) -> None: ...
    def set_route_order(self, order: list[tuple[int, int]]) -> None: ...
    def __init__(
        self,
        rate: float,
        waveform: int,
        duty: float,
        routes: np.ndarray,
        envelope: str,
        minimum_hold_frames: tuple[int, int],
        controls: np.ndarray,
        control_smoothing: list[tuple[int, int]],
        generators: GeneratorBank,
        filters: np.ndarray,
        parameters: list[float],
        context_capacity: int,
        filter_after_amplitude: bool = False,
        *,
        max_records: int = 10000,
    ) -> None: ...
    @staticmethod
    def fm(
        rate: float,
        routes: np.ndarray,
        carrier_envelope: str,
        mod_envelope: str,
        phase_offsets: list[float],
        minimum_hold_frames: tuple[int, int],
        controls: np.ndarray,
        control_smoothing: list[tuple[int, int]],
        generators: GeneratorBank,
        filters: np.ndarray,
        parameters: list[float],
        context_capacity: int,
        filter_after_amplitude: bool = False,
        *,
        max_records: int = 10000,
    ) -> SynthRuntime: ...
    @staticmethod
    def fm_graph(
        routes: np.ndarray,
        graph: PreparedFm,
        minimum_hold_frames: tuple[int, int],
        controls: np.ndarray,
        control_smoothing: list[tuple[int, int]],
        generators: GeneratorBank,
        filters: np.ndarray,
        parameter_definitions: list[float],
        context_capacity: int,
        filter_after_amplitude: bool = False,
    ) -> SynthRuntime: ...
    @staticmethod
    def noise(
        rate: float,
        routes: np.ndarray,
        envelope: str,
        minimum_hold_frames: tuple[int, int],
        controls: np.ndarray,
        control_smoothing: list[tuple[int, int]],
        generators: GeneratorBank,
        filters: np.ndarray,
        parameters: list[float],
        context_capacity: int,
        filter_after_amplitude: bool = False,
        *,
        max_records: int = 10000,
        noise: str = "white",
        modal_bank: str | None = None,
    ) -> SynthRuntime: ...
    def process(
        self, frames: int, cutoff_hz: float, q: float, gain_db: float
    ) -> np.ndarray: ...
    def process_actions(
        self,
        frames: int,
        cutoff_hz: float,
        q: float,
        gain_db: float,
        actions: np.ndarray,
    ) -> np.ndarray: ...
    def process_into(
        self, output: np.ndarray, cutoff_hz: float, q: float, gain_db: float
    ) -> None: ...
    def process_actions_into(
        self,
        output: np.ndarray,
        cutoff_hz: float,
        q: float,
        gain_db: float,
        actions: np.ndarray,
        action_count: int,
    ) -> None: ...
    def active_slots(self) -> list[bool]: ...
    def active_contexts(self) -> list[bool]: ...
    def snapshot(self) -> SynthRuntimeSnapshot: ...
    def restore(self, snapshot: SynthRuntimeSnapshot) -> None: ...

def sample_callback_control(
    curve: tuple[list[float], float, float],
    rate: int,
    initial: float,
    events: list[tuple[int, float]],
    previous: tuple[float, float, float] | None,
    frames: int,
) -> tuple[np.ndarray, tuple[float, float, float]]: ...
def sample_control_ramp(
    state: str, start: int, frames: int, rate: int
) -> np.ndarray: ...
def initial_control_ramp(
    declaration: str,
    at: tuple[int, int],
    smoothing: tuple[int, int],
    value: float | None = None,
) -> str: ...
def apply_control_ramp(
    declaration: str,
    state: str,
    at: tuple[int, int],
    ordinal: int,
    value: float,
) -> str: ...

class PreparedTempoMap:
    def __init__(self, document: str) -> None: ...
    def beat_at(self, seconds: tuple[int, int]) -> tuple[int, int]: ...
    def elapsed_beats(
        self, start: tuple[int, int], end: tuple[int, int]
    ) -> tuple[int, int]: ...
    def time_for_elapsed_beat(
        self, beat: tuple[int, int]
    ) -> tuple[int, int] | None: ...

class PreparedModulation:
    def __init__(self, document: str) -> None: ...
    def evaluate(
        self,
        signals: dict[str, np.ndarray],
        frames: int,
        defaults: dict[tuple[str, str], np.ndarray] | None = None,
        *,
        route_scales: dict[str, np.ndarray] | None = None,
    ) -> dict[tuple[str, str], np.ndarray]: ...

class PreparedSampleEqualizer:
    def __init__(self, slot: str, common: str, rate: int) -> None: ...
    def resolve(
        self,
        slot: dict[tuple[str, str], np.ndarray],
        common: dict[tuple[str, str], np.ndarray],
        frames: int,
    ) -> np.ndarray | None: ...

class PreparedFilterParameters:
    def __init__(self, document: str, rate: int) -> None: ...
    def stage_layout(self) -> tuple[list[int], list[int]]: ...
    def resolve(
        self, frames: int, values: np.ndarray | None = None, start: int = 0
    ) -> np.ndarray: ...
    def resolve_processing(
        self,
        values: dict[tuple[str, str], np.ndarray],
        tuning_default: float,
        start: int,
        frames: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

def render_filters(
    samples: np.ndarray,
    rate: float,
    filters: tuple[list[int], np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]: ...
def prepare_envelope_spans(
    document: str,
    position: tuple[
        int, float, tuple[tuple[int, int], tuple[int, int], tuple[int, int]], bool
    ],
    start: int,
    frames: int,
    sample_rate: int,
) -> np.ndarray: ...
def sample_modulation_envelope(
    document: str,
    position: tuple[
        int, float, tuple[tuple[int, int], tuple[int, int], tuple[int, int]], bool
    ],
    start: int,
    frames: int,
    sample_rate: int,
    tempo: PreparedTempoMap | None = None,
) -> np.ndarray: ...
def render_lfo(
    document: str,
    position: tuple[
        tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int], int, bool
    ],
    start: int,
    frames: int,
    sample_rate: int,
    interval: int,
    tempo: PreparedTempoMap | None = None,
) -> np.ndarray: ...
def render(
    waveform: int,
    duty: float,
    rate: float,
    prepared_gain: float,
    frequencies: np.ndarray,
    states: np.ndarray,
    gains: np.ndarray,
    envelope: np.ndarray,
    routes: np.ndarray,
    frames: int,
    filters: tuple[list[int], np.ndarray, np.ndarray] | None = None,
    filter_after_amplitude: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

class SampleBuffer:
    def __init__(self, samples: np.ndarray) -> None: ...

class SamplePitchMapping:
    def __init__(self, document: str) -> None: ...
    def pitch_ratio(
        self, pitch_hz: float | None, tuning_cents: float, variation_cents: float
    ) -> float: ...

class SampleCrossfades:
    def __init__(self, documents: list[str]) -> None: ...
    def onset_gain(
        self,
        key: int | None,
        velocity: float,
        volume_db: tuple[float, float, float],
        apply_note_fades: bool,
    ) -> float: ...
    def control_routes(
        self, declarations: str, sample_rate: int
    ) -> list[
        tuple[
            str,
            Literal["instrument", "part", "trigger"],
            list[float],
            tuple[int, int],
            tuple[float, float],
            tuple[bool, bool],
        ]
    ]: ...
    def control_weights(self, index: int, values: np.ndarray) -> np.ndarray: ...

def prepare_sample_regions(
    document: str,
    selected: str,
    decoded_shapes: dict[str, list[int]],
    channels: list[int],
    seam_fade_frames: int,
    gate: bool,
    *,
    max_records: int = 10000,
) -> list[tuple[str, str, int, int]]: ...

class PreparedSampleSlots:
    def prepare_trace(
        self, events: list[str], seed: int, *, clock: tuple[str, int] | None = None
    ) -> str: ...
    def prepare_trace_window(
        self,
        events: list[str],
        seed: int,
        window: tuple[int, int],
        *,
        clock: tuple[str, int] | None = None,
        checkpoint: str | None = None,
        callback_voices: str | None = None,
    ) -> tuple[str, str]: ...
    def resolved_settings(self) -> dict[str, str]: ...
    def playback(self, slot: str) -> PreparedSlotPlayback: ...
    def mix(self, slot: str) -> tuple[list[list[float]], list[list[float]]]: ...

def sample_pan_gains(positions: np.ndarray, law: str, stereo: bool) -> np.ndarray: ...
def sample_stereo_matrices(
    balance: np.ndarray, width: np.ndarray, position: np.ndarray, law: str
) -> np.ndarray: ...
def prepare_channel_routes(
    inputs: list[str],
    outputs: list[str],
    routes: list[tuple[str, str, float]],
    spatial: tuple[str, float, float] | None = None,
) -> list[list[float]]: ...

class ArrangementGain:
    def values(self, start: int, end: int, declared: float) -> np.ndarray: ...

class PreparedScoreLibrary:
    def __init__(
        self,
        source: Path
        | list[tuple[str, str, str | None, str | None, list[str], str | None]],
        max_depth: int,
    ) -> None: ...
    def materialize_instrument(self, selector: str) -> str: ...
    def prepare_arrangement(
        self,
        selector: str,
        outputs: list[str],
        start: int,
        end: int | None = None,
        cue: str | None = None,
        ring_out: bool = False,
    ) -> tuple[str, list[ArrangementGain]]: ...

class PreparedMidiBindings:
    def __init__(self, score: str, context: str) -> None: ...
    @staticmethod
    def from_library(
        selector: str,
        library: PreparedScoreLibrary,
    ) -> PreparedMidiBindings: ...
    def parts(self) -> list[str]: ...
    def note_route(self, channel: int) -> tuple[str, bool] | None: ...
    def control_change(
        self, channel: int, controller: int, value: int
    ) -> tuple[str, str, float] | None: ...
    def pitch_bend(self, channel: int, value: int) -> tuple[str, str, float] | None: ...
    def channel_pressure(
        self, channel: int, value: int
    ) -> tuple[str, str, float] | None: ...
    def program_change(
        self, channel: int, value: int
    ) -> tuple[str, str, float] | None: ...
    def polyphonic_pressure(
        self, channel: int, key: int, value: int
    ) -> tuple[str, float] | None: ...

def prepare_tx81z_operators(
    patch: bytes, additional: bytes
) -> tuple[int, int, list[tuple[dict[str, object], dict[str, object]]]]: ...

class Tx81zGlobals(TypedDict):
    lfo_speed: int
    lfo_delay: int
    pitch_modulation_depth: int
    amplitude_modulation_depth: int
    lfo_sync: bool
    lfo_waveform: int
    pitch_modulation_sensitivity: int
    amplitude_modulation_sensitivity: int
    transpose: int
    mono: bool
    pitch_bend_range: int
    portamento_mode: bool
    portamento_time: int
    foot_volume: int
    modulation_wheel_pitch: int
    modulation_wheel_amplitude: int
    breath_pitch: int
    breath_amplitude: int
    breath_pitch_bias: int
    breath_eg_bias: int

def prepare_tx81z_globals(patch: bytes, wt11: bool) -> Tx81zGlobals: ...
def prepare_tx81z_additional_globals(additional: bytes) -> tuple[int, int, int]: ...
def prepare_tx81z_algorithm(
    number: int,
) -> tuple[list[int], list[list[int]], list[int], int]: ...
def clock_tx81z_envelope(
    parameters: tuple[list[int], int, int], state: tuple[int, int], counter: int
) -> tuple[int, int]: ...
def render_tx81z_envelopes(
    parameters: list[tuple[list[int], int, int]],
    states: list[tuple[int, int]],
    counter: int,
    boundaries: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, int]]]: ...
def render_tx81z_lfo(
    boundaries: np.ndarray,
    channels: list[tuple[int, int, int, int, int, list[int]]],
    secondary: bool,
    noise: int,
    table: list[int],
    native: bool,
) -> tuple[np.ndarray, list[int], list[list[int]], int, bytes]: ...
def render_tx81z_operators(
    algorithm: int,
    steps: np.ndarray,
    attenuation: np.ndarray,
    waveforms: np.ndarray,
    power: np.ndarray,
    phases: list[int],
    history: list[int],
    feedback: int,
    advance_before_read: bool,
) -> tuple[np.ndarray, list[int], list[int]]: ...
def prepare_wt11_patch(
    patch: bytes, additional: bytes, additional2: bytes
) -> tuple[
    bytes,
    bytes,
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int, int],
    int,
]: ...
def prepare_dx7_globals(patch: bytes) -> list[int]: ...
def prepare_dx7_algorithm(
    number: int,
) -> tuple[list[int], list[list[int]], list[int], tuple[int, int]]: ...
def prepare_dx7_operators(patch: bytes) -> tuple[int, int, list[dict[str, object]]]: ...
def prepare_dx7_pitch_envelope(patch: bytes) -> tuple[list[int], list[int]]: ...
def render_dx7_operators(
    algorithm: int,
    steps: np.ndarray,
    attenuation: np.ndarray,
    log_sine: np.ndarray,
    power: np.ndarray,
    phases: list[int],
    history: list[int],
    feedback: int,
) -> tuple[np.ndarray, list[int], list[int]]: ...

class MidiFileClock:
    def __init__(self, ticks_per_quarter: int, sample_rate: int) -> None: ...
    def advance(self, tick: int, next_tempo: int | None = None) -> int: ...

def integer_sample_rate(document: str) -> int | None: ...
def tuned_frequencies(
    pitch_hz: float,
    tuning: np.ndarray,
    operator: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray: ...

class PreparedOscillator:
    def __init__(self, document: str) -> None: ...
    def shape(self) -> tuple[int, float]: ...
    def gain(self, note: int) -> float: ...

def oscillator_phase(
    frame: int | float, frequency_hz: float, sample_rate: int
) -> float: ...

class Wavetable:
    def __init__(self, tables: np.ndarray) -> None: ...
    def render(
        self,
        phase: tuple[float, float],
        frequencies: np.ndarray,
        scan: np.ndarray,
        sample_rate: int,
    ) -> tuple[np.ndarray, tuple[float, float]]: ...

def band_limited_samples(
    waveform: str,
    phase: tuple[float, float],
    frequencies: np.ndarray,
    sample_rate: int,
    *,
    signed: bool = False,
) -> tuple[np.ndarray, tuple[float, float]]: ...
def sampler_noise_samples(
    distribution: str, peak: float, key: int, start: int, count: int, stereo: bool
) -> np.ndarray: ...

class PreparedSynthScore:
    def __init__(self, document: str, *, max_records: int = 10000) -> None: ...
    def output_layout(self) -> tuple[int | None, list[str]]: ...
    def document(self) -> str: ...
    def prepare_trace(
        self, events: list[str], seed: int, *, clock: tuple[str, int] | None = None
    ) -> str: ...

def prepare_synth_trace(
    document: str,
    events: list[str],
    seed: int,
    *,
    clock: tuple[str, int] | None = None,
    max_records: int = 10000,
) -> str: ...
def prepare_sampler_trace(
    document: str,
    events: list[str],
    seed: int,
    *,
    clock: tuple[str, int] | None = None,
    max_records: int = 10000,
) -> str: ...
def prepare_sampler(
    document: str,
    decoded_shapes: dict[str, tuple[int, ...]],
    *,
    max_records: int = 10000,
) -> tuple[int, dict[str, int], PreparedSampleSlots]: ...

class PreparedSlotPlayback:
    def resolved(self) -> tuple[str, int, float, float | None]: ...
    @property
    def repeat_span_frames(self) -> int | None: ...
    def delay_frames(self, variation: str, sample_rate: int) -> int: ...

def tuned_sample_ratios(
    base: float, tuning: np.ndarray, layer: np.ndarray
) -> np.ndarray: ...
def sample_steps(ratios: np.ndarray, native_rate: float) -> np.ndarray: ...
def prepare_sample_tuning_bounds(layers: list[tuple[float, str]]) -> list[float]: ...
def maximum_sample_step(
    base: float, native_rate: float, common_cents: float, layer_cents: float
) -> float: ...

class SampleTraversal:
    def __init__(
        self,
        buffer: SampleBuffer,
        slice: str,
        playback: str,
        rate: float,
        additional_plays: int = 0,
        end_fade_seconds: float = 0,
        end_hold_release_time_constant_seconds: float | None = None,
        repeat_span_frames: int | None = None,
        loop_exit_release_time_constant_seconds: float | None = None,
    ) -> None: ...
    def start_offset(self, alignment: int, variation: int) -> int: ...
    def with_source_window(
        self, start_frame: int, end_frame: int, terminal_frame: int | None = None
    ) -> SampleTraversal: ...
    def initial_state(self, alignment: int, variation: int) -> SampleState: ...
    def with_loop_points(
        self, start_frame: int, end_frame: int, fade: int
    ) -> SampleTraversal: ...
    def active_prefix(
        self,
        state: SampleState,
        frame: int,
        release_now: bool,
        maximum_step: float,
        requested: int,
    ) -> int: ...
    def settle(
        self, state: SampleState, frame: int, release_now: bool
    ) -> SampleState: ...

type SampleState = tuple[
    int,
    float,
    float,
    Literal[-1, 1],
    bool,
    bool,
    bool,
    int | None,
    int | None,
    int,
    int | None,
    int | None,
]

def render_sample(
    traversal: SampleTraversal,
    state: SampleState,
    frame: int,
    steps: np.ndarray,
    release: tuple[int, int, int] | None,
    prepared_gain: float,
    gains: np.ndarray,
    envelope: np.ndarray,
    routes: np.ndarray,
    frames: int,
    filters: tuple[list[int], np.ndarray, np.ndarray] | None = None,
    filter_after_amplitude: bool = False,
) -> tuple[np.ndarray, SampleState, np.ndarray]: ...
def render_fm(
    rate: float,
    parameters: np.ndarray,
    phases: np.ndarray,
    history: float,
    gains: np.ndarray,
    modulator: np.ndarray,
    carrier: np.ndarray,
    modulator_frames: int,
    routes: np.ndarray,
    filter_inputs: tuple[list[int], np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]: ...
def render_graph_fm(
    prepared: PreparedFm,
    frequencies: np.ndarray,
    envelopes: np.ndarray,
    indices: np.ndarray,
    levels: np.ndarray,
    phases: np.ndarray,
    history: np.ndarray,
    carrier_amplitude: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
def render_granular(
    audio: np.ndarray,
    rates: tuple[int, int],
    state: tuple[float, float, list[tuple[float, int, int, float]]],
    controls: np.ndarray,
    capacity: int,
) -> tuple[np.ndarray, tuple[float, float, list[tuple[float, int, int, float]]]]: ...
def render_modal(
    document: str,
    rate: float,
    state: np.ndarray,
    excitation: np.ndarray,
    controls: np.ndarray,
    active: int,
) -> tuple[np.ndarray, np.ndarray, bool]: ...
def render_noise(
    key: int,
    start: int,
    rate: float,
    gains: np.ndarray,
    envelope: np.ndarray,
    routes: np.ndarray,
    filter_inputs: tuple[list[int], np.ndarray, np.ndarray],
    filter_after_amplitude: bool = False,
    *,
    noise: str = "white",
    state: list[float] = ...,
    values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[float]]: ...
