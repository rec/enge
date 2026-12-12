//! Persistent oscillator runtime with sample-accurate voice actions.

use crate::amplitude::{Amplitude, AmplitudeState};
use crate::error::{NativeError, NativeResult};
use crate::noise;
use engelfo::envelope::Envelope;
use engelfo::lfo::Command;
use engelfo::patch::PatchState;
use engelfo::time::Time;
use engelfo::{lfo, stages};
use numpy::ndarray::{Array2, Array3, ArrayViewMut2};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::f64::consts::TAU;
use std::io::{Cursor, Write};
use std::sync::Arc;
use ufor::effects::state_variable::Coefficients as StateVariable;
use ufor::envelfo::Waveform;
use ufor::fm::FmTopology;
use ufor::modulation::math::Mapping;
use ufor::modulation::{Interpolation, Point};
use ufor::noise::Source;
use ufor::oscillator::{advance_phase, sample_at_angle};
use ufor::samples::controls::FrameRamp;
use ufor::samples::processing::FilterBoundary;
use ufor::synth_pitch;

use generators::GeneratorBank;
use patch_host::{PatchHost, StoppedClock};

pub(crate) mod controls;
pub(crate) mod generators;
mod patch_host;
pub(crate) mod preparation;
pub(crate) mod routes;
use controls::{ControlBank, ControlDefinition, control_definitions};
use routes::RoutePlan;

pub(crate) fn route_map(interpolation: usize, points: Vec<(f64, f64)>) -> PyResult<Mapping> {
    let interpolation = match interpolation {
        0 => Interpolation::Linear,
        1 => Interpolation::Step,
        2 => Interpolation::Exponential,
        _ => return Err(PyValueError::new_err("Invalid modulation interpolation")),
    };
    let points = points
        .into_iter()
        .map(|(x, y)| Point::new(x, y))
        .collect::<Result<Vec<_>, _>>()
        .map_err(preparation::invalid)?;
    Mapping::new(interpolation, points).map_err(preparation::invalid)
}

#[derive(Clone, PartialEq)]
struct LfoDefinition {
    scope: usize,
    body: lfo::LFO,
    parameter: usize,
    operation: usize,
    intercept: f64,
    slope: f64,
    authored_center: f64,
    authored_depth: f64,
    has_markers: bool,
    stopped_transport: Option<ufor::envelfo::Lfo>,
}

#[derive(Clone)]
struct LfoPlayback {
    core: lfo::LFOState,
    ordinal: u64,
}

#[derive(Clone, PartialEq)]
struct BeatPoint {
    song_beat: Time,
    clock_frame: Time,
    clock_beat: Time,
    clock_rate: Time,
}

#[derive(Clone, PartialEq)]
struct NamedEnvelopeDefinition {
    sample_hold: Option<(u64, f64, f64)>,
    body: Envelope,
    parameter: usize,
    operation: usize,
    release_with_voice: bool,
    beat_clock: bool,
    event_started: bool,
    capture: Option<CapturedEnvelope>,
}

#[derive(Clone, PartialEq)]
struct CapturedEnvelope {
    definition: crate::amplitude::ControlledEnvelope,
    controls: Vec<usize>,
}

#[derive(Clone, PartialEq)]
struct PatchEventConnection {
    threshold: bool,
    capture: bool,
    source: usize,
    marker: Time,
    destination: usize,
    cue: Option<String>,
    every: usize,
    offset: usize,
    probability: u64,
    key: u64,
    delay: Time,
}

#[derive(Clone, PartialEq)]
struct PatchStageStartConnection {
    capture: bool,
    source: usize,
    port: String,
    destination: usize,
    every: usize,
    offset: usize,
    probability: u64,
    key: u64,
    delay: Time,
}

#[derive(Clone, PartialEq)]
struct StagedEnvelfoDefinition {
    body: stages::Stages,
    parameter: Option<usize>,
    operation: usize,
    beat_clock: bool,
}

#[derive(Clone, PartialEq)]
struct StagedConnection {
    source: usize,
    port: String,
    destination: usize,
    cue: String,
    every: usize,
    offset: usize,
    probability: u64,
    key: u64,
    delay: Time,
}

type PatchEventInput = (
    usize,
    (i64, i64),
    usize,
    Option<String>,
    usize,
    usize,
    usize,
    u64,
    u64,
    (i64, i64),
    bool,
);
type StageConnectionInput = (
    usize,
    String,
    usize,
    String,
    usize,
    usize,
    u64,
    u64,
    (i64, i64),
);
type StageStartInput = (
    usize,
    String,
    usize,
    usize,
    usize,
    usize,
    u64,
    u64,
    (i64, i64),
    bool,
);

type EnvelfoTransformInput = (u8, Vec<(u8, usize, f64, f64)>, f64, f64, Option<f64>);
type EnvelfoTransformRoute = (usize, usize, usize);

#[derive(Clone, PartialEq)]
struct FilterDefinition {
    response: usize,
    stages: usize,
    boundary: FilterBoundary,
    minimum_hz: f64,
    maximum_hz: f64,
    cutoff_parameter: usize,
    q_parameter: usize,
}

#[derive(Clone, PartialEq)]
struct GraphOperator {
    waveform: Waveform,
    phase_offset: f64,
    ratio_parameter: usize,
    tuning_parameter: usize,
}

#[pyclass(frozen)]
#[derive(Clone)]
pub struct SynthRuntimeSnapshot {
    filter_after_amplitude: bool,
    patch_host: Option<PatchHost>,
    patch_states: Vec<Option<PatchState>>,
    pending_releases: Vec<Vec<Option<Time>>>,
    envelfo_transforms: Vec<EnvelfoTransformInput>,
    envelfo_transform_routes: Vec<EnvelfoTransformRoute>,
    rate: f64,
    waveform: Waveform,
    source_kind: u8,
    noise_source: Option<(Source, Option<usize>)>,
    modal_banks: Vec<crate::modal::Bank>,
    patches: Vec<crate::modular::ModularPatch>,
    duty: f64,
    fm_phase_offsets: [f64; 2],
    graph_operators: Vec<GraphOperator>,
    graph_topology: Option<Arc<FmTopology>>,
    graph_edge_parameters: Vec<usize>,
    graph_carrier_parameter: usize,
    minimum_hold_frames: Time,
    routes: Array2<f64>,
    route_maps: Vec<Vec<Mapping>>,
    route_plan: RoutePlan,
    control_definitions: Vec<ControlDefinition>,
    control_states: Vec<FrameRamp>,
    voice_control_values: Vec<f64>,
    lfo_definitions: Vec<LfoDefinition>,
    lfo_owners: Vec<usize>,
    lfo_event_states: Vec<LfoPlayback>,
    named_envelopes: Vec<NamedEnvelopeDefinition>,
    named_owners: Vec<usize>,
    patch_events: Vec<PatchEventConnection>,
    patch_stage_starts: Vec<PatchStageStartConnection>,
    envelfo_keys: Vec<u64>,
    beat_points: Vec<BeatPoint>,
    stopped_clock: Option<StoppedClock>,
    staged_envelfos: Vec<StagedEnvelfoDefinition>,
    staged_owners: Vec<usize>,
    staged_connections: Vec<StagedConnection>,
    filter_definitions: Vec<FilterDefinition>,
    context_kinds: Vec<usize>,
    context_states: Vec<FrameRamp>,
    parameter_definitions: Vec<f64>,
    frequencies: Vec<f64>,
    phases: Vec<f64>,
    errors: Vec<f64>,
    mod_phases: Vec<f64>,
    mod_errors: Vec<f64>,
    previous_modulators: Vec<f64>,
    graph_phases: Vec<f64>,
    graph_errors: Vec<f64>,
    graph_outputs: Vec<f64>,
    graph_history: Vec<f64>,
    noise_keys: Vec<u64>,
    noise_counters: Vec<u128>,
    noise_state: Vec<[f64; 12]>,
    gains: Vec<f64>,
    active: Vec<bool>,
    ages: Vec<usize>,
    release_frames: Vec<Option<Time>>,
    frequency_steps: Vec<f64>,
    frequency_remaining: Vec<usize>,
    gain_steps: Vec<f64>,
    gain_remaining: Vec<usize>,
    voice_part_contexts: Vec<usize>,
    voice_trigger_contexts: Vec<usize>,
    filter_states: Array2<f64>,
    voice_filter_states: Array3<f64>,
    frame: usize,
    amplitude_definitions: Vec<Amplitude>,
    amplitude_states: Vec<Vec<AmplitudeState>>,
}

#[pyclass]
#[derive(Clone)]
pub struct SynthRuntime {
    pub(crate) generators: GeneratorBank,
    controls: ControlBank,
    parameter_partials: Vec<f64>,
    rate: f64,
    filter_after_amplitude: bool,
    waveform: Waveform,
    source_kind: u8,
    noise_source: Option<(Source, Option<usize>)>,
    modal_banks: Vec<crate::modal::Bank>,
    patches: Vec<crate::modular::ModularPatch>,
    patch_inputs: Vec<crate::modular::VoiceInput>,
    patch_values: Vec<f64>,
    duty: f64,
    fm_phase_offsets: [f64; 2],
    graph_operators: Vec<GraphOperator>,
    graph_topology: Option<Arc<FmTopology>>,
    graph_edge_parameters: Vec<usize>,
    graph_carrier_parameter: usize,
    minimum_hold_frames: Time,
    routes: Array2<f64>,
    route_maps: Vec<Vec<Mapping>>,
    route_plan: RoutePlan,
    filter_definitions: Vec<FilterDefinition>,
    filter_coefficients: Vec<crate::filters::Coefficients>,
    parameter_definitions: Vec<f64>,
    frequencies: Vec<f64>,
    phases: Vec<f64>,
    errors: Vec<f64>,
    mod_phases: Vec<f64>,
    mod_errors: Vec<f64>,
    previous_modulators: Vec<f64>,
    graph_phases: Vec<f64>,
    graph_errors: Vec<f64>,
    graph_outputs: Vec<f64>,
    graph_history: Vec<f64>,
    noise_keys: Vec<u64>,
    noise_counters: Vec<u128>,
    noise_state: Vec<[f64; 12]>,
    gains: Vec<f64>,
    active: Vec<bool>,
    ages: Vec<usize>,
    release_frames: Vec<Option<Time>>,
    frequency_steps: Vec<f64>,
    frequency_remaining: Vec<usize>,
    gain_steps: Vec<f64>,
    gain_remaining: Vec<usize>,
    filter_states: Array2<f64>,
    voice_filter_states: Array3<f64>,
    frame: usize,
    amplitude_definitions: Vec<Amplitude>,
    amplitude_states: Vec<Vec<AmplitudeState>>,
}

impl SynthRuntime {
    #[allow(clippy::too_many_arguments)]
    fn prepared(
        rate: f64,
        waveform: u8,
        duty: f64,
        routes: PyReadonlyArray2<'_, f64>,
        amplitude: Amplitude,
        minimum_hold_frames: (i64, i64),
        controls: PyReadonlyArray2<'_, f64>,
        control_smoothing: Vec<(u64, u64)>,
        generators: &GeneratorBank,
        filters: PyReadonlyArray2<'_, f64>,
        parameters: Vec<f64>,
        context_capacity: usize,
        filter_after_amplitude: bool,
    ) -> PyResult<Self> {
        let minimum_hold_frames = ratio_time(minimum_hold_frames)?;
        let (control_definitions, control_states) =
            control_definitions(controls, &control_smoothing)?;
        let filter_definitions = filter_definitions(filters)?;
        let invalid = || PyValueError::new_err("Invalid synth runtime definition");
        let waveform = crate::oscillator_waveform(waveform).ok_or_else(invalid)?;
        if generators.has_stage_capture()
            || !rate.is_finite()
            || rate <= 0.0
            || !duty.is_finite()
            || !(0.0..=1.0).contains(&duty)
            || routes.shape()[0] == 0
            || routes.shape()[1] == 0
            || routes.as_array().iter().any(|v| !v.is_finite())
            || minimum_hold_frames < Time::ZERO
            || parameters.len() < 6
            || parameters.len() % 3 != 0
            || parameters.iter().any(|v| !v.is_finite())
            || parameters
                .chunks_exact(3)
                .any(|values| values[1] > values[0] || values[0] > values[2])
            || filter_definitions.iter().any(|definition| {
                definition.cutoff_parameter >= parameters.len() / 3
                    || definition.q_parameter >= parameters.len() / 3
            })
            || control_definitions
                .iter()
                .any(|definition| definition.parameter >= parameters.len() / 3)
            || generators.parameter_count != parameters.len() / 3
            || generators.patch_states.len() != routes.shape()[0]
            || generators.rate != rate
            || context_capacity == 0
        {
            return Err(invalid());
        }
        let slots = routes.shape()[0];
        let channels = routes.shape()[1];
        let filter_stages = filter_definitions.iter().map(|v| v.stages).sum();
        let amplitude_states = (0..slots)
            .map(|_| Ok(vec![amplitude.start()?]))
            .collect::<PyResult<_>>()?;
        Ok(Self {
            generators: generators.clone(),
            rate,
            waveform,
            source_kind: 0,
            noise_source: None,
            modal_banks: Vec::new(),
            patches: Vec::new(),
            patch_inputs: Vec::new(),
            patch_values: Vec::new(),
            amplitude_definitions: vec![amplitude],
            amplitude_states,
            filter_after_amplitude,
            duty,
            fm_phase_offsets: [0.0; 2],
            graph_operators: Vec::new(),
            graph_topology: None,
            graph_edge_parameters: Vec::new(),
            graph_carrier_parameter: 0,
            minimum_hold_frames,
            routes: routes.as_array().to_owned(),
            route_maps: vec![vec![]; 5],
            route_plan: RoutePlan::default(),
            parameter_partials: Vec::new(),
            controls: ControlBank::new(
                control_definitions,
                control_states,
                slots,
                context_capacity,
            ),
            filter_coefficients: vec![
                crate::filters::Coefficients::default();
                slots * filter_definitions.len()
            ],
            filter_definitions,
            parameter_definitions: parameters,
            frequencies: vec![1.0; slots],
            phases: vec![0.0; slots],
            errors: vec![0.0; slots],
            mod_phases: vec![0.0; slots],
            mod_errors: vec![0.0; slots],
            previous_modulators: vec![0.0; slots],
            graph_phases: Vec::new(),
            graph_errors: Vec::new(),
            graph_outputs: Vec::new(),
            graph_history: Vec::new(),
            noise_keys: vec![0; slots],
            noise_counters: vec![0; slots],
            noise_state: Vec::new(),
            gains: vec![0.0; slots],
            active: vec![false; slots],
            ages: vec![0; slots],
            release_frames: vec![None; slots],
            frequency_steps: vec![0.0; slots],
            frequency_remaining: vec![0; slots],
            gain_steps: vec![0.0; slots],
            gain_remaining: vec![0; slots],
            filter_states: Array2::zeros((channels, 2)),
            voice_filter_states: Array3::zeros((slots, filter_stages, 2)),
            frame: 0,
        })
    }
}

#[pymethods]
impl SynthRuntime {
    fn set_modular(
        &mut self,
        document: &str,
        tables: std::collections::BTreeMap<usize, PyRef<'_, crate::band_limited::Wavetable>>,
    ) -> PyResult<()> {
        if self.frame != 0 || self.source_kind != 0 || self.parameter_definitions.len() < 6 {
            return Err(PyValueError::new_err(
                "Expected a fresh synth for modular playback",
            ));
        }
        let patch = crate::modular::ModularPatch::new(document, self.rate as i64, 0, tables)?;
        self.patch_inputs = patch.voice_inputs(self.parameter_definitions.len() / 3)?;
        self.patch_values = vec![0.0; self.patch_inputs.len()];
        self.patches = vec![patch; self.active.len()];
        self.source_kind = 4;
        Ok(())
    }

    pub(crate) fn modular_faults(&self) -> Vec<(usize, &str)> {
        self.patches
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.fault().map(|name| (i, name)))
            .collect()
    }

    fn set_route_maps(&mut self, kind: usize, maps: Vec<(usize, Vec<(f64, f64)>)>) -> PyResult<()> {
        if self.frame != 0 || self.active.iter().any(|v| *v) {
            return Err(PyValueError::new_err(
                "Invalid modulation mapping count or state",
            ));
        }
        let maps = if kind == 0 {
            if maps.len() != self.controls.control_definitions.len() {
                return Err(PyValueError::new_err("Invalid control mapping count"));
            }
            maps.into_iter()
                .map(|(kind, points)| route_map(kind, points))
                .collect::<PyResult<Vec<_>>>()?
        } else {
            self.generators.prepare_route_maps(kind, maps)?
        };
        self.route_maps[kind] = maps;
        self.parameter_partials
            .resize(self.route_maps.iter().map(Vec::len).sum(), 0.0);
        self.prepare_route_order(None)
    }

    fn set_route_order(&mut self, order: Vec<(usize, usize)>) -> PyResult<()> {
        if self.frame != 0 || self.active.iter().any(|active| *active) {
            return Err(PyValueError::new_err(
                "Invalid modulation route order state",
            ));
        }
        self.prepare_route_order(Some(&order))
    }

    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rate, waveform, duty, routes, envelope, minimum_hold_frames, controls, control_smoothing, generators, filters, parameters, context_capacity, filter_after_amplitude=false, *, max_records=10000))]
    fn new(
        rate: f64,
        waveform: u8,
        duty: f64,
        routes: PyReadonlyArray2<'_, f64>,
        envelope: String,
        minimum_hold_frames: (i64, i64),
        controls: PyReadonlyArray2<'_, f64>,
        control_smoothing: Vec<(u64, u64)>,
        generators: &GeneratorBank,
        filters: PyReadonlyArray2<'_, f64>,
        parameters: Vec<f64>,
        context_capacity: usize,
        filter_after_amplitude: bool,
        max_records: usize,
    ) -> PyResult<Self> {
        let amplitude = preparation::amplitudes(vec![envelope], rate, max_records)?.remove(0);
        Self::prepared(
            rate,
            waveform,
            duty,
            routes,
            amplitude,
            minimum_hold_frames,
            controls,
            control_smoothing,
            generators,
            filters,
            parameters,
            context_capacity,
            filter_after_amplitude,
        )
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rate, routes, carrier_envelope, mod_envelope, phase_offsets, minimum_hold_frames, controls, control_smoothing, generators, filters, parameters, context_capacity, filter_after_amplitude=false, *, max_records=10000))]
    fn fm(
        rate: f64,
        routes: PyReadonlyArray2<'_, f64>,
        carrier_envelope: String,
        mod_envelope: String,
        phase_offsets: Vec<f64>,
        minimum_hold_frames: (i64, i64),
        controls: PyReadonlyArray2<'_, f64>,
        control_smoothing: Vec<(u64, u64)>,
        generators: &GeneratorBank,
        filters: PyReadonlyArray2<'_, f64>,
        parameters: Vec<f64>,
        context_capacity: usize,
        filter_after_amplitude: bool,
        max_records: usize,
    ) -> PyResult<Self> {
        if phase_offsets.len() != 2 || phase_offsets.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("Invalid FM runtime definition"));
        }
        let mut amplitudes =
            preparation::amplitudes(vec![carrier_envelope, mod_envelope], rate, max_records)?;
        let mod_envelope = amplitudes.remove(1);
        let mut runtime = Self::prepared(
            rate,
            0,
            0.5,
            routes,
            amplitudes.remove(0),
            minimum_hold_frames,
            controls,
            control_smoothing,
            generators,
            filters,
            parameters,
            context_capacity,
            filter_after_amplitude,
        )?;
        runtime.source_kind = 1;
        runtime.amplitude_definitions.push(mod_envelope);
        runtime.amplitude_states = (0..runtime.frequencies.len())
            .map(|_| {
                runtime
                    .amplitude_definitions
                    .iter()
                    .map(Amplitude::start)
                    .collect()
            })
            .collect::<NativeResult<_>>()?;
        runtime.fm_phase_offsets = [phase_offsets[0], phase_offsets[1]];
        Ok(runtime)
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (routes, graph, minimum_hold_frames, controls, control_smoothing, generators, filters, parameter_definitions, context_capacity, filter_after_amplitude=false))]
    fn fm_graph(
        routes: PyReadonlyArray2<'_, f64>,
        graph: &preparation::fm::PreparedFm,
        minimum_hold_frames: (i64, i64),
        controls: PyReadonlyArray2<'_, f64>,
        control_smoothing: Vec<(u64, u64)>,
        generators: &GeneratorBank,
        filters: PyReadonlyArray2<'_, f64>,
        parameter_definitions: Vec<f64>,
        context_capacity: usize,
        filter_after_amplitude: bool,
    ) -> PyResult<Self> {
        let operators = graph.operators.len();
        if graph.carrier_parameter >= parameter_definitions.len() / 3 {
            return Err(PyValueError::new_err("Invalid graph FM runtime definition"));
        }
        let mut runtime = Self::prepared(
            graph.rate,
            0,
            0.5,
            routes,
            graph.amplitudes[graph.graph.carrier_index()].clone(),
            minimum_hold_frames,
            controls,
            control_smoothing,
            generators,
            filters,
            parameter_definitions,
            context_capacity,
            filter_after_amplitude,
        )?;
        let slots = runtime.frequencies.len();
        runtime.source_kind = 3;
        runtime.graph_operators = graph.operators.clone();
        runtime.graph_topology = Some(Arc::new(graph.graph.topology().clone()));
        runtime.graph_edge_parameters = graph.edge_parameters.clone();
        runtime.graph_carrier_parameter = graph.carrier_parameter;
        runtime.graph_phases = vec![0.0; slots * operators];
        runtime.graph_errors = vec![0.0; slots * operators];
        runtime.graph_outputs = vec![0.0; slots * operators];
        runtime.graph_history = vec![0.0; slots * runtime.graph_edge_parameters.len()];
        runtime.amplitude_definitions = graph.amplitudes.clone();
        runtime.amplitude_states = (0..slots)
            .map(|_| {
                runtime
                    .amplitude_definitions
                    .iter()
                    .map(Amplitude::start)
                    .collect()
            })
            .collect::<NativeResult<_>>()?;
        Ok(runtime)
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rate, routes, envelope, minimum_hold_frames, controls, control_smoothing, generators, filters, parameters, context_capacity, filter_after_amplitude=false, *, max_records=10000, noise="white",modal_bank=None))]
    fn noise(
        rate: f64,
        routes: PyReadonlyArray2<'_, f64>,
        envelope: String,
        minimum_hold_frames: (i64, i64),
        controls: PyReadonlyArray2<'_, f64>,
        control_smoothing: Vec<(u64, u64)>,
        generators: &GeneratorBank,
        filters: PyReadonlyArray2<'_, f64>,
        parameters: Vec<f64>,
        context_capacity: usize,
        filter_after_amplitude: bool,
        max_records: usize,
        noise: &str,
        modal_bank: Option<&str>,
    ) -> PyResult<Self> {
        let mut runtime = Self::new(
            rate,
            0,
            0.5,
            routes,
            envelope,
            minimum_hold_frames,
            controls,
            control_smoothing,
            generators,
            filters,
            parameters,
            context_capacity,
            filter_after_amplitude,
            max_records,
        )?;
        runtime.source_kind = 2;
        let (source, adjustable) = noise::prepare(noise, rate)?;
        let slot = adjustable.then_some(if modal_bank.is_some() { 4 } else { 1 });
        if slot.is_some_and(|i| 3 * i >= runtime.parameter_definitions.len()) {
            return Err(PyValueError::new_err("Missing noise parameter"));
        }
        runtime.noise_source = Some((source, slot));
        runtime.noise_state = vec![[0.0; 12]; runtime.active.len()];
        if let Some(document) = modal_bank {
            if runtime.parameter_definitions.len() < 12 {
                return Err(PyValueError::new_err("Missing modal parameters"));
            }
            runtime.modal_banks =
                vec![crate::modal::Bank::prepare(document, 1, rate)?; runtime.active.len()];
        }
        Ok(runtime)
    }

    fn process<'py>(
        &mut self,
        py: Python<'py>,
        frames: usize,
        cutoff_hz: f64,
        q: f64,
        gain_db: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.render_owned(py, frames, cutoff_hz, q, gain_db, &[])
    }

    fn process_actions<'py>(
        &mut self,
        py: Python<'py>,
        frames: usize,
        cutoff_hz: f64,
        q: f64,
        gain_db: f64,
        actions: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        if actions.shape()[1] != 6 || actions.as_array().iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("Invalid synth runtime actions"));
        }
        self.render_owned(py, frames, cutoff_hz, q, gain_db, actions.as_slice()?)
    }

    fn process_into(
        &mut self,
        mut output: PyReadwriteArray2<'_, f64>,
        cutoff_hz: f64,
        q: f64,
        gain_db: f64,
    ) -> PyResult<()> {
        if !output.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "Synth runtime output must be C-contiguous",
            ));
        }
        self.render_into(output.as_array_mut(), cutoff_hz, q, gain_db, &[])
            .map_err(Into::into)
    }

    fn process_actions_into(
        &mut self,
        mut output: PyReadwriteArray2<'_, f64>,
        cutoff_hz: f64,
        q: f64,
        gain_db: f64,
        actions: PyReadonlyArray2<'_, f64>,
        action_count: usize,
    ) -> PyResult<()> {
        if !output.is_c_contiguous() || actions.shape()[1] != 6 || action_count > actions.shape()[0]
        {
            return Err(PyValueError::new_err(
                "Invalid synth runtime output or actions",
            ));
        }
        let actions = &actions.as_slice()?[..action_count * 6];
        if actions.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("Invalid synth runtime actions"));
        }
        self.render_into(output.as_array_mut(), cutoff_hz, q, gain_db, actions)
            .map_err(Into::into)
    }

    pub(crate) fn active_slots(&self) -> Vec<bool> {
        self.active.clone()
    }

    pub(crate) fn active_contexts(&self) -> Vec<bool> {
        self.controls
            .context_kinds
            .iter()
            .map(|kind| *kind != 0)
            .collect()
    }

    pub(crate) fn snapshot(&self) -> SynthRuntimeSnapshot {
        SynthRuntimeSnapshot {
            filter_after_amplitude: self.filter_after_amplitude,
            patch_host: self.generators.patch_host.clone(),
            patch_states: self.generators.patch_states.clone(),
            pending_releases: self.generators.pending_releases.clone(),
            amplitude_definitions: self.amplitude_definitions.clone(),
            amplitude_states: self.amplitude_states.clone(),
            envelfo_transforms: self.generators.envelfo_transforms.clone(),
            envelfo_transform_routes: self.generators.envelfo_transform_routes.clone(),
            rate: self.rate,
            waveform: self.waveform,
            source_kind: self.source_kind,
            noise_source: self.noise_source,
            modal_banks: self.modal_banks.clone(),
            patches: self.patches.clone(),
            duty: self.duty,
            fm_phase_offsets: self.fm_phase_offsets,
            graph_operators: self.graph_operators.clone(),
            graph_topology: self.graph_topology.clone(),
            graph_edge_parameters: self.graph_edge_parameters.clone(),
            graph_carrier_parameter: self.graph_carrier_parameter,
            minimum_hold_frames: self.minimum_hold_frames,
            routes: self.routes.clone(),
            route_maps: self.route_maps.clone(),
            route_plan: self.route_plan.clone(),
            control_definitions: self.controls.control_definitions.clone(),
            control_states: self.controls.control_states.clone(),
            voice_control_values: self.controls.voice_values.clone(),
            lfo_definitions: self.generators.lfo_definitions.clone(),
            lfo_owners: self.generators.lfo_owners.clone(),
            lfo_event_states: self.generators.lfo_event_states.clone(),
            named_envelopes: self.generators.named_envelopes.clone(),
            named_owners: self.generators.named_owners.clone(),
            patch_events: self.generators.patch_events.clone(),
            patch_stage_starts: self.generators.patch_stage_starts.clone(),
            envelfo_keys: self.generators.envelfo_keys.clone(),
            beat_points: self.generators.beat_points.clone(),
            stopped_clock: self.generators.stopped_clock.clone(),
            staged_envelfos: self.generators.staged_envelfos.clone(),
            staged_owners: self.generators.staged_owners.clone(),
            staged_connections: self.generators.staged_connections.clone(),
            filter_definitions: self.filter_definitions.clone(),
            context_kinds: self.controls.context_kinds.clone(),
            context_states: self.controls.context_states.clone(),
            parameter_definitions: self.parameter_definitions.clone(),
            frequencies: self.frequencies.clone(),
            phases: self.phases.clone(),
            errors: self.errors.clone(),
            mod_phases: self.mod_phases.clone(),
            mod_errors: self.mod_errors.clone(),
            previous_modulators: self.previous_modulators.clone(),
            graph_phases: self.graph_phases.clone(),
            graph_errors: self.graph_errors.clone(),
            graph_outputs: self.graph_outputs.clone(),
            graph_history: self.graph_history.clone(),
            noise_keys: self.noise_keys.clone(),
            noise_counters: self.noise_counters.clone(),
            noise_state: self.noise_state.clone(),
            gains: self.gains.clone(),
            active: self.active.clone(),
            ages: self.ages.clone(),
            release_frames: self.release_frames.clone(),
            frequency_steps: self.frequency_steps.clone(),
            frequency_remaining: self.frequency_remaining.clone(),
            gain_steps: self.gain_steps.clone(),
            gain_remaining: self.gain_remaining.clone(),
            voice_part_contexts: self.controls.voice_part_contexts.clone(),
            voice_trigger_contexts: self.controls.voice_trigger_contexts.clone(),
            filter_states: self.filter_states.clone(),
            voice_filter_states: self.voice_filter_states.clone(),
            frame: self.frame,
        }
    }

    pub(crate) fn restore(&mut self, snapshot: &SynthRuntimeSnapshot) -> PyResult<()> {
        self.validate_snapshot(snapshot)?;
        self.generators.patch_host.clone_from(&snapshot.patch_host);
        self.generators
            .patch_states
            .clone_from(&snapshot.patch_states);
        self.generators
            .pending_releases
            .clone_from(&snapshot.pending_releases);
        self.amplitude_states.clone_from(&snapshot.amplitude_states);
        self.frequencies.clone_from(&snapshot.frequencies);
        self.phases.clone_from(&snapshot.phases);
        self.errors.clone_from(&snapshot.errors);
        self.mod_phases.clone_from(&snapshot.mod_phases);
        self.mod_errors.clone_from(&snapshot.mod_errors);
        self.previous_modulators
            .clone_from(&snapshot.previous_modulators);
        self.generators
            .envelfo_keys
            .clone_from(&snapshot.envelfo_keys);
        self.generators
            .stopped_clock
            .clone_from(&snapshot.stopped_clock);
        self.graph_phases.clone_from(&snapshot.graph_phases);
        self.graph_errors.clone_from(&snapshot.graph_errors);
        self.graph_outputs.clone_from(&snapshot.graph_outputs);
        self.graph_history.clone_from(&snapshot.graph_history);
        self.noise_keys.clone_from(&snapshot.noise_keys);
        self.modal_banks.clone_from(&snapshot.modal_banks);
        self.patches.clone_from(&snapshot.patches);
        self.noise_counters.clone_from(&snapshot.noise_counters);
        self.noise_state.clone_from(&snapshot.noise_state);
        self.gains.clone_from(&snapshot.gains);
        self.active.clone_from(&snapshot.active);
        self.ages.clone_from(&snapshot.ages);
        self.release_frames.clone_from(&snapshot.release_frames);
        self.frequency_steps.clone_from(&snapshot.frequency_steps);
        self.frequency_remaining
            .clone_from(&snapshot.frequency_remaining);
        self.gain_steps.clone_from(&snapshot.gain_steps);
        self.gain_remaining.clone_from(&snapshot.gain_remaining);
        self.filter_states.clone_from(&snapshot.filter_states);
        self.voice_filter_states
            .clone_from(&snapshot.voice_filter_states);
        self.frame = snapshot.frame;
        self.controls
            .control_states
            .clone_from(&snapshot.control_states);
        self.controls
            .voice_values
            .clone_from(&snapshot.voice_control_values);
        self.generators
            .lfo_event_states
            .clone_from(&snapshot.lfo_event_states);
        self.controls
            .context_kinds
            .clone_from(&snapshot.context_kinds);
        self.controls
            .context_states
            .clone_from(&snapshot.context_states);
        self.controls
            .voice_part_contexts
            .clone_from(&snapshot.voice_part_contexts);
        self.controls
            .voice_trigger_contexts
            .clone_from(&snapshot.voice_trigger_contexts);
        self.generators.patch_storage.fill(None);
        self.generators
            .prepare_patch(self.frame)
            .map_err(Into::into)
    }
}

impl SynthRuntime {
    fn prepare_route_order(&mut self, order: Option<&[(usize, usize)]>) -> PyResult<()> {
        self.route_plan = RoutePlan::prepare(
            self.parameter_definitions.len() / 3,
            order,
            &self.route_maps,
            &self.controls,
            Some(&self.generators),
        )?;
        Ok(())
    }

    pub(crate) fn validate_snapshot(&self, snapshot: &SynthRuntimeSnapshot) -> PyResult<()> {
        if self.rate != snapshot.rate
            || self.filter_after_amplitude != snapshot.filter_after_amplitude
            || self.waveform != snapshot.waveform
            || self.source_kind != snapshot.source_kind
            || self.patches.len() != snapshot.patches.len()
            || self
                .patches
                .first()
                .zip(snapshot.patches.first())
                .is_some_and(|(a, b)| !a.same_definition(b))
            || self.noise_source != snapshot.noise_source
            || self.modal_banks.len() != snapshot.modal_banks.len()
            || self
                .modal_banks
                .iter()
                .zip(&snapshot.modal_banks)
                .any(|(a, b)| !a.same_definition(b))
            || self.amplitude_definitions != snapshot.amplitude_definitions
            || self.duty != snapshot.duty
            || self.fm_phase_offsets != snapshot.fm_phase_offsets
            || self.graph_operators != snapshot.graph_operators
            || self.graph_topology != snapshot.graph_topology
            || self.graph_edge_parameters != snapshot.graph_edge_parameters
            || self.graph_carrier_parameter != snapshot.graph_carrier_parameter
            || self.minimum_hold_frames != snapshot.minimum_hold_frames
            || self.routes != snapshot.routes
            || self.route_maps != snapshot.route_maps
            || self.route_plan != snapshot.route_plan
            || self.controls.control_definitions != snapshot.control_definitions
            || self.generators.lfo_definitions != snapshot.lfo_definitions
            || self.generators.lfo_owners != snapshot.lfo_owners
            || self.generators.named_envelopes != snapshot.named_envelopes
            || self.generators.named_owners != snapshot.named_owners
            || self.generators.envelfo_transforms != snapshot.envelfo_transforms
            || self.generators.envelfo_transform_routes != snapshot.envelfo_transform_routes
            || self.generators.patch_events != snapshot.patch_events
            || self.generators.patch_stage_starts != snapshot.patch_stage_starts
            || self.generators.beat_points != snapshot.beat_points
            || self.generators.staged_envelfos != snapshot.staged_envelfos
            || self.generators.staged_owners != snapshot.staged_owners
            || self.generators.staged_connections != snapshot.staged_connections
            || self.filter_definitions != snapshot.filter_definitions
            || self.parameter_definitions != snapshot.parameter_definitions
            || self.controls.context_kinds.len() != snapshot.context_kinds.len()
        {
            return Err(PyValueError::new_err(
                "Snapshot belongs to a different synth runtime",
            ));
        }
        Ok(())
    }

    pub(crate) fn channels(&self) -> usize {
        self.routes.ncols()
    }

    pub(crate) fn rate(&self) -> f64 {
        self.rate
    }

    pub(crate) fn frame(&self) -> usize {
        self.frame
    }

    fn render_owned<'py>(
        &mut self,
        py: Python<'py>,
        frames: usize,
        cutoff_hz: f64,
        q: f64,
        gain_db: f64,
        actions: &[f64],
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mut output = Array2::zeros((frames, self.routes.ncols()));
        self.render_into(output.view_mut(), cutoff_hz, q, gain_db, actions)?;
        Ok(output.into_pyarray(py))
    }

    pub(crate) fn render_into(
        &mut self,
        mut output: ArrayViewMut2<'_, f64>,
        cutoff_hz: f64,
        q: f64,
        gain_db: f64,
        actions: &[f64],
    ) -> NativeResult<()> {
        self.generators.prepare_patch(self.frame)?;
        let frames = output.nrows();
        if frames == 0
            || output.ncols() != self.routes.ncols()
            || (self.generators.beat_points.is_empty()
                && self
                    .generators
                    .lfo_definitions
                    .iter()
                    .any(|definition| definition.body.clock == lfo::Clock::Beats))
            || !cutoff_hz.is_finite()
            || cutoff_hz < 0.0
            || cutoff_hz >= self.rate / 2.0
            || !q.is_finite()
            || q <= 0.0
            || !gain_db.is_finite()
            || actions.len() % 6 != 0
            || actions.chunks_exact(6).any(|a| {
                let offset = a[0] as usize;
                a[0] != offset as f64 || offset >= frames
            })
            || actions
                .chunks_exact(6)
                .zip(actions.chunks_exact(6).skip(1))
                .any(|(a, b)| b[0] < a[0])
        {
            return Err(NativeError::Message("Invalid synth runtime block"));
        }
        let channels = self.routes.ncols();
        let gain = 10_f64.powf(gain_db / 20.0);
        let filter = (cutoff_hz > 0.0)
            .then(|| StateVariable::new(cutoff_hz, q, self.rate))
            .transpose()
            .map_err(|_| NativeError::Message("Invalid synth runtime block filter"))?;
        output.fill(0.0);
        // Keep the topology available while parameter resolution mutates scratch state.
        let graph_topology = self.graph_topology.clone();
        let carrier_index = graph_topology
            .as_deref()
            .map_or(0, FmTopology::carrier_index);
        let mut action = 0;
        for frame in 0..frames {
            if action < actions.len() && actions[action] as usize == frame {
                self.generators
                    .settle_patches(&self.active, self.frame, false)?;
            }
            while action < actions.len() && actions[action] as usize == frame {
                self.apply_action(&actions[action..action + 6], frames)?;
                action += 6;
            }
            self.generators
                .settle_patches(&self.active, self.frame, true)?;
            for voice in 0..self.frequencies.len() {
                if !self.active[voice] {
                    continue;
                }
                self.generators
                    .observe_patch(voice, self.frame, &self.controls, None)?;
                let amplitude = self.parameter(voice, 0)?
                    * if self.source_kind == 3 {
                        self.parameter(voice, self.graph_carrier_parameter)?
                    } else if self.source_kind == 1 {
                        self.parameter(voice, 8)?
                    } else {
                        1.0
                    };
                for (definition, state) in self
                    .amplitude_definitions
                    .iter()
                    .zip(&mut self.amplitude_states[voice])
                {
                    definition.settle(state, self.release_frames[voice], self.ages[voice])?;
                }
                let definition = &self.amplitude_definitions[carrier_index];
                let state = &self.amplitude_states[voice][carrier_index];
                let observed = definition.value(state, self.ages[voice])?;
                let ended = definition.complete(state, &observed);
                if ended && self.modal_banks.is_empty() {
                    self.active[voice] = false;
                    self.generators.pending_releases[voice].fill(None);
                    continue;
                }
                let level = observed.value;
                let wave = if ended {
                    0.0
                } else if self.source_kind == 4 {
                    use crate::modular::VoiceInput;
                    for i in 0..self.patch_inputs.len() {
                        self.patch_values[i] = match self.patch_inputs[i] {
                            VoiceInput::Pitch => synth_pitch::frequency(
                                self.frequencies[voice],
                                self.parameter(voice, 1)?,
                            )
                            .map_err(|_| NativeError::Message("Invalid modular pitch"))?,
                            VoiceInput::Gate => f64::from(
                                self.release_frames[voice]
                                    .is_none_or(|r| (self.ages[voice] as f64) < r.as_f64()),
                            ),
                            VoiceInput::Parameter(index) => self.parameter(voice, index)?,
                        };
                    }
                    self.patches[voice].step(&self.patch_values)
                } else if self.source_kind == 0 {
                    let angle = TAU * self.phases[voice] / self.rate;
                    sample_at_angle(self.waveform, angle, self.duty)
                } else if self.source_kind == 1 {
                    let definition = &self.amplitude_definitions[1];
                    let state = &self.amplitude_states[voice][1];
                    let value = definition.value(state, self.ages[voice])?;
                    let mod_level = if definition.complete(state, &value) {
                        0.0
                    } else {
                        value.value
                    };
                    let process_tuning = self.parameter(voice, 1)?;
                    let mod_frequency = synth_pitch::operator_frequency(
                        self.frequencies[voice],
                        self.parameter(voice, 2)?,
                        process_tuning,
                        self.parameter(voice, 3)?,
                    )
                    .map_err(|_| {
                        NativeError::Message("Invalid persistent FM operator frequency")
                    })?;
                    let carrier_frequency = synth_pitch::operator_frequency(
                        self.frequencies[voice],
                        self.parameter(voice, 4)?,
                        process_tuning,
                        self.parameter(voice, 5)?,
                    )
                    .map_err(|_| {
                        NativeError::Message("Invalid persistent FM operator frequency")
                    })?;
                    let modulator = mod_level
                        * (TAU * self.mod_phases[voice] / self.rate
                            + self.parameter(voice, 7)? * self.previous_modulators[voice])
                            .sin();
                    let carrier = (TAU * self.phases[voice] / self.rate
                        + self.parameter(voice, 6)? * modulator)
                        .sin();
                    self.previous_modulators[voice] = modulator;
                    (self.mod_phases[voice], self.mod_errors[voice]) = advance_phase(
                        self.mod_phases[voice],
                        self.mod_errors[voice],
                        mod_frequency,
                        self.rate,
                    );
                    (self.phases[voice], self.errors[voice]) = advance_phase(
                        self.phases[voice],
                        self.errors[voice],
                        carrier_frequency,
                        self.rate,
                    );
                    carrier
                } else if self.source_kind == 3 {
                    let topology = graph_topology.as_deref().expect("prepared FM topology");
                    let operators = self.graph_operators.len();
                    let edges = self.graph_edge_parameters.len();
                    let operator_base = voice * operators;
                    let mut carrier_sample = 0.0;
                    let edge_base = voice * edges;
                    let process_tuning = self.parameter(voice, 1)?;
                    for &operator in topology.order() {
                        let definition = self.graph_operators[operator].clone();
                        let amplitude = &self.amplitude_definitions[operator];
                        let state = &self.amplitude_states[voice][operator];
                        let observed = amplitude.value(state, self.ages[voice])?;
                        let level = if amplitude.complete(state, &observed) {
                            0.0
                        } else {
                            observed.value
                        };
                        let offset = topology.phase_offset(operator, |edge| {
                            let index = self
                                .parameter(voice, self.graph_edge_parameters[edge.edge_index()])?;
                            let sample = edge.sample(
                                &self.graph_outputs[operator_base..operator_base + operators],
                                &self.graph_history[edge_base..edge_base + edges],
                            );
                            Ok::<_, NativeError>((index, sample))
                        })?;
                        let angle =
                            TAU * self.graph_phases[operator_base + operator] / self.rate + offset;
                        let value = sample_at_angle(definition.waveform, angle, 0.5);
                        self.graph_outputs[operator_base + operator] = level * value;
                        if operator == carrier_index {
                            carrier_sample = value;
                        }
                    }
                    let carrier = carrier_sample;
                    topology.capture_feedback(
                        &self.graph_outputs[operator_base..operator_base + operators],
                        &mut self.graph_history[edge_base..edge_base + edges],
                    );
                    for operator in 0..operators {
                        let definition = self.graph_operators[operator].clone();
                        let frequency = synth_pitch::operator_frequency(
                            self.frequencies[voice],
                            self.parameter(voice, definition.ratio_parameter)?,
                            process_tuning,
                            self.parameter(voice, definition.tuning_parameter)?,
                        )
                        .map_err(|_| {
                            NativeError::Message("Invalid persistent FM operator frequency")
                        })?;
                        let index = operator_base + operator;
                        (self.graph_phases[index], self.graph_errors[index]) = advance_phase(
                            self.graph_phases[index],
                            self.graph_errors[index],
                            frequency,
                            self.rate,
                        );
                    }
                    carrier
                } else {
                    let index = u64::try_from(self.noise_counters[voice])
                        .map_err(|_| NativeError::Message("Persistent noise counter exhausted"))?;
                    let slot = self.noise_source.as_ref().and_then(|(_, slot)| *slot);
                    let value = slot.map(|i| self.parameter(voice, i)).transpose()?;
                    let (source, _) = self
                        .noise_source
                        .as_ref()
                        .ok_or(NativeError::Message("Missing noise source"))?;
                    let sample = source
                        .sample(
                            self.noise_keys[voice],
                            index,
                            &mut self.noise_state[voice],
                            value,
                        )
                        .map_err(|_| NativeError::Message("Invalid persistent noise state"))?;
                    self.noise_counters[voice] += 1;
                    sample
                };
                let mut sample =
                    if ended || (self.source_kind == 4 && self.patches[voice].fault().is_some()) {
                        0.0
                    } else if self.filter_after_amplitude {
                        self.filter_voice(voice, wave * self.gains[voice] * level * amplitude)?
                    } else {
                        self.filter_voice(voice, wave)? * self.gains[voice] * level * amplitude
                    };
                if !self.modal_banks.is_empty() {
                    let controls = [
                        self.parameter(voice, 1)?,
                        self.parameter(voice, 2)?,
                        self.parameter(voice, 3)?,
                    ];
                    if self.modal_banks[voice].process(
                        std::slice::from_mut(&mut sample),
                        controls,
                        ended,
                    )? {
                        self.active[voice] = false;
                        self.generators.pending_releases[voice].fill(None);
                        continue;
                    }
                }
                if self.source_kind == 0 {
                    let pitch =
                        synth_pitch::frequency(self.frequencies[voice], self.parameter(voice, 1)?)
                            .map_err(|_| {
                                NativeError::Message("Invalid persistent oscillator frequency")
                            })?;
                    (self.phases[voice], self.errors[voice]) =
                        advance_phase(self.phases[voice], self.errors[voice], pitch, self.rate);
                }
                for channel in 0..channels {
                    output[[frame, channel]] += sample * self.routes[[voice, channel]];
                }
                self.ages[voice] += 1;
                advance_ramp(
                    &mut self.frequencies[voice],
                    self.frequency_steps[voice],
                    &mut self.frequency_remaining[voice],
                );
                advance_ramp(
                    &mut self.gains[voice],
                    self.gain_steps[voice],
                    &mut self.gain_remaining[voice],
                );
            }
            self.controls.advance();
            for channel in 0..channels {
                if let Some(coefficients) = filter {
                    let input = output[[frame, channel]];
                    let step = coefficients.step(
                        input,
                        [
                            self.filter_states[[channel, 0]],
                            self.filter_states[[channel, 1]],
                        ],
                    );
                    self.filter_states[[channel, 0]] = step.state[0];
                    self.filter_states[[channel, 1]] = step.state[1];
                    output[[frame, channel]] = step.low * gain;
                } else {
                    output[[frame, channel]] *= gain;
                }
            }
            self.frame = self
                .frame
                .checked_add(1)
                .ok_or(NativeError::Message("Synth runtime frame overflow"))?;
        }
        self.controls.retire_trigger_contexts(&self.active);
        Ok(())
    }

    fn apply_action(&mut self, action: &[f64], frames: usize) -> NativeResult<()> {
        let offset = action[0] as usize;
        let kind = action[1] as usize;
        let voice = action[2] as usize;
        if action[0] != offset as f64
            || offset >= frames
            || action[1] != kind as f64
            || action[2] != voice as f64
        {
            return Err(NativeError::Message("Invalid synth runtime action"));
        }
        if (kind <= 3 || kind == 5 || (9..=14).contains(&kind)) && voice >= self.frequencies.len() {
            return Err(NativeError::Message("Invalid synth runtime voice"));
        }
        match kind {
            14 => {
                let mut event = [0.0; 6];
                event.copy_from_slice(action);
                event[1] = 8.0;
                self.controls.apply(&event)?;
            }
            13 => {
                let source = action[3] as usize;
                let command = action[4] as usize;
                if action[3] != source as f64
                    || source >= self.amplitude_definitions.len()
                    || action[4] != command as f64
                    || command > 5
                    || !action[5].is_finite()
                    || (command == 3 && !(0.0..=1.0).contains(&action[5]))
                    || (command != 3 && command != 4 && action[5] != 0.0)
                {
                    return Err(NativeError::Message("Invalid amplitude command"));
                }
                if !self.active[voice] {
                    return Ok(());
                }
                let definition = &self.amplitude_definitions[source];
                let state = &mut self.amplitude_states[voice][source];
                definition.settle(state, self.release_frames[voice], self.ages[voice])?;
                definition.command(state, self.ages[voice], command, action[5])?;
            }
            0 => {
                if self.source_kind != 2 && (action[3] <= 0.0 || action[4] < 0.0)
                    || self.source_kind == 2
                        && (action[3] != action[3] as u32 as f64
                            || action[4] != action[4] as u32 as f64
                            || action[5] < 0.0)
                    || self.active[voice]
                {
                    return Err(NativeError::Message("Invalid voice start"));
                }
                self.active[voice] = true;
                self.generators.start_patch(voice, self.frame)?;
                self.phases[voice] = action[5].rem_euclid(self.rate);
                self.errors[voice] = 0.0;
                self.mod_phases[voice] =
                    (self.fm_phase_offsets[0] * self.rate).rem_euclid(self.rate);
                if self.source_kind == 1 {
                    self.phases[voice] =
                        (self.fm_phase_offsets[1] * self.rate).rem_euclid(self.rate);
                }
                self.mod_errors[voice] = 0.0;
                self.previous_modulators[voice] = 0.0;
                if self.source_kind == 4 {
                    self.patches[voice].reset(self.generators.envelfo_keys[voice]);
                }
                if self.source_kind == 3 {
                    let operators = self.graph_operators.len();
                    let edges = self.graph_edge_parameters.len();
                    let operator_base = voice * operators;
                    for operator in 0..operators {
                        let index = operator_base + operator;
                        self.graph_phases[index] = (self.graph_operators[operator].phase_offset
                            * self.rate)
                            .rem_euclid(self.rate);
                        self.graph_errors[index] = 0.0;
                        self.graph_outputs[index] = 0.0;
                    }
                    self.graph_history[voice * edges..(voice + 1) * edges].fill(0.0);
                }
                if self.source_kind == 2 {
                    if let Some(bank) = self.modal_banks.get_mut(voice) {
                        bank.states.fill(0.0);
                    }
                    self.noise_keys[voice] = action[3] as u64 | ((action[4] as u64) << 32);
                    self.noise_counters[voice] = 0;
                    self.noise_state[voice] = [0.0; 12];
                    self.frequencies[voice] = 1.0;
                    self.gains[voice] = action[5];
                } else {
                    self.frequencies[voice] = action[3];
                    self.gains[voice] = action[4];
                }
                for (definition, state) in self
                    .amplitude_definitions
                    .iter()
                    .zip(&mut self.amplitude_states[voice])
                {
                    definition.reset(state);
                }
                self.ages[voice] = 0;
                self.release_frames[voice] = None;
                self.controls.reset_voice(voice);
                self.frequency_remaining[voice] = 0;
                self.gain_remaining[voice] = 0;
                for stage in 0..self.voice_filter_states.shape()[1] {
                    self.voice_filter_states[[voice, stage, 0]] = 0.0;
                    self.voice_filter_states[[voice, stage, 1]] = 0.0;
                }
            }
            1 => {
                if self.active[voice] && self.release_frames[voice].is_none() {
                    let release_frame = self.generators.release_voice(
                        voice,
                        self.frame,
                        self.ages[voice],
                        self.minimum_hold_frames,
                    )?;
                    self.release_frames[voice] = Some(release_frame);
                }
            }
            2 => {
                self.active[voice] = false;
                self.generators.pending_releases[voice].fill(None);
            }
            3 => {
                let duration = action[5] as usize;
                if action[3] <= 0.0 || action[4] < 0.0 || action[5] != duration as f64 {
                    return Err(NativeError::Message("Invalid voice control"));
                }
                self.frequency_steps[voice] =
                    (action[3] - self.frequencies[voice]) / duration.max(1) as f64;
                self.frequency_remaining[voice] = duration;
                self.gain_steps[voice] = (action[4] - self.gains[voice]) / duration.max(1) as f64;
                self.gain_remaining[voice] = duration;
                if duration == 0 {
                    self.frequencies[voice] = action[3];
                    self.gains[voice] = action[4];
                }
            }
            4..=7 => self.controls.apply(action)?,
            8..=12 => self
                .generators
                .apply_action(action, &self.active, self.frame, self.rate)?,
            _ => return Err(NativeError::Message("Unknown synth runtime action")),
        }
        Ok(())
    }

    fn parameter(&mut self, voice: usize, parameter: usize) -> NativeResult<f64> {
        let definition = &self.parameter_definitions[parameter * 3..parameter * 3 + 3];
        let value = self.route_plan.evaluate(
            parameter,
            definition[0],
            voice,
            self.frame,
            &self.controls,
            Some(&self.generators),
            &[],
            &self.route_maps,
            &mut self.parameter_partials,
        )?;
        if value < definition[1] || value > definition[2] {
            return Err(NativeError::Message(
                "Modulated persistent synth parameter is outside its domain",
            ));
        }
        Ok(value)
    }

    fn filter_voice(&mut self, voice: usize, mut sample: f64) -> NativeResult<f64> {
        let mut stage = 0;
        for filter_index in 0..self.filter_definitions.len() {
            let filter = self.filter_definitions[filter_index].clone();
            let cutoff = self.parameter(voice, filter.cutoff_parameter)?;
            let q = self.parameter(voice, filter.q_parameter)?;
            if q <= 0.0 {
                return Err(NativeError::Message("Invalid persistent synth filter Q"));
            }
            let cutoff = filter
                .boundary
                .resolve(cutoff, filter.minimum_hz, filter.maximum_hz)
                .ok_or(NativeError::Message(
                    "Invalid persistent synth filter cutoff",
                ))?;
            let index = voice * self.filter_definitions.len() + filter_index;
            let coefficients = self.filter_coefficients[index]
                .get(cutoff, q, self.rate)
                .map_err(|_| {
                    NativeError::Message("Non-finite persistent synth filter coefficients")
                })?;
            for _ in 0..filter.stages {
                let step = coefficients.step(
                    sample,
                    [
                        self.voice_filter_states[[voice, stage, 0]],
                        self.voice_filter_states[[voice, stage, 1]],
                    ],
                );
                sample = match filter.response {
                    0 => step.low,
                    1 => sample - step.band - step.low,
                    2 => step.band,
                    _ => sample - step.band,
                };
                self.voice_filter_states[[voice, stage, 0]] = step.state[0];
                self.voice_filter_states[[voice, stage, 1]] = step.state[1];
                if !sample.is_finite() || step.state.iter().any(|value| !value.is_finite()) {
                    return Err(NativeError::Message(
                        "Non-finite persistent synth filter output or state",
                    ));
                }
                stage += 1;
            }
        }
        Ok(sample)
    }
}

fn filter_definitions(values: PyReadonlyArray2<'_, f64>) -> PyResult<Vec<FilterDefinition>> {
    if values.shape()[1] != 7 || values.as_array().iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("Invalid synth runtime filters"));
    }
    values
        .as_array()
        .rows()
        .into_iter()
        .map(|row| {
            let response = row[0] as usize;
            let stages = row[1] as usize;
            let boundary = row[2] as usize;
            let cutoff_parameter = row[5] as usize;
            let q_parameter = row[6] as usize;
            if row[0] != response as f64
                || response > 3
                || row[1] != stages as f64
                || !(1..=2).contains(&stages)
                || row[2] != boundary as f64
                || boundary > 1
                || row[3] <= 0.0
                || row[3] >= row[4]
                || row[5] != cutoff_parameter as f64
                || row[6] != q_parameter as f64
            {
                return Err(PyValueError::new_err("Invalid synth runtime filter"));
            }
            Ok(FilterDefinition {
                response,
                stages,
                boundary: if boundary == 0 {
                    FilterBoundary::Error
                } else {
                    FilterBoundary::Clamp
                },
                minimum_hz: row[3],
                maximum_hz: row[4],
                cutoff_parameter,
                q_parameter,
            })
        })
        .collect()
}

fn initial_lfo(definition: &LfoDefinition, at: Time) -> NativeResult<LfoPlayback> {
    Ok(LfoPlayback {
        core: definition.body.initial(at).map_err(core_error)?,
        ordinal: 0,
    })
}

fn lfo_command(
    definition: &LfoDefinition,
    state: &mut LfoPlayback,
    at: Time,
    command: Command,
) -> NativeResult<()> {
    let ordinal = state
        .ordinal
        .checked_add(1)
        .ok_or_else(|| core_error(engelfo::Error::Overflow))?;
    definition
        .body
        .command(&mut state.core, at, ordinal, command)
        .map_err(core_error)?;
    state.ordinal = ordinal;
    Ok(())
}

fn control_time(value: f64) -> NativeResult<Time> {
    // Public numeric commands use the same decimal value as Python Fraction(str(value)).
    let mut bytes = [0; 512];
    let mut output = Cursor::new(bytes.as_mut_slice());
    write!(&mut output, "{value}").map_err(|_| core_error(engelfo::Error::Overflow))?;
    let length = output.position() as usize;
    let text = std::str::from_utf8(&bytes[..length]).expect("ASCII numeric formatting");
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    let denominator = 10_i64
        .checked_pow(fraction.len() as u32)
        .ok_or_else(|| core_error(engelfo::Error::Overflow))?;
    let whole = whole
        .parse::<i64>()
        .map_err(|_| core_error(engelfo::Error::Overflow))?;
    let fraction = if fraction.is_empty() {
        0
    } else {
        fraction
            .parse::<i64>()
            .map_err(|_| core_error(engelfo::Error::Overflow))?
    };
    let numerator = whole
        .checked_mul(denominator)
        .and_then(|n| {
            if text.starts_with('-') {
                n.checked_sub(fraction)
            } else {
                n.checked_add(fraction)
            }
        })
        .ok_or_else(|| core_error(engelfo::Error::Overflow))?;
    Time::new(numerator, denominator).map_err(core_error)
}

fn core_error(error: engelfo::Error) -> NativeError {
    NativeError::Core(error)
}

fn ratio_time(value: (i64, i64)) -> NativeResult<Time> {
    Time::new(value.0, value.1).map_err(core_error)
}

fn advance_ramp(value: &mut f64, step: f64, remaining: &mut usize) {
    if *remaining > 0 {
        *value += step;
        *remaining -= 1;
    }
}

fn valid_envelfo_owners(owners: &[usize]) -> bool {
    owners
        .iter()
        .enumerate()
        .all(|(index, owner)| *owner <= index && owners[*owner] == *owner)
}
