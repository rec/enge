//! Persistent DSP state and processing shared by effect graph owners.

mod auto_pan;
mod bitcrusher;
mod captured_buffer;
mod click_reducer;
pub(crate) mod controls;
pub(crate) mod convolution;
mod frequency_shifter;
mod highpass;
pub(crate) mod hysteresis_distortion;
mod limiter;
mod lofi;
mod looper;
mod matrix;
mod mixer;
mod multiband;
mod octave;
mod oversampled_compressor;
mod oversampled_gate;
mod peak_follower_limiter;
mod phaser;
mod pitch_tracker;
pub(crate) mod plate_reverb;
mod rectifier;
mod resonant;
mod reverb;
mod spectral_blur;
mod spectral_delay;
mod spectral_denoiser;
mod spectral_freeze;
mod spectral_morph;
mod spectral_transform;
mod state;
pub(crate) mod sympathetic_strings;
mod transient;
mod waveshaper;

use crate::amplitude::frame_time;
use crate::compressor;
use crate::effects::preparation::PreparedEffectGraph;
use crate::error::{NativeError, NativeResult};
use crate::queue::{ActionBatch, BATCH_ACTIONS};
use crate::runtime::controls::ControlBank;
use crate::runtime::generators::GeneratorBank;
use crate::runtime::routes::RoutePlan;
use auto_pan::AutoPan;
use captured_buffer::CapturedBuffer;
use click_reducer::ClickReducer;
use frequency_shifter::FrequencyShifter;
use highpass::Highpass;
use hysteresis_distortion::HysteresisDistortion;
use lofi::Lofi;
use looper::Looper;
use matrix::RoutingMatrix;
use mixer::Mixer;
use numpy::ndarray::{Array2, Array3, ArrayView1, Axis, Slice};
use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use oversampled_compressor::OversampledCompressor;
use oversampled_gate::OversampledGate;
use peak_follower_limiter::PeakFollowerLimiter;
use phaser::Phaser;
use pitch_tracker::PitchTracker;
use plate_reverb::PlateReverb;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rectifier::Rectifier;
use reverb::Reverb;
use rtrb::{Consumer, Producer, RingBuffer};
use spectral_blur::SpectralBlur;
use spectral_delay::SpectralDelay;
use spectral_denoiser::SpectralDenoiser;
use spectral_freeze::SpectralFreeze;
use spectral_morph::SpectralMorph;
use std::f64::consts::PI;
use sympathetic_strings::SympatheticStrings;
use ufor::effects::SPECTRAL_FREEZE_WINDOW_FRAMES;
use ufor::effects::actions::LooperCommand;
use ufor::effects::delay::{self as delay_math, LinearTap, ReadHead};
use ufor::effects::dynamics::{self, GateState};
use ufor::effects::granular;
use ufor::effects::mix::absolute_row_sum;
use ufor::effects::peak::Follower;
use ufor::effects::waveshaper::Curve;
use ufor::envelfo::Waveform;
use ufor::modulation::math::Mapping;
use ufor::samples::processing::FilterBoundary;
use waveshaper::Waveshaper;

#[pyclass(unsendable)]
pub(crate) struct EffectRuntime {
    filter_coefficients: Vec<FilterCoefficients>,
    compressor_coefficients: Vec<compressor::Coefficients>,
    follower_coefficients: Vec<Follower>,
    kinds: Vec<u8>,
    rate: f64,
    main_input: usize,
    tail_thresholds: Vec<f64>,
    ended: Vec<bool>,
    pub(crate) stopped: bool,
    pub(crate) widths: Vec<usize>,
    pub(crate) input_routes: Vec<Vec<i64>>,
    pub(crate) inputs: Array3<f64>,
    sources: Array2<i64>,
    port_names: Vec<Vec<String>>,
    pub(crate) controls: controls::Controls,
    follower_levels: Vec<f64>,
    held_follower_levels: Vec<Option<f64>>,
    pitch_trackers: Vec<Option<PitchTracker>>,
    output_source: usize,
    pub(crate) parameters: Array2<f64>,
    resolved: Array2<f64>,
    pub(crate) generators: Option<EffectGenerators>,
    ramps: Array2<Option<ParameterRamp>>,
    filter_rows: Vec<EffectFilter>,
    filter_states: Array3<f64>,
    granulators: Vec<Option<LiveGranulator>>,
    tap_delays: Vec<Option<LiveTapDelay>>,
    modulated_delays: Vec<Option<LiveModulatedDelay>>,
    reductions: Vec<f64>,
    reverbs: Vec<Option<Reverb>>,
    waveshapers: Vec<Option<Waveshaper>>,
    rectifiers: Vec<Option<Rectifier>>,
    lofi: Vec<Option<Lofi>>,
    auto_pans: Vec<Option<AutoPan>>,
    peak_follower_limiters: Vec<Option<PeakFollowerLimiter>>,
    oversampled_gates: Vec<Option<OversampledGate>>,
    oversampled_compressors: Vec<Option<OversampledCompressor>>,
    sympathetic_strings: Vec<Option<SympatheticStrings>>,
    hysteresis_distortions: Vec<Option<HysteresisDistortion>>,
    plate_reverbs: Vec<Option<PlateReverb>>,
    frequency_shifters: Vec<Option<FrequencyShifter>>,
    captured_buffers: Vec<Option<CapturedBuffer>>,
    loopers: Vec<Option<Looper>>,
    spectral_freezes: Vec<Option<SpectralFreeze>>,
    spectral_blurs: Vec<Option<SpectralBlur>>,
    spectral_delays: Vec<Option<SpectralDelay>>,
    spectral_morphs: Vec<Option<SpectralMorph>>,
    click_reducers: Vec<Option<ClickReducer>>,
    spectral_denoisers: Vec<Option<SpectralDenoiser>>,
    phasers: Vec<Option<Phaser>>,
    highpasses: Vec<Option<Highpass>>,
    resonants: Vec<Option<resonant::ResonantDelay>>,
    convolutions: Vec<Option<convolution::Convolution>>,
    bitcrushers: Vec<Option<bitcrusher::Bitcrusher>>,
    octaves: Vec<Option<octave::Octave>>,
    limiters: Vec<Option<limiter::Limiter>>,
    transients: Vec<Option<transient::Transient>>,
    multibands: Vec<Option<multiband::Multiband>>,
    matrices: Vec<Option<RoutingMatrix>>,
    mixers: Vec<Option<Mixer>>,
    crossfader_laws: Vec<Option<bool>>,
    gates: Vec<Option<GateState>>,
    expansion_gains: Vec<f64>,
    alignment: Vec<Vec<Option<Alignment>>>,
    port_values: Array3<f64>,
    port_ended: Array2<bool>,
    dry: Vec<f64>,
    control_delays: Vec<Vec<Option<ControlDelay>>>,
    values: Array2<f64>,
    wet: Vec<f64>,
    filtered: Vec<f64>,
    routed: Vec<f64>,
    pub(crate) producer: Producer<ActionBatch>,
    pub(crate) consumer: Consumer<ActionBatch>,
    pub(crate) action_scratch: Vec<f64>,
    pub(crate) action_count: usize,
}

#[derive(Clone, PartialEq)]
struct EffectFilter {
    node: usize,
    design: FilterDesign,
    parameter: usize,
    state_floor: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum FilterDesign {
    Resonant {
        response: u8,
        minimum: f64,
        maximum: f64,
        boundary: FilterBoundary,
    },
    Equalizer {
        response: ufor::samples::processing::EqualizerResponse,
        width_is_octaves: bool,
    },
}

impl EffectFilter {
    fn addresses(&self, node: usize, parameter: usize) -> bool {
        let width = match self.design {
            FilterDesign::Resonant { .. } => 2,
            FilterDesign::Equalizer { .. } => 3,
        };
        self.node == node && (self.parameter..self.parameter + width).contains(&parameter)
    }
}

enum FilterCoefficients {
    Resonant(crate::filters::Coefficients),
    Equalizer {
        inputs: [f64; 3],
        coefficients: [f64; 5],
    },
}

enum ResolvedFilter {
    Resonant(u8, ufor::effects::state_variable::Coefficients),
    Equalizer([f64; 5]),
}

impl ResolvedFilter {
    fn step(&self, input: f64, memory: [f64; 2]) -> (f64, [f64; 2]) {
        match self {
            Self::Equalizer(coefficients) => {
                crate::filters::biquad_step(input, memory, *coefficients)
            }
            Self::Resonant(response, coefficients) => {
                let step = coefficients.step(input, memory);
                let output = match response {
                    0 => step.low,
                    1 => input - step.band - step.low,
                    2 => step.band,
                    _ => input - step.band,
                };
                (output, step.state)
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct EffectSnapshot {
    kinds: Vec<u8>,
    rate: f64,
    main_input: usize,
    tail_thresholds: Vec<f64>,
    ended: Vec<bool>,
    stopped: bool,
    widths: Vec<usize>,
    input_routes: Vec<Vec<i64>>,
    sources: Array2<i64>,
    port_names: Vec<Vec<String>>,
    controls: controls::Controls,
    follower_levels: Vec<f64>,
    held_follower_levels: Vec<Option<f64>>,
    pitch_trackers: Vec<Option<PitchTracker>>,
    output_source: usize,
    parameters: Array2<f64>,
    generators: Option<EffectGenerators>,
    ramps: Array2<Option<ParameterRamp>>,
    filter_rows: Vec<EffectFilter>,
    filter_states: Array3<f64>,
    granulators: Vec<Option<LiveGranulator>>,
    tap_delays: Vec<Option<LiveTapDelay>>,
    modulated_delays: Vec<Option<LiveModulatedDelay>>,
    reductions: Vec<f64>,
    reverbs: Vec<Option<Reverb>>,
    waveshapers: Vec<Option<Waveshaper>>,
    rectifiers: Vec<Option<Rectifier>>,
    lofi: Vec<Option<Lofi>>,
    auto_pans: Vec<Option<AutoPan>>,
    peak_follower_limiters: Vec<Option<PeakFollowerLimiter>>,
    oversampled_gates: Vec<Option<OversampledGate>>,
    oversampled_compressors: Vec<Option<OversampledCompressor>>,
    sympathetic_strings: Vec<Option<SympatheticStrings>>,
    hysteresis_distortions: Vec<Option<HysteresisDistortion>>,
    plate_reverbs: Vec<Option<PlateReverb>>,
    frequency_shifters: Vec<Option<FrequencyShifter>>,
    captured_buffers: Vec<Option<CapturedBuffer>>,
    loopers: Vec<Option<Looper>>,
    spectral_freezes: Vec<Option<SpectralFreeze>>,
    spectral_blurs: Vec<Option<SpectralBlur>>,
    spectral_delays: Vec<Option<SpectralDelay>>,
    spectral_morphs: Vec<Option<SpectralMorph>>,
    click_reducers: Vec<Option<ClickReducer>>,
    spectral_denoisers: Vec<Option<SpectralDenoiser>>,
    phasers: Vec<Option<Phaser>>,
    highpasses: Vec<Option<Highpass>>,
    resonants: Vec<Option<resonant::ResonantDelay>>,
    convolutions: Vec<Option<convolution::Convolution>>,
    bitcrushers: Vec<Option<bitcrusher::Bitcrusher>>,
    octaves: Vec<Option<octave::Octave>>,
    limiters: Vec<Option<limiter::Limiter>>,
    transients: Vec<Option<transient::Transient>>,
    multibands: Vec<Option<multiband::Multiband>>,
    mixers: Vec<Option<Mixer>>,
    gates: Vec<Option<GateState>>,
    expansion_gains: Vec<f64>,
    alignment: Vec<Vec<Option<Alignment>>>,
    control_delays: Vec<Vec<Option<ControlDelay>>>,
}

#[derive(Clone)]
struct ControlDelay {
    history: Vec<f64>,
    write: usize,
}

#[derive(Clone, Copy)]
struct ParameterRamp {
    start: f64,
    target: f64,
    duration: usize,
    remaining: usize,
}

impl ParameterRamp {
    fn value(self) -> f64 {
        if self.remaining == 0 {
            return self.target;
        }
        let fraction = (self.duration - self.remaining) as f64 / self.duration as f64;
        self.start + (self.target - self.start) * fraction
    }
}

#[derive(Clone)]
struct Alignment {
    history: Array2<f64>,
    write: usize,
    remaining: usize,
}

#[derive(Clone)]
pub(crate) struct EffectGenerators {
    pub(crate) bank: GeneratorBank,
    pub(crate) controls: ControlBank,
    pub(crate) route_plan: RoutePlan,
    pub(crate) maps: Vec<Vec<Mapping>>,
    pub(crate) targets: Vec<usize>,
    pub(crate) partials: Vec<f64>,
}

pub(crate) type EffectGeneratorMaps = Vec<Vec<(usize, Vec<(f64, f64)>)>>;
type EffectRamps = Vec<(usize, usize, f64, f64, usize, usize)>;

impl EffectGenerators {
    fn observe(&mut self, frame: usize) -> NativeResult<()> {
        self.bank.settle_patches(&[true], frame, true)?;
        self.bank.observe_patch(0, frame, &self.controls, None)
    }

    fn release(&mut self, frame: usize) -> NativeResult<()> {
        self.bank.release_voice(0, frame, frame, frame_time(0.0)?)?;
        Ok(())
    }

    fn replay(&mut self, end: usize, release: Option<usize>) -> NativeResult<()> {
        self.bank.start_patch(0, 0)?;
        for frame in 0..end {
            if release == Some(frame) {
                self.release(frame)?;
            }
            self.observe(frame)?;
        }
        if let Some(frame) = release.filter(|frame| *frame >= end) {
            self.release(frame)?;
        }
        Ok(())
    }
}

#[derive(Clone)]
struct LiveGranulator {
    history: Array2<f64>,
    history_start: i64,
    history_len: usize,
    history_write: usize,
    grains: Vec<LiveGrain>,
    phase: f64,
    counter: u64,
    frame: usize,
    frozen: bool,
    frozen_start: i64,
    order: Vec<usize>,
    active_count: usize,
    freeze_crossfade_frames: usize,
    maximum_duration_seconds: f64,
}

#[derive(Clone)]
struct LiveTapDelay {
    damping: Option<Highpass>,
    feedback_matrix: Option<RoutingMatrix>,
    history: Array2<f64>,
    write: usize,
    heads: Vec<ReadHead>,
    current: usize,
    fade_frames: usize,
    state_floor: f64,
    non_silent: usize,
}

#[derive(Clone)]
struct LiveModulatedDelay {
    history: Array2<f64>,
    write: usize,
    phase: f64,
    waveform: Waveform,
    phase_offsets: Vec<f64>,
    state_floor: f64,
    non_silent: usize,
}

#[derive(Clone)]
struct LiveGrain {
    samples: Array2<f64>,
    len: usize,
    index: usize,
    gain: f64,
    active: bool,
}

#[pymethods]
impl EffectRuntime {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (kinds, sources, parameters, output_source, filters, granulators, tap_delays, modulated_delays, widths, main_input, tail_thresholds, port_names, control_plan, impulses, rate, *, maximum_block_frames=1))]
    fn py_new(
        kinds: Vec<u8>,
        sources: PyReadonlyArray2<'_, i64>,
        parameters: PyReadonlyArray2<'_, f64>,
        output_source: usize,
        filters: PyReadonlyArray2<'_, f64>,
        granulators: PyReadonlyArray2<'_, i64>,
        tap_delays: PyReadonlyArray2<'_, i64>,
        modulated_delays: PyReadonlyArray2<'_, f64>,
        widths: Vec<usize>,
        main_input: usize,
        tail_thresholds: Vec<f64>,
        port_names: Vec<Vec<String>>,
        control_plan: controls::Definitions,
        impulses: convolution::Definitions<'_>,
        rate: f64,
        maximum_block_frames: usize,
    ) -> PyResult<Self> {
        let inputs = widths
            .len()
            .checked_sub(kinds.len())
            .ok_or_else(|| PyValueError::new_err("Invalid native effect port widths"))?;
        Self::new(
            kinds,
            sources,
            parameters,
            output_source,
            filters,
            granulators,
            tap_delays,
            modulated_delays,
            rate,
            widths,
            main_input,
            tail_thresholds,
            port_names,
            control_plan,
            impulses,
            vec![vec![-2]; inputs],
            maximum_block_frames,
            BATCH_ACTIONS,
            1,
        )
    }

    #[pyo3(signature = (generators, maps, *, route_order=None))]
    pub(crate) fn set_effect_generators(
        &mut self,
        generators: &GeneratorBank,
        maps: EffectGeneratorMaps,
        route_order: Option<Vec<(usize, usize)>>,
    ) -> PyResult<()> {
        let targets: Vec<_> = self
            .controls
            .definitions
            .1
            .iter()
            .enumerate()
            .filter_map(|(index, route)| (route.1 == -1).then_some(index))
            .collect();
        if self.generators.is_some()
            || generators.has_stage_capture()
            || generators.rate != self.rate
            || generators.patch_states.len() != 1
            || generators.parameter_count != targets.len()
            || maps.len() != 4
        {
            return Err(PyValueError::new_err("Invalid live effect generator setup"));
        }
        let mut maps = maps
            .into_iter()
            .enumerate()
            .map(|(kind, maps)| generators.prepare_route_maps(kind + 1, maps))
            .collect::<PyResult<Vec<_>>>()?;
        maps.insert(0, Vec::new());
        let mut bank = generators.clone();
        bank.prepare_patch(0)?;
        bank.start_patch(0, 0)?;
        let controls = ControlBank::new(Vec::new(), Vec::new(), 1, 0);
        let route_plan = RoutePlan::prepare(
            targets.len(),
            route_order.as_deref(),
            &maps,
            &controls,
            Some(&bank),
        )?;
        self.generators = Some(EffectGenerators {
            bank,
            controls,
            route_plan,
            partials: vec![0.0; maps.iter().map(Vec::len).sum()],
            maps,
            targets,
        });
        Ok(())
    }

    fn render_block<'py>(
        &mut self,
        py: Python<'py>,
        start: usize,
        inputs: Vec<PyReadonlyArray2<'_, f64>>,
        graph: &PreparedEffectGraph,
        documents: Vec<String>,
        stopped: bool,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Option<usize>)> {
        let frames = inputs.first().map_or(0, |input| input.shape()[0]);
        if inputs.len() != self.input_routes.len()
            || frames == 0
            || frames > self.inputs.shape()[1]
            || inputs.iter().enumerate().any(|(index, input)| {
                input.shape() != [frames, self.widths[index]]
                    || input.as_array().iter().any(|value| !value.is_finite())
            })
        {
            return Err(PyValueError::new_err("Invalid native effect block"));
        }
        let overflow = || PyValueError::new_err("Effect frame overflow");
        let end = start
            .checked_add(frames)
            .and_then(|end| i64::try_from(end).ok())
            .ok_or_else(overflow)?;
        let actions = graph.encode_actions(
            py,
            documents,
            i64::try_from(start).map_err(|_| overflow())?,
            end,
        )?;
        let actions = actions.readonly();
        let actions = actions.as_array();
        for (index, input) in inputs.iter().enumerate() {
            let mut buffer = self.inputs.index_axis_mut(Axis(0), index);
            buffer.slice_axis_inplace(Axis(0), Slice::from(..frames));
            buffer.slice_axis_inplace(Axis(1), Slice::from(..self.widths[index]));
            buffer.assign(&input.as_array());
        }
        self.action_scratch.resize(actions.len(), 0.0);
        for (target, value) in self.action_scratch.iter_mut().zip(actions.iter()) {
            *target = *value;
        }
        self.action_count = actions.nrows();
        self.stopped |= stopped;
        let mut output = Array2::zeros((frames, self.widths[self.output_source]));
        let stopped_at = self.process(&mut output, frames, start);
        self.action_count = 0;
        let stopped_at = stopped_at?;
        if output.iter().any(|value| !value.is_finite()) {
            return Err(PyValueError::new_err("Non-finite native effect output"));
        }
        Ok((output.into_pyarray(py), stopped_at))
    }

    fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.export_processors(py)
    }

    fn export_generator_state(&self) -> PyResult<Option<String>> {
        match &self.generators {
            Some(generators) => generators.bank.effect_patch_snapshot(),
            None => Ok(None),
        }
    }

    #[pyo3(signature = (values, frame, ramps, ended, stopped_at, generator_state=None))]
    fn import_state(
        &mut self,
        values: Vec<Bound<'_, PyDict>>,
        frame: usize,
        ramps: EffectRamps,
        ended: Vec<Option<usize>>,
        stopped_at: Option<usize>,
        generator_state: Option<&str>,
    ) -> PyResult<()> {
        if ended.len() != self.input_routes.len()
            || ended.iter().flatten().any(|at| *at >= frame)
            || stopped_at.is_some_and(|at| at > frame)
        {
            return Err(PyValueError::new_err("Invalid offline effect timeline"));
        }
        let mut snapshot = self.snapshot();
        snapshot.ramps.fill(None);
        for (node, parameter, start, target, duration, remaining) in ramps {
            let index = (node, parameter);
            if !start.is_finite()
                || !target.is_finite()
                || remaining > duration
                || snapshot.parameters.get(index).is_none()
            {
                return Err(PyValueError::new_err(
                    "Invalid offline effect parameter ramp",
                ));
            }
            let ramp = ParameterRamp {
                start,
                target,
                duration,
                remaining,
            };
            snapshot.parameters[index] = ramp.value();
            snapshot.ramps[index] = (remaining != 0).then_some(ramp);
        }
        snapshot.ended.fill(false);
        for (active, at) in snapshot.ended.iter_mut().zip(&ended) {
            *active = at.is_some();
        }
        snapshot.stopped = stopped_at.is_some();
        match (&mut snapshot.generators, generator_state) {
            (Some(generators), Some(state)) => generators.bank.restore_effect_patch(state)?,
            (Some(generators), None) => {
                generators.replay(stopped_at.unwrap_or(frame), ended[self.main_input])?;
            }
            (None, Some(_)) => {
                return Err(PyValueError::new_err(
                    "Effect snapshot has no prepared Patch",
                ));
            }
            (None, None) => {}
        }
        self.import_processors(values, frame, snapshot)
    }
}

impl EffectRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        kinds: Vec<u8>,
        sources: PyReadonlyArray2<'_, i64>,
        parameters: PyReadonlyArray2<'_, f64>,
        output_source: usize,
        filters: PyReadonlyArray2<'_, f64>,
        granulators: PyReadonlyArray2<'_, i64>,
        tap_delays: PyReadonlyArray2<'_, i64>,
        modulated_delays: PyReadonlyArray2<'_, f64>,
        rate: f64,
        widths: Vec<usize>,
        main_input: usize,
        tail_thresholds: Vec<f64>,
        port_names: Vec<Vec<String>>,
        control_plan: controls::Definitions,
        impulses: convolution::Definitions<'_>,
        input_routes: Vec<Vec<i64>>,
        maximum_block_frames: usize,
        action_capacity: usize,
        batch_capacity: usize,
    ) -> PyResult<Self> {
        let nodes = kinds.len();
        let inputs = input_routes.len();
        let channels = widths.iter().copied().max().unwrap_or(0);
        let maximum_ports = port_names.iter().map(Vec::len).max().unwrap_or(0).max(2);
        if kinds.iter().any(|v| !matches!(*v, 0..=38 | 40..=45))
            || !rate.is_finite()
            || rate <= 0.0
            || maximum_block_frames == 0
            || action_capacity < BATCH_ACTIONS
            || batch_capacity == 0
            || inputs == 0
            || main_input >= inputs
            || tail_thresholds.len() != nodes
            || tail_thresholds.iter().enumerate().any(|(node, value)| {
                !value.is_finite()
                    || if matches!(
                        kinds[node],
                        2 | 5 | 6 | 8 | 9 | 10 | 14 | 17 | 18 | 21 | 24 | 25
                    ) {
                        *value <= 0.0
                    } else {
                        *value != 0.0
                    }
            })
            || widths.len() != inputs + nodes
            || widths.contains(&0)
            || port_names.len() != nodes
            || sources.shape() != [nodes, maximum_ports]
            || parameters.shape()[0] != nodes
            || parameters.shape()[1] < 3
            || parameters.as_array().iter().any(|v| !v.is_finite())
            || parameters
                .as_array()
                .column(1)
                .iter()
                .any(|v| !(0.0..=1.0).contains(v))
            || parameters
                .as_array()
                .column(2)
                .iter()
                .any(|v| !(0.0..=1.0).contains(v))
            || output_source >= inputs + nodes
            || output_source
                .checked_sub(inputs)
                .and_then(|n| kinds.get(n))
                .is_some_and(|k| *k == 14)
            || filters.shape()[1] != 7
            || filters.as_array().iter().any(|v| !v.is_finite())
            || granulators.shape()[1] != 4
            || tap_delays.shape()[1] != 3
            || modulated_delays.shape()[1] != channels + 3
            || modulated_delays.as_array().iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err("Invalid live effect graph"));
        }
        for (node, kind) in kinds.iter().enumerate() {
            if *kind == 19 {
                let values = parameters.as_array();
                let frames = values[[node, 0]] as usize;
                if values[[node, 0]] != frames as f64
                    || !frames.is_power_of_two()
                    || frames.checked_mul(2).is_none()
                    || values[[node, 1]] != 1.0
                    || values[[node, 2]] != 1.0
                {
                    return Err(PyValueError::new_err(
                        "Invalid convolution partition profile",
                    ));
                }
            }
        }
        let sources = sources.as_array().to_owned();
        for node in 0..nodes {
            let names = &port_names[node];
            let expected: &[&str] = match kinds[node] {
                1 | 42 => &["carrier", "modulator"],
                7 | 15 | 16 => &["input", "detector"],
                13 => &["first", "second"],
                _ => &["input"],
            };
            if names.is_empty()
                || names
                    .iter()
                    .enumerate()
                    .any(|(i, n)| n.is_empty() || names[..i].contains(n))
                || (kinds[node] != 12
                    && names
                        .iter()
                        .map(String::as_str)
                        .ne(expected.iter().copied()))
            {
                return Err(PyValueError::new_err("Invalid effect port names"));
            }
            let ports = names.len();
            for port in 0..ports {
                let source = sources[[node, port]];
                if source < 0 || source as usize >= node + inputs {
                    return Err(PyValueError::new_err(
                        "Effect source must precede its consumer",
                    ));
                }
                if (source as usize)
                    .checked_sub(inputs)
                    .and_then(|n| kinds.get(n))
                    .is_some_and(|k| matches!(*k, 14 | 45))
                {
                    return Err(PyValueError::new_err(
                        "Follower analysis cannot feed an audio port",
                    ));
                }
                if kinds[node] == 8 {
                    if !matches!(widths[source as usize], 1 | 2) || widths[node + inputs] != 2 {
                        return Err(PyValueError::new_err("Invalid reverb channel widths"));
                    }
                } else if !(matches!(kinds[node], 11 | 14 | 19)
                    || matches!(kinds[node], 7 | 15 | 16) && port == 1)
                    && widths[source as usize] != widths[node + inputs]
                {
                    return Err(PyValueError::new_err(
                        "Effect input and output widths differ",
                    ));
                }
            }
            if matches!(kinds[node], 7 | 25) {
                let dynamic = kinds[node] == 25;
                if parameters.shape()[1] < if dynamic { 10 } else { 8 } {
                    return Err(PyValueError::new_err("Missing compressor parameters"));
                }
                let values = parameters.as_array();
                compressor::gain(
                    0.0,
                    [
                        values[[node, 0]],
                        values[[node, if dynamic { 5 } else { 3 }]],
                        values[[node, if dynamic { 6 } else { 4 }]],
                        values[[node, if dynamic { 7 } else { 5 }]],
                        values[[node, if dynamic { 8 } else { 6 }]],
                        if dynamic { 0.0 } else { values[[node, 7]] },
                    ],
                    0.0,
                    rate,
                    &mut compressor::Coefficients::default(),
                    if dynamic {
                        -values[[node, 9]]
                    } else {
                        f64::NEG_INFINITY
                    },
                )?;
            }
        }
        let mut latencies = vec![0; nodes + inputs];
        let mut alignment = Vec::with_capacity(nodes);
        let mut waveshapers = (0..nodes).map(|_| None).collect::<Vec<_>>();
        let mut rectifiers = (0..nodes).map(|_| None).collect::<Vec<_>>();
        let mut lofi = (0..nodes).map(|_| None).collect::<Vec<_>>();
        let mut auto_pans = (0..nodes).map(|_| None).collect::<Vec<_>>();
        let mut peak_follower_limiters = vec![None; nodes];
        let mut oversampled_gates = vec![None; nodes];
        let mut oversampled_compressors = vec![None; nodes];
        let mut sympathetic_strings = vec![None; nodes];
        let mut hysteresis_distortions = vec![None; nodes];
        let mut plate_reverbs = vec![None; nodes];
        let mut frequency_shifters = (0..nodes).map(|_| None).collect::<Vec<_>>();
        for (node, kind) in kinds.iter().enumerate() {
            if *kind == 38 {
                if widths[node + inputs] != 2 || parameters.shape()[1] < 12 {
                    return Err(PyValueError::new_err(
                        "Invalid plate reverb layout or settings",
                    ));
                }
                let values = parameters.as_array();
                plate_reverbs[node] = Some(PlateReverb::new(
                    rate,
                    [0, 3, 4, 5, 6, 7, 8, 9, 10, 11].map(|column| values[[node, column]]),
                )?);
            }
            if *kind == 37 {
                if parameters.shape()[1] < 6 {
                    return Err(PyValueError::new_err(
                        "Missing hysteresis distortion settings",
                    ));
                }
                let values = parameters.as_array();
                hysteresis_distortions[node] = Some(HysteresisDistortion::new(
                    widths[node + inputs],
                    [0, 3, 4, 5].map(|column| values[[node, column]]),
                    rate,
                )?);
            }
            if *kind == 36 {
                if widths[node + inputs] != 2 || parameters.shape()[1] < 4 {
                    return Err(PyValueError::new_err(
                        "Invalid sympathetic strings layout or settings",
                    ));
                }
                let values = parameters.as_array();
                sympathetic_strings[node] = Some(SympatheticStrings::new(
                    values[[node, 0]],
                    values[[node, 3]],
                    rate,
                )?);
            }
            if *kind == 35 {
                if parameters.shape()[1] < 8 {
                    return Err(PyValueError::new_err(
                        "Missing oversampled compressor settings",
                    ));
                }
                let values = parameters.as_array();
                oversampled_compressors[node] = Some(OversampledCompressor::new(
                    widths[node + inputs],
                    [0, 3, 4, 5, 6, 7].map(|column| values[[node, column]]),
                    values.get((node, 8)).copied().unwrap_or(0.0),
                )?);
            }
            if *kind == 34 {
                if parameters.shape()[1] < 7 {
                    return Err(PyValueError::new_err("Missing oversampled gate settings"));
                }
                let values = parameters.as_array();
                oversampled_gates[node] = Some(OversampledGate::new(
                    widths[node + inputs],
                    values[[node, 0]],
                    [values[[node, 3]], values[[node, 4]], values[[node, 5]]],
                    values[[node, 6]],
                    values.get((node, 7)).copied().unwrap_or(0.0),
                )?);
            }
            if *kind == 33 {
                if parameters.shape()[1] < 5 {
                    return Err(PyValueError::new_err(
                        "Missing peak follower limiter coefficients",
                    ));
                }
                let values = parameters.as_array();
                peak_follower_limiters[node] = Some(PeakFollowerLimiter::new(
                    widths[node + inputs],
                    [values[[node, 0]], values[[node, 3]], values[[node, 4]]],
                )?);
            }
            if *kind == 32 {
                if widths[node + inputs] != 2 || parameters.shape()[1] < 8 {
                    return Err(PyValueError::new_err(
                        "Invalid auto-pan layout or parameters",
                    ));
                }
                let values = parameters.as_array();
                auto_pans[node] = Some(AutoPan::new(
                    values[[node, 0]],
                    values[[node, 3]],
                    values[[node, 4]],
                    values[[node, 5]],
                    values[[node, 6]],
                    values[[node, 7]],
                )?);
            }
            if *kind == 31 {
                if parameters.shape()[1] < 4 {
                    return Err(PyValueError::new_err("Missing LoFi depths"));
                }
                let values = parameters.as_array();
                lofi[node] = Some(Lofi::new(
                    widths[node + inputs],
                    values[[node, 0]],
                    values[[node, 3]],
                    rate,
                )?);
            }
            if *kind == 30 {
                let amount = parameters.as_array()[[node, 0]];
                if !(0.0..=1.0).contains(&amount) {
                    return Err(PyValueError::new_err("Invalid rectifier amount"));
                }
                rectifiers[node] = Some(Rectifier::new(widths[node + inputs], amount));
            }
            if *kind == 26 {
                if !(-2000.0..=2000.0).contains(&parameters.as_array()[[node, 0]]) {
                    return Err(PyValueError::new_err("Invalid frequency shift"));
                }
                frequency_shifters[node] = Some(FrequencyShifter::new(widths[node + inputs]));
            }
        }
        let mut bitcrushers = (0..nodes).map(|_| None).collect::<Vec<_>>();
        let mut octaves = (0..nodes).map(|_| None).collect::<Vec<_>>();
        let mut limiters = (0..nodes).map(|_| None).collect::<Vec<_>>();
        let mut transients = (0..nodes).map(|_| None).collect::<Vec<_>>();
        let mut multibands = (0..nodes).map(|_| None).collect::<Vec<_>>();
        let mut captured_buffers = (0..nodes).map(|_| None).collect::<Vec<_>>();
        let mut loopers = (0..nodes).map(|_| None).collect::<Vec<_>>();
        for node in 0..nodes {
            let ports = port_names[node].len();
            let audio_arrival = (0..ports)
                .map(|port| latencies[sources[[node, port]] as usize])
                .max()
                .unwrap_or(0);
            let arrival = control_plan
                .1
                .iter()
                .filter_map(|r| {
                    let target = control_plan.0.get(r.0)?;
                    (target.0 == node && r.1 >= 0)
                        .then(|| latencies.get(inputs + r.1 as usize).copied().unwrap_or(0))
                })
                .fold(audio_arrival, usize::max);
            let mut delays = (0..ports).map(|_| None).collect::<Vec<_>>();
            for (port, delay) in delays.iter_mut().enumerate().take(ports) {
                let source = sources[[node, port]] as usize;
                let frames = arrival - latencies[source];
                if frames > 0 {
                    *delay = Some(Alignment {
                        history: Array2::zeros((frames, widths[source])),
                        write: 0,
                        remaining: frames,
                    });
                }
            }
            alignment.push(delays);
            if kinds[node] == 28 {
                let values = parameters.as_array();
                if values.ncols() < 5
                    || values[[node, 3]] < 1.0
                    || values[[node, 3]].fract() != 0.0
                    || values[[node, 3]] >= isize::MAX as f64
                    || values[[node, 4]] < 1.0
                    || values[[node, 4]].fract() != 0.0
                    || values[[node, 4]] >= isize::MAX as f64
                {
                    return Err(PyValueError::new_err("Invalid looper profile"));
                }
                let frames = values[[node, 3]] as usize;
                let capacity = values[[node, 4]] as usize;
                let channels = widths[inputs + node];
                if frames
                    .checked_mul(channels)
                    .is_none_or(|n| n > isize::MAX as usize / size_of::<f64>())
                    || capacity > isize::MAX as usize / size_of::<looper::ScheduledCommand>()
                {
                    return Err(PyValueError::new_err("Looper exceeds native storage"));
                }
                loopers[node] = Some(Looper::new(frames, channels, arrival, capacity));
            }
            if kinds[node] == 27 {
                let values = parameters.as_array();
                if values.ncols() < 6
                    || !matches!(values[[node, 3]], 0.0 | 1.0 | 2.0)
                    || !(0.0..=1.0).contains(&values[[node, 0]])
                    || (values[[node, 3]] != 1.0 && values[[node, 0]] != 0.0)
                    || values[[node, 4]] < 129.0
                    || values[[node, 4]].fract() != 0.0
                    || values[[node, 4]] > (rate * 2.0).round_ties_even()
                    || values[[node, 4]] >= isize::MAX as f64
                    || values[[node, 5]] < 1.0
                    || values[[node, 5]].fract() != 0.0
                    || values[[node, 5]] >= isize::MAX as f64
                {
                    return Err(PyValueError::new_err("Invalid captured buffer profile"));
                }
                let frames = values[[node, 4]] as usize;
                let capacity = values[[node, 5]] as usize;
                if frames
                    .checked_mul(widths[inputs + node])
                    .is_none_or(|n| n > isize::MAX as usize / size_of::<f64>())
                    || capacity > isize::MAX as usize / size_of::<captured_buffer::Command>()
                {
                    return Err(PyValueError::new_err(
                        "Captured buffer exceeds native storage",
                    ));
                }
                captured_buffers[node] = Some(CapturedBuffer::new(
                    frames,
                    widths[inputs + node],
                    match values[[node, 3]] {
                        0.0 => captured_buffer::Mode::Reverse,
                        1.0 => captured_buffer::Mode::Scrub,
                        _ => captured_buffer::Mode::Stutter,
                    },
                    arrival,
                    capacity,
                ));
            }
            if kinds[node] == 24 {
                let parameters = parameters.as_array();
                if parameters.ncols() < 25
                    || parameters[[node, 1]] != 1.0
                    || parameters[[node, 2]] != 1.0
                {
                    return Err(PyValueError::new_err("Invalid multiband fixed profile"));
                }
                let mut prepared = multiband::Multiband::new(
                    widths[inputs + node],
                    parameters[[node, 0]],
                    parameters[[node, 3]],
                    parameters[[node, 4]],
                    tail_thresholds[node],
                    rate,
                )?;
                let mut zero = vec![0.0; widths[inputs + node]];
                prepared.process(&mut zero, parameters.row(node), rate)?;
                multibands[node] = Some(prepared);
            }
            if kinds[node] == 23 {
                let values = parameters.as_array();
                if parameters.shape()[1] < 4
                    || !(-24.0..=24.0).contains(&values[[node, 0]])
                    || !(-24.0..=24.0).contains(&values[[node, 3]])
                {
                    return Err(PyValueError::new_err("Invalid transient shaper profile"));
                }
                transients[node] = Some(transient::Transient::default());
            }
            if kinds[node] == 22 {
                let values = parameters.as_array();
                if parameters.shape()[1] < 5
                    || values[[node, 0]] > 0.0
                    || values[[node, 3]] < 0.0
                    || values[[node, 4]] < 1.0
                    || values[[node, 4]].fract() != 0.0
                    || values[[node, 4]] >= isize::MAX as f64
                {
                    return Err(PyValueError::new_err("Invalid limiter profile"));
                }
                let frames = values[[node, 4]] as usize;
                if frames
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(widths[node + inputs]))
                    .is_none_or(|n| n > isize::MAX as usize / size_of::<f64>())
                {
                    return Err(PyValueError::new_err(
                        "Limiter history exceeds native storage",
                    ));
                }
                limiters[node] = Some(limiter::Limiter::new(frames, widths[node + inputs]));
            }
            if kinds[node] == 21 {
                let values = parameters.as_array();
                if parameters.shape()[1] < 6
                    || values[[node, 0]] <= 0.0
                    || values[[node, 3]] < 0.0
                    || values[[node, 4]] < 0.0
                    || values[[node, 5]] <= 0.0
                    || values[[node, 5]] >= tail_thresholds[node]
                {
                    return Err(PyValueError::new_err("Invalid octave divider profile"));
                }
                octaves[node] = Some(octave::Octave::new(widths[node + inputs]));
            }
            if kinds[node] == 20 {
                let values = parameters.as_array();
                if parameters.shape()[1] < 4
                    || !(1.0..=24.0).contains(&values[[node, 0]])
                    || values[[node, 0]].fract() != 0.0
                    || !(1.0..=65536.0).contains(&values[[node, 3]])
                    || values[[node, 3]].fract() != 0.0
                {
                    return Err(PyValueError::new_err("Invalid bitcrusher profile"));
                }
                bitcrushers[node] = Some(bitcrusher::Bitcrusher::new(widths[node + inputs]));
            }
            latencies[node + inputs] = arrival
                .checked_add(intrinsic_latency(
                    kinds[node],
                    parameters.as_array().row(node),
                ))
                .ok_or_else(|| PyValueError::new_err("Effect latency overflow"))?;
            if kinds[node] == 4 {
                let values = parameters.as_array();
                if parameters.shape()[1] < 6
                    || values[[node, 0]] <= 0.0
                    || !matches!(values[[node, 5]], 0.0 | 1.0 | 2.0 | 3.0 | 4.0)
                {
                    return Err(PyValueError::new_err("Invalid waveshaper profile"));
                }
                waveshapers[node] = Some(Waveshaper::new(
                    widths[node + inputs],
                    match values[[node, 5]] {
                        0.0 => Curve::Soft,
                        1.0 => Curve::Hard,
                        2.0 => Curve::Fold,
                        3.0 => Curve::HalfWave,
                        _ => Curve::FullWave,
                    },
                ));
            }
        }
        let mut filter_rows = Vec::with_capacity(filters.shape()[0]);
        let mut filter_coefficients = Vec::with_capacity(filters.shape()[0]);
        for row in filters.as_array().rows() {
            let node = row[0] as usize;
            let response = row[1] as u8;
            let parameter = row[2] as usize;
            if row[0] != node as f64
                || node >= nodes
                || !matches!(kinds[node], 2 | 25)
                || row[1] != response as f64
                || response > 6
                || row[2] != parameter as f64
                || parameter >= parameters.shape()[1].saturating_sub(1)
                || row[3] < 0.0
                || row[3] >= tail_thresholds[node]
            {
                return Err(PyValueError::new_err("Invalid live effect filter"));
            }
            let design = if response >= 4 {
                if kinds[node] != 2 {
                    return Err(PyValueError::new_err("Invalid live effect equalizer"));
                }
                use ufor::samples::processing::EqualizerResponse;
                let response = match response {
                    4 => EqualizerResponse::Peaking,
                    5 => EqualizerResponse::LowShelf,
                    6 => EqualizerResponse::HighShelf,
                    _ => return Err(PyValueError::new_err("Invalid live equalizer response")),
                };
                if parameter < 3
                    || parameter % 3 != 0
                    || parameter >= parameters.shape()[1].saturating_sub(2)
                    || row[3] <= 0.0
                    || !matches!(row[4], 0.0 | 1.0)
                    || row[5] != 0.0
                    || row[6] != 0.0
                {
                    return Err(PyValueError::new_err("Invalid live equalizer band"));
                }
                let width_is_octaves = row[4] == 1.0;
                let values = parameters.as_array();
                let inputs = std::array::from_fn(|i| values[[node, parameter + i]]);
                let [frequency, gain, width] = inputs;
                let coefficients = response
                    .try_biquad_coefficients(rate, frequency, gain, width, width_is_octaves)
                    .filter(|c| c.a2.abs() < 1.0 && c.a1.abs() < 1.0 + c.a2)
                    .ok_or_else(|| PyValueError::new_err("Invalid live equalizer band"))?;
                filter_coefficients.push(FilterCoefficients::Equalizer {
                    inputs,
                    coefficients: crate::filters::coefficients_array(coefficients),
                });
                FilterDesign::Equalizer {
                    response,
                    width_is_octaves,
                }
            } else {
                if row[4] <= 0.0
                    || row[5] < row[4]
                    || row[5] >= rate / 2.0
                    || !matches!(row[6], 0.0 | 1.0)
                {
                    return Err(PyValueError::new_err("Invalid live effect filter"));
                }
                filter_coefficients.push(FilterCoefficients::Resonant(
                    crate::filters::Coefficients::default(),
                ));
                FilterDesign::Resonant {
                    response,
                    minimum: row[4],
                    maximum: row[5],
                    boundary: if row[6] == 1.0 {
                        FilterBoundary::Clamp
                    } else {
                        FilterBoundary::Error
                    },
                }
            };
            filter_rows.push(EffectFilter {
                node,
                design,
                parameter,
                state_floor: row[3],
            });
        }
        for (node, kind) in kinds.iter().enumerate() {
            if *kind == 2 {
                let bands = filter_rows.iter().filter(|f| f.node == node);
                if bands
                    .clone()
                    .any(|f| matches!(f.design, FilterDesign::Equalizer { .. }))
                    && bands.enumerate().any(|(index, band)| {
                        !matches!(band.design, FilterDesign::Equalizer { .. })
                            || band.parameter != 3 + 3 * index
                    })
                {
                    return Err(PyValueError::new_err("Invalid live equalizer layout"));
                }
            } else if *kind == 25 {
                let mut rows = filter_rows.iter().filter(|f| f.node == node);
                let filter = rows
                    .next()
                    .ok_or_else(|| PyValueError::new_err("Missing dynamic EQ band"))?;
                let FilterDesign::Resonant {
                    response,
                    minimum,
                    maximum,
                    boundary,
                } = filter.design
                else {
                    return Err(PyValueError::new_err("Invalid dynamic EQ band"));
                };
                let values = parameters.as_array();
                if rows.next().is_some()
                    || response != 2
                    || filter.parameter != 3
                    || boundary != FilterBoundary::Error
                    || filter.state_floor <= 0.0
                    || values[[node, 3]] < minimum
                    || values[[node, 3]] > maximum
                    || values[[node, 4]] <= 0.0
                {
                    return Err(PyValueError::new_err("Invalid dynamic EQ band"));
                }
            }
        }
        let parameters = parameters.as_array().to_owned();
        let controls =
            controls::Controls::new(control_plan, &kinds, &latencies, inputs, parameters.view())?;
        let mut convolutions = (0..nodes).map(|_| None).collect::<Vec<_>>();
        let mut fft_planner = realfft::RealFftPlanner::new();
        let mut spectral_freezes = Vec::with_capacity(nodes);
        let mut spectral_blurs = Vec::with_capacity(nodes);
        let mut spectral_delays = Vec::with_capacity(nodes);
        let mut spectral_morphs = Vec::with_capacity(nodes);
        let mut click_reducers = Vec::with_capacity(nodes);
        let mut spectral_denoisers = Vec::with_capacity(nodes);
        let mut pitch_trackers = Vec::with_capacity(nodes);
        for (node, kind) in kinds.iter().enumerate() {
            pitch_trackers.push(if *kind == 45 {
                if widths[node + inputs] != 1
                    || parameters.ncols() < 7
                    || parameters[[node, 1]] != 1.0
                    || parameters[[node, 2]] != 1.0
                    || parameters[[node, 5]] != 0.0
                    || !matches!(parameters[[node, 6]], 0.0 | 1.0)
                {
                    return Err(PyValueError::new_err("Invalid pitch tracker profile"));
                }
                Some(PitchTracker::new(
                    rate,
                    parameters[[node, 0]],
                    parameters[[node, 3]],
                    parameters[[node, 4]],
                )?)
            } else {
                None
            });
            click_reducers.push(if *kind == 43 {
                let threshold = parameters[[node, 0]];
                if threshold <= 0.0 {
                    return Err(PyValueError::new_err("Invalid click reducer threshold"));
                }
                Some(ClickReducer::new(widths[node + inputs], threshold))
            } else {
                None
            });
            spectral_denoisers.push(if *kind == 44 {
                if parameters.ncols() < 4
                    || !(0.0..=1.0).contains(&parameters[[node, 0]])
                    || !(0.0..=1.0).contains(&parameters[[node, 3]])
                {
                    return Err(PyValueError::new_err("Invalid spectral denoiser profile"));
                }
                Some(SpectralDenoiser::new(
                    &mut fft_planner,
                    widths[node + inputs],
                    parameters[[node, 0]],
                    parameters[[node, 3]],
                )?)
            } else {
                None
            });
            spectral_morphs.push(if *kind == 42 {
                if !(0.0..=1.0).contains(&parameters[[node, 0]]) {
                    return Err(PyValueError::new_err("Invalid spectral morph ratio"));
                }
                Some(SpectralMorph::new(&mut fft_planner, widths[node + inputs])?)
            } else {
                None
            });
            spectral_freezes.push(if *kind == 29 {
                if parameters.ncols() < 10 || !matches!(parameters[[node, 8]], 0.0 | 1.0) {
                    return Err(PyValueError::new_err("Invalid spectral freeze profile"));
                }
                Some(SpectralFreeze::new(
                    &mut fft_planner,
                    widths[node + inputs],
                    parameters[[node, 8]] == 1.0,
                )?)
            } else {
                None
            });
            spectral_blurs.push(if *kind == 40 {
                if parameters.ncols() < 5
                    || !(1.0..=8.0).contains(&parameters[[node, 3]])
                    || !(0.0..=8.0).contains(&parameters[[node, 4]])
                    || parameters[[node, 3]].fract() != 0.0
                    || parameters[[node, 4]].fract() != 0.0
                {
                    return Err(PyValueError::new_err("Invalid spectral blur profile"));
                }
                Some(SpectralBlur::new(
                    &mut fft_planner,
                    widths[node + inputs],
                    parameters[[node, 3]] as usize,
                    parameters[[node, 4]] as usize,
                )?)
            } else {
                None
            });
            spectral_delays.push(if *kind == 41 {
                let count = parameters[[node, 0]];
                if !(1.0..=(SPECTRAL_FREEZE_WINDOW_FRAMES / 2 + 1) as f64).contains(&count)
                    || count.fract() != 0.0
                    || count as usize > (parameters.ncols() - 3) / 3
                {
                    return Err(PyValueError::new_err("Invalid spectral delay profile"));
                }
                let mut bands = Vec::with_capacity(count as usize);
                for index in 0..count as usize {
                    let start = 3 + 3 * index;
                    let upper = parameters[[node, start]];
                    let hops = parameters[[node, start + 1]];
                    if upper <= 0.0 || hops < 0.0 || upper.fract() != 0.0 || hops.fract() != 0.0 {
                        return Err(PyValueError::new_err("Invalid spectral delay band"));
                    }
                    bands.push((upper as usize, hops as usize, parameters[[node, start + 2]]));
                }
                Some(SpectralDelay::new(
                    &mut fft_planner,
                    widths[node + inputs],
                    &bands,
                )?)
            } else {
                None
            });
        }
        for (node, kernels) in impulses {
            if node >= nodes || kinds[node] != 19 || convolutions[node].is_some() {
                return Err(PyValueError::new_err("Invalid convolution setup node"));
            }
            convolutions[node] = Some(convolution::Convolution::new(
                &mut fft_planner,
                parameters[[node, 0]] as usize,
                widths[sources[[node, 0]] as usize],
                widths[node + inputs],
                kernels,
            )?);
        }
        if kinds
            .iter()
            .enumerate()
            .any(|(node, kind)| *kind == 19 && convolutions[node].is_none())
        {
            return Err(PyValueError::new_err("Missing convolution impulse kernels"));
        }
        let mut gates = (0..nodes).map(|_| None).collect::<Vec<_>>();
        for node in 0..nodes {
            if kinds[node] == 15 {
                if parameters.ncols() < 7 {
                    return Err(PyValueError::new_err("Missing gate parameters"));
                }
                let mut gate = GateState::default();
                gate.advance(
                    0.0,
                    [
                        parameters[[node, 0]],
                        parameters[[node, 3]],
                        parameters[[node, 4]],
                        parameters[[node, 5]],
                        parameters[[node, 6]],
                    ],
                    rate,
                )
                .map_err(|_| {
                    NativeError::Message("Invalid gate parameters or hold frame format")
                })?;
                gates[node] = Some(gate);
            } else if kinds[node] == 16 {
                if parameters.ncols() < 6 {
                    return Err(PyValueError::new_err("Missing expander parameters"));
                }
                dynamics::expand_gain(
                    1.0,
                    0.0,
                    [
                        parameters[[node, 0]],
                        parameters[[node, 3]],
                        parameters[[node, 4]],
                        parameters[[node, 5]],
                    ],
                    rate,
                )
                .map_err(|_| NativeError::Message("Invalid expander parameters"))?;
            }
        }
        for (node, parameter, _, maximum) in &controls.definitions.0 {
            if kinds[*node] == 15 && *parameter == 4 {
                dynamics::gate_hold_frames(*maximum, rate).map_err(|_| {
                    NativeError::Message("Gate hold cannot use the native frame format")
                })?;
            }
        }
        for node in 0..nodes {
            if kinds[node] == 14
                && (widths[inputs + node] != 1
                    || parameters.ncols() < 5
                    || parameters[[node, 0]] < 0.0
                    || parameters[[node, 3]] < 0.0
                    || parameters[[node, 4]] <= 0.0
                    || parameters[[node, 4]] >= tail_thresholds[node]
                    || parameters[[node, 1]] != 1.0
                    || parameters.get((node, 5)).is_some_and(|v| *v != 0.0)
                    || parameters
                        .get((node, 6))
                        .is_some_and(|v| !matches!(*v, 0.0 | 1.0))
                    || parameters[[node, 2]] != 1.0)
            {
                return Err(PyValueError::new_err("Invalid follower profile"));
            }
        }
        let mut mixers = (0..nodes).map(|_| None).collect::<Vec<_>>();
        let mut crossfader_laws = vec![None; nodes];
        for node in 0..nodes {
            if matches!(kinds[node], 12 | 13) {
                if parameters[[node, 1]] != 1.0 || parameters[[node, 2]] != 1.0 {
                    return Err(PyValueError::new_err(
                        "Routing processors have no mix or bypass",
                    ));
                }
                if kinds[node] == 12 {
                    mixers[node] = Some(Mixer::new(parameters.row(node), port_names[node].len())?);
                } else {
                    if parameters.ncols() < 4
                        || !(0.0..=1.0).contains(&parameters[[node, 0]])
                        || !matches!(parameters[[node, 3]], 0.0 | 1.0)
                    {
                        return Err(PyValueError::new_err("Invalid crossfader profile"));
                    }
                    crossfader_laws[node] = Some(parameters[[node, 3]] == 1.0);
                }
            }
        }
        let mut matrices = (0..nodes).map(|_| None).collect::<Vec<_>>();
        for node in 0..nodes {
            if kinds[node] == 11 {
                let columns = widths[sources[[node, 0]] as usize];
                let rows = widths[node + inputs];
                let size = rows
                    .checked_mul(columns)
                    .and_then(|size| size.checked_add(3))
                    .ok_or_else(|| PyValueError::new_err("Invalid routing matrix size"))?;
                if parameters.ncols() < size
                    || parameters[[node, 1]] != 1.0
                    || parameters[[node, 2]] != 1.0
                {
                    return Err(PyValueError::new_err("Invalid routing matrix profile"));
                }
                matrices[node] = Some(RoutingMatrix::new(Array2::from_shape_fn(
                    (rows, columns),
                    |(row, column)| parameters[[node, 3 + row * columns + column]],
                )));
            }
        }
        let mut resonants = (0..nodes).map(|_| None).collect::<Vec<_>>();
        for node in 0..nodes {
            if kinds[node] == 18 {
                if parameters.ncols() < 6
                    || parameters[[node, 5]] <= 0.0
                    || parameters[[node, 5]] >= tail_thresholds[node]
                {
                    return Err(PyValueError::new_err("Invalid resonant delay profile"));
                }
                resonant::loss(parameters[[node, 0]], parameters[[node, 3]])?;
                resonants[node] = Some(resonant::ResonantDelay::new(
                    parameters[[node, 0]],
                    parameters[[node, 4]],
                    rate,
                    widths[node + inputs],
                    parameters[[node, 5]],
                )?);
            }
        }
        let mut highpasses = (0..nodes).map(|_| None).collect::<Vec<_>>();
        for node in 0..nodes {
            if kinds[node] == 10 {
                if parameters.ncols() < 4
                    || parameters[[node, 3]] < 0.0
                    || parameters[[node, 3]] >= tail_thresholds[node]
                {
                    return Err(PyValueError::new_err("Invalid highpass profile"));
                }
                highpass::coefficient(parameters[[node, 0]], rate)?;
                highpasses[node] =
                    Some(Highpass::new(widths[node + inputs], parameters[[node, 3]]));
            }
        }
        let mut phasers = (0..nodes).map(|_| None).collect::<Vec<_>>();
        for node in 0..nodes {
            if kinds[node] == 9 {
                if parameters.ncols() < 7
                    || parameters[[node, 6]] < 0.0
                    || parameters[[node, 6]] >= tail_thresholds[node]
                    || !(-0.95..=0.95).contains(&parameters[[node, 5]])
                {
                    return Err(PyValueError::new_err("Invalid phaser profile"));
                }
                phaser::coefficient(
                    parameters[[node, 0]],
                    parameters[[node, 3]],
                    parameters[[node, 4]],
                    rate,
                )?;
                phasers[node] = Some(Phaser::new(widths[node + inputs], parameters[[node, 6]]));
            }
        }
        let mut prepared_granulators = (0..nodes).map(|_| None).collect::<Vec<_>>();
        for row in granulators.as_array().rows() {
            let node = usize::try_from(row[0])
                .map_err(|_| PyValueError::new_err("Invalid live granulator node"))?;
            let history_frames = usize::try_from(row[1])
                .map_err(|_| PyValueError::new_err("Invalid live granulator history"))?;
            let maximum_grains = usize::try_from(row[2])
                .map_err(|_| PyValueError::new_err("Invalid live granulator capacity"))?;
            let freeze_crossfade_frames = usize::try_from(row[3])
                .map_err(|_| PyValueError::new_err("Invalid live freeze crossfade"))?;
            if node >= nodes
                || kinds[node] != 3
                || history_frames < 2
                || maximum_grains == 0
                || freeze_crossfade_frames == 0
                || prepared_granulators[node].is_some()
                || parameters.ncols() < 10
            {
                return Err(PyValueError::new_err("Invalid live granulator"));
            }
            let duration_frames = parameters[[node, 8]] * rate;
            if !duration_frames.is_finite()
                || duration_frames <= 0.0
                || duration_frames >= usize::MAX as f64
                || parameters[[node, 8]] <= 0.0
                || parameters[[node, 3]] > parameters[[node, 8]]
            {
                return Err(PyValueError::new_err(
                    "Invalid native granulator duration capacity",
                ));
            }
            let maximum_grain_frames = duration_frames.round_ties_even().max(2.0) as usize;
            prepared_granulators[node] = Some(LiveGranulator::new(
                history_frames,
                maximum_grain_frames,
                maximum_grains,
                widths[node + inputs],
                freeze_crossfade_frames,
                parameters[[node, 8]],
            ));
        }
        if kinds
            .iter()
            .enumerate()
            .any(|(i, kind)| *kind == 3 && prepared_granulators[i].is_none())
        {
            return Err(PyValueError::new_err("Missing live granulator setup"));
        }
        let mut reverbs = (0..nodes).map(|_| None).collect::<Vec<_>>();
        for node in 0..nodes {
            if kinds[node] != 8 {
                continue;
            }
            if parameters.ncols() < 7
                || parameters[[node, 0]] < 0.0
                || parameters[[node, 0]] > parameters[[node, 6]]
                || parameters[[node, 6]] < 0.0
            {
                return Err(PyValueError::new_err("Invalid reverb predelay bounds"));
            }
            let mut lengths = [0; 8];
            let frames = ufor::effects::reverb::delay_frames(rate)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            for (length, frames) in lengths.iter_mut().zip(frames) {
                *length = usize::try_from(frames)
                    .map_err(|_| PyValueError::new_err("Invalid reverb delay line"))?;
            }
            let reverb = Reverb::new(lengths);
            reverb.coefficients(parameters[[node, 3]], parameters[[node, 5]], rate)?;
            reverbs[node] = Some(reverb);
        }
        let mut prepared_tap_delays = (0..nodes).map(|_| None).collect::<Vec<_>>();
        for row in tap_delays.as_array().rows() {
            let node = usize::try_from(row[0])
                .map_err(|_| PyValueError::new_err("Invalid live tap delay node"))?;
            let history_frames = usize::try_from(row[1])
                .map_err(|_| PyValueError::new_err("Invalid live tap delay history"))?;
            let fade_frames = usize::try_from(row[2])
                .map_err(|_| PyValueError::new_err("Invalid live tap retime duration"))?;
            if node >= nodes
                || !matches!(kinds[node], 5 | 8 | 17)
                || history_frames == 0
                || prepared_tap_delays[node].is_some()
                || parameters.ncols() < 5
                || (matches!(kinds[node], 5 | 17)
                    && (parameters.ncols() < 6 || parameters[[node, 5]] < 0.0))
                || fade_frames == 0
                || fade_frames.checked_add(1).is_none()
                || parameters[[node, 4]] < 0.0
                || parameters[[node, 4]] >= tail_thresholds[node]
                || (kinds[node] == 8 && parameters[[node, 6]] * rate > (history_frames - 1) as f64)
            {
                return Err(PyValueError::new_err("Invalid live tap delay"));
            }
            let damping = if matches!(kinds[node], 5 | 17) && parameters[[node, 5]] > 0.0 {
                highpass::coefficient(parameters[[node, 5]], rate)?;
                Some(Highpass::new(widths[node + inputs], parameters[[node, 4]]))
            } else {
                None
            };
            let feedback_matrix = if kinds[node] == 17 {
                let channels = widths[node + inputs];
                if parameters.ncols() < 6 + channels * channels {
                    return Err(PyValueError::new_err("Missing delay feedback matrix"));
                }
                let coefficients = Array2::from_shape_fn((channels, channels), |(r, c)| {
                    parameters[[node, 6 + r * channels + c]]
                });
                let mut partials = vec![0.0; channels];
                for row in coefficients.rows() {
                    let total =
                        absolute_row_sum(row.iter().copied(), &mut partials).map_err(|_| {
                            PyValueError::new_err("Delay feedback matrix row exceeds one")
                        })?;
                    if total > 1.0 {
                        return Err(PyValueError::new_err(
                            "Delay feedback matrix row exceeds one",
                        ));
                    }
                }
                Some(RoutingMatrix::new(coefficients))
            } else {
                None
            };
            prepared_tap_delays[node] = Some(LiveTapDelay {
                damping,
                feedback_matrix,
                history: Array2::zeros((history_frames, widths[node + inputs])),
                write: 0,
                heads: (0..fade_frames + 1)
                    .map(|i| ReadHead {
                        delay: (parameters[[node, 0]] * rate).max(if kinds[node] == 8 {
                            0.0
                        } else {
                            1.0
                        }),
                        gain: if i == 0 { 1.0 } else { 0.0 },
                        step: 0.0,
                        remaining: 0,
                        active: i == 0,
                    })
                    .collect(),
                current: 0,
                fade_frames,
                state_floor: parameters[[node, 4]],
                non_silent: 0,
            });
        }
        if kinds
            .iter()
            .enumerate()
            .any(|(i, kind)| matches!(*kind, 5 | 8 | 17) && prepared_tap_delays[i].is_none())
        {
            return Err(PyValueError::new_err("Missing live tap delay setup"));
        }
        let mut prepared_modulated_delays = (0..nodes).map(|_| None).collect::<Vec<_>>();
        for row in modulated_delays.as_array().rows() {
            let node = row[0] as usize;
            let history_frames = row[1] as usize;
            let waveform_code = row[2] as u8;
            let waveform = crate::oscillator_waveform(waveform_code)
                .ok_or_else(|| PyValueError::new_err("Invalid live modulated delay waveform"))?;
            if row[0] != node as f64
                || node >= nodes
                || kinds[node] != 6
                || row[1] != history_frames as f64
                || history_frames == 0
                || row[2] != waveform_code as f64
                || row.iter().skip(3).any(|v| !(0.0..1.0).contains(v))
                || prepared_modulated_delays[node].is_some()
                || parameters.ncols() < 7
                || parameters[[node, 6]] < 0.0
                || parameters[[node, 6]] >= tail_thresholds[node]
            {
                return Err(PyValueError::new_err("Invalid live modulated delay"));
            }
            prepared_modulated_delays[node] = Some(LiveModulatedDelay {
                history: Array2::zeros((history_frames, widths[node + inputs])),
                write: 0,
                phase: 0.0,
                waveform,
                phase_offsets: row.iter().skip(3).copied().collect(),
                state_floor: parameters[[node, 6]],
                non_silent: 0,
            });
        }
        if kinds
            .iter()
            .enumerate()
            .any(|(i, kind)| *kind == 6 && prepared_modulated_delays[i].is_none())
        {
            return Err(PyValueError::new_err("Missing live modulated delay setup"));
        }
        let control_delays = (0..nodes)
            .map(|node| {
                let arrival =
                    latencies[node + inputs] - intrinsic_latency(kinds[node], parameters.row(node));
                (0..parameters.ncols())
                    .map(|parameter| {
                        let dynamic = !matches!(kinds[node], 11 | 19)
                            && ((!matches!(kinds[node], 12..=14 | 45)
                                && matches!(parameter, 1 | 2))
                                || match kinds[node] {
                                    0 => parameter == 0,
                                    2 => filter_rows
                                        .iter()
                                        .any(|filter| filter.addresses(node, parameter)),
                                    3 => (3..=7).contains(&parameter) || parameter == 9,
                                    4 => matches!(parameter, 0 | 3 | 4),
                                    5 | 17 => {
                                        matches!(parameter, 0 | 3)
                                            || (parameter == 5
                                                && prepared_tap_delays[node]
                                                    .as_ref()
                                                    .is_some_and(|d| d.damping.is_some()))
                                    }
                                    6 => matches!(parameter, 0 | 3..=5),
                                    7 => matches!(parameter, 0 | 3..=7),
                                    8 => matches!(parameter, 0 | 3 | 5),
                                    9 => matches!(parameter, 0 | 3..=5),
                                    10 => parameter == 0,
                                    12 => {
                                        parameter >= 3 && parameter < 3 + 3 * port_names[node].len()
                                    }
                                    13 => parameter == 0,
                                    14 => {
                                        matches!(parameter, 0 | 3)
                                            || (parameter == 5
                                                && parameters.get((node, 6)) == Some(&1.0))
                                    }
                                    45 => parameter == 5 && parameters[[node, 6]] == 1.0,
                                    15 => matches!(parameter, 0 | 3..=6),
                                    16 => matches!(parameter, 0 | 3..=5),
                                    18 => parameter == 3,
                                    20 => matches!(parameter, 0 | 3),
                                    21 => matches!(parameter, 0 | 3 | 4),
                                    22 => matches!(parameter, 0 | 3),
                                    23 => matches!(parameter, 0 | 3),
                                    24 => (7..25).contains(&parameter),
                                    25 => matches!(parameter, 0 | 3..=9),
                                    26 | 42 => parameter == 0,
                                    27 => parameter == 0 && parameters[[node, 3]] == 1.0,
                                    29 => parameter == 9,
                                    _ => false,
                                });
                        let modulated = controls
                            .targets
                            .iter()
                            .any(|t| t.node == node && t.parameter == parameter);
                        let frames = (if modulated { 0 } else { arrival })
                            + if kinds[node] == 4 {
                                if matches!(parameter, 0 | 3) { 24 } else { 48 }
                            } else if kinds[node] == 22
                                || (matches!(kinds[node], 26 | 29 | 40..=44)
                                    && matches!(parameter, 1 | 2))
                            {
                                intrinsic_latency(kinds[node], parameters.row(node))
                            } else {
                                0
                            };
                        if dynamic && frames > 0 {
                            Some(ControlDelay {
                                history: vec![parameters[[node, parameter]]; frames],
                                write: 0,
                            })
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .collect();
        let (producer, consumer) = RingBuffer::new(batch_capacity);
        Ok(Self {
            rate,
            main_input,
            tail_thresholds,
            ended: vec![false; nodes + inputs],
            stopped: false,
            reductions: vec![0.0; nodes],
            reverbs,
            waveshapers,
            rectifiers,
            lofi,
            auto_pans,
            peak_follower_limiters,
            oversampled_gates,
            oversampled_compressors,
            sympathetic_strings,
            hysteresis_distortions,
            plate_reverbs,
            frequency_shifters,
            captured_buffers,
            loopers,
            spectral_freezes,
            spectral_blurs,
            spectral_delays,
            spectral_morphs,
            click_reducers,
            spectral_denoisers,
            phasers,
            highpasses,
            resonants,
            convolutions,
            bitcrushers,
            octaves,
            limiters,
            transients,
            multibands,
            matrices,
            mixers,
            crossfader_laws,
            gates,
            expansion_gains: vec![1.0; nodes],
            alignment,
            port_values: Array3::zeros((nodes, maximum_ports, channels)),
            port_ended: Array2::from_elem((nodes, maximum_ports), false),
            dry: vec![0.0; channels],
            control_delays,
            kinds,
            inputs: Array3::zeros((inputs, maximum_block_frames, channels)),
            input_routes,
            widths,
            sources,
            port_names,
            controls,
            follower_levels: vec![0.0; nodes],
            held_follower_levels: vec![None; nodes],
            pitch_trackers,
            output_source,
            resolved: parameters.clone(),
            generators: None,
            ramps: Array2::from_elem(parameters.raw_dim(), None),
            parameters,
            filter_coefficients,
            compressor_coefficients: vec![compressor::Coefficients::default(); nodes],
            follower_coefficients: vec![Follower::default(); nodes],
            filter_states: Array3::zeros((filter_rows.len(), channels, 2)),
            filter_rows,
            granulators: prepared_granulators,
            tap_delays: prepared_tap_delays,
            modulated_delays: prepared_modulated_delays,
            values: Array2::zeros((nodes + inputs, channels)),
            wet: vec![0.0; channels],
            filtered: vec![0.0; channels],
            routed: vec![0.0; channels],
            producer,
            consumer,
            action_scratch: vec![0.0; action_capacity * 6],
            action_count: 0,
        })
    }

    pub(crate) fn process(
        &mut self,
        output: &mut Array2<f64>,
        frames: usize,
        start: usize,
    ) -> NativeResult<Option<usize>> {
        let count = self.action_count;
        {
            let actions = &self.action_scratch[..count * 6];
            if actions.chunks_exact(6).any(|a| {
                let offset = a[0] as usize;
                a[0] != offset as f64 || offset >= frames
            }) || actions
                .chunks_exact(6)
                .zip(actions.chunks_exact(6).skip(1))
                .any(|(a, b)| b[0] < a[0])
            {
                return Err(NativeError::Message("Invalid live effect block"));
            }
        }
        let mut action = 0;
        let mut stopped_at = None;
        for frame in 0..frames {
            let at = start
                .checked_add(frame)
                .ok_or(NativeError::Message("Effect frame overflow"))?;
            let was_stopped = self.stopped;
            while action < count * 6 && self.action_scratch[action] as usize == frame {
                let values: [f64; 6] = self.action_scratch[action..action + 6]
                    .try_into()
                    .expect("validated action width");
                self.apply_action(&values, at)?;
                action += 6;
            }
            if self.stopped {
                if !was_stopped {
                    stopped_at = Some(at);
                }
                self.advance_ramps();
                continue;
            }
            self.resolved.assign(&self.parameters);
            if let Some(generators) = &mut self.generators {
                generators.observe(at)?;
                for (index, route) in generators.targets.iter().enumerate() {
                    let neutral = f64::from(self.controls.definitions.1[*route].2);
                    self.controls.signals[*route] = generators.route_plan.evaluate(
                        index,
                        neutral,
                        0,
                        at,
                        &generators.controls,
                        Some(&generators.bank),
                        &[],
                        &generators.maps,
                        &mut generators.partials,
                    )?;
                }
            }
            let inputs = self.input_routes.len();
            for input in 0..inputs {
                for channel in 0..self.widths[input] {
                    self.values[[input, channel]] = if self.ended[input] {
                        0.0
                    } else {
                        self.inputs[[input, frame, channel]]
                    };
                }
            }
            self.process_nodes(self.rate, at, frame == 0)?;
            self.stopped = self.ended[self.output_source];
            if self.stopped {
                stopped_at = Some(at);
            }
            for channel in 0..self.widths[self.output_source] {
                output[[frame, channel]] = if self.stopped {
                    0.0
                } else {
                    self.values[[self.output_source, channel]]
                };
            }
            self.advance_ramps();
        }
        self.action_count = 0;
        Ok(stopped_at)
    }

    fn process_nodes(&mut self, rate: f64, frame: usize, callback_start: bool) -> NativeResult<()> {
        let inputs = self.input_routes.len();
        for node in 0..self.kinds.len() {
            let controls_ended = self.controls.resolve(
                node,
                &mut self.resolved,
                &self.values,
                &self.ended,
                inputs,
            )?;
            for (parameter, delay) in self.control_delays[node].iter_mut().enumerate() {
                if let Some(delay) = delay {
                    std::mem::swap(
                        &mut self.resolved[[node, parameter]],
                        &mut delay.history[delay.write],
                    );
                    delay.write = (delay.write + 1) % delay.history.len();
                }
            }
            let channels = self.widths[node + inputs];
            let first = self.sources[[node, 0]] as usize;
            let ports = self.port_names[node].len();
            for port in 0..ports {
                let source = self.sources[[node, port]] as usize;
                self.port_ended[[node, port]] = self.ended[source];
                if let Some(delay) = &mut self.alignment[node][port] {
                    self.port_ended[[node, port]] &= delay.remaining == 0;
                    for channel in 0..self.widths[source] {
                        self.port_values[[node, port, channel]] =
                            delay.history[[delay.write, channel]];
                        delay.history[[delay.write, channel]] = self.values[[source, channel]];
                    }
                    delay.write = (delay.write + 1) % delay.history.nrows();
                    delay.remaining = if self.ended[source] {
                        delay.remaining.saturating_sub(1)
                    } else {
                        delay.history.nrows()
                    };
                } else {
                    for channel in 0..self.widths[source] {
                        self.port_values[[node, port, channel]] = self.values[[source, channel]];
                    }
                }
                if !matches!(self.kinds[node], 27..=29 | 40..=44) {
                    self.port_ended[[node, port]] &= controls_ended;
                }
            }
            let authored_mix = self.resolved[[node, 1]];
            let bypass = self.resolved[[node, 2]];
            if !(0.0..=1.0).contains(&authored_mix) || !(0.0..=1.0).contains(&bypass) {
                return Err(NativeError::Message("Invalid live effect mix"));
            }
            let mix = authored_mix * bypass;
            if matches!(self.kinds[node], 11..=14 | 45) && (authored_mix != 1.0 || bypass != 1.0) {
                return Err(NativeError::Message(
                    "Routing processors have no mix or bypass",
                ));
            }
            let mut waveshaper_drained = false;
            let mut frequency_shifter_drained = false;
            let mut buffered_drained = false;
            let mut granulator_drained = false;
            let mut convolution_drained = false;
            let mut bitcrusher_drained = false;
            let mut octave_drained = false;
            let mut limiter_drained = false;
            for channel in 0..channels {
                let value = if self.kinds[node] == 8 && self.widths[first] == 1 {
                    self.port_values[[node, 0, 0]] / std::f64::consts::SQRT_2
                } else {
                    self.port_values[[node, 0, channel]]
                };
                self.dry[channel] = value;
                self.wet[channel] = value;
            }
            match self.kinds[node] {
                0 => {
                    let gain = 10_f64.powf(self.resolved[[node, 0]] / 20.0);
                    for value in &mut self.wet[..channels] {
                        *value *= gain;
                    }
                }
                1 => {
                    for (channel, value) in self.wet[..channels].iter_mut().enumerate() {
                        *value *= self.port_values[[node, 1, channel]];
                    }
                }
                2 => self.process_filters(node, channels, rate)?,
                3 => {
                    let frozen = self.resolved[[node, 9]];
                    if !matches!(frozen, 0.0 | 1.0) {
                        return Err(NativeError::Message("Invalid granular freeze value"));
                    }
                    self.set_frozen(node, frozen == 1.0);
                    let parameters = [
                        self.resolved[[node, 3]],
                        self.resolved[[node, 4]],
                        self.resolved[[node, 5]],
                        self.resolved[[node, 6]],
                        self.resolved[[node, 7]],
                    ];
                    let granular = self.granulators[node]
                        .as_mut()
                        .expect("validated live granulator");
                    granulator_drained = !granular.frozen && granular.active_count == 0;
                    granular.process(
                        &mut self.wet[..channels],
                        parameters,
                        rate,
                        self.port_ended[[node, 0]],
                    )?;
                }
                4 => {
                    waveshaper_drained = self.waveshapers[node]
                        .as_mut()
                        .expect("prepared waveshaper")
                        .process(
                            &mut self.dry[..channels],
                            &mut self.wet[..channels],
                            self.resolved[[node, 0]],
                            self.resolved[[node, 3]],
                            self.resolved[[node, 4]],
                            self.port_ended[[node, 0]],
                        )?;
                }
                27 => {
                    buffered_drained = self.captured_buffers[node]
                        .as_mut()
                        .expect("prepared captured buffer")
                        .process(
                            &mut self.wet[..channels],
                            self.resolved[[node, 0]],
                            frame,
                            self.port_ended[[node, 0]],
                        )?;
                }
                30 => {
                    buffered_drained = self.rectifiers[node]
                        .as_mut()
                        .expect("prepared rectifier")
                        .process(&mut self.wet[..channels], self.port_ended[[node, 0]])?;
                }
                31 => {
                    buffered_drained = self.lofi[node]
                        .as_mut()
                        .expect("prepared LoFi")
                        .process(&mut self.wet[..channels], self.port_ended[[node, 0]])?;
                }
                32 => self.auto_pans[node]
                    .as_mut()
                    .expect("prepared auto-pan")
                    .process(&mut self.wet[..channels]),
                33 => {
                    buffered_drained = self.peak_follower_limiters[node]
                        .as_mut()
                        .expect("prepared peak follower limiter")
                        .process(&mut self.wet[..channels], self.port_ended[[node, 0]])?;
                }
                34 => {
                    buffered_drained = self.oversampled_gates[node]
                        .as_mut()
                        .expect("prepared oversampled gate")
                        .process(
                            &mut self.wet[..channels],
                            self.port_ended[[node, 0]],
                            callback_start,
                        )?;
                }
                35 => {
                    buffered_drained = self.oversampled_compressors[node]
                        .as_mut()
                        .expect("prepared oversampled compressor")
                        .process(
                            &mut self.wet[..channels],
                            self.port_ended[[node, 0]],
                            callback_start,
                        )?;
                }
                36 => {
                    buffered_drained = self.sympathetic_strings[node]
                        .as_mut()
                        .expect("prepared sympathetic strings")
                        .process(&mut self.wet[..channels], self.port_ended[[node, 0]])?;
                }
                37 => {
                    buffered_drained = self.hysteresis_distortions[node]
                        .as_mut()
                        .expect("prepared hysteresis distortion")
                        .process(&mut self.wet[..channels], self.port_ended[[node, 0]])?;
                }
                38 => {
                    buffered_drained = self.plate_reverbs[node]
                        .as_mut()
                        .expect("prepared plate reverb")
                        .process(&mut self.wet[..channels], self.port_ended[[node, 0]])?;
                }
                28 => {
                    buffered_drained = self.loopers[node]
                        .as_mut()
                        .expect("prepared looper")
                        .process(&mut self.wet[..channels], frame, self.port_ended[[node, 0]])?;
                }
                29 => {
                    let freeze = self.resolved[[node, 9]];
                    if !matches!(freeze, 0.0 | 1.0) {
                        return Err(NativeError::Message("Invalid spectral freeze command"));
                    }
                    buffered_drained = self.spectral_freezes[node]
                        .as_mut()
                        .expect("prepared spectral freeze")
                        .process(
                            &mut self.dry[..channels],
                            &mut self.wet[..channels],
                            frame,
                            freeze == 1.0,
                            self.port_ended[[node, 0]],
                        )?;
                }
                40 => {
                    buffered_drained = self.spectral_blurs[node]
                        .as_mut()
                        .expect("prepared spectral blur")
                        .process(
                            &mut self.dry[..channels],
                            &mut self.wet[..channels],
                            frame,
                            self.port_ended[[node, 0]],
                        )?;
                }
                41 => {
                    buffered_drained = self.spectral_delays[node]
                        .as_mut()
                        .expect("prepared spectral delay")
                        .process(
                            &mut self.dry[..channels],
                            &mut self.wet[..channels],
                            frame,
                            self.port_ended[[node, 0]],
                        )?;
                }
                42 => {
                    let ports = self.port_values.index_axis(Axis(0), node);
                    let mut modulator = ports.row(1);
                    modulator.slice_axis_inplace(Axis(0), Slice::from(..channels));
                    buffered_drained = self.spectral_morphs[node]
                        .as_mut()
                        .expect("prepared spectral morph")
                        .process(
                            &mut self.dry[..channels],
                            &mut self.wet[..channels],
                            modulator,
                            frame,
                            self.resolved[[node, 0]],
                            [self.port_ended[[node, 0]], self.port_ended[[node, 1]]],
                        )?;
                }
                43 => {
                    buffered_drained = self.click_reducers[node]
                        .as_mut()
                        .expect("prepared click reducer")
                        .process(
                            &mut self.dry[..channels],
                            &mut self.wet[..channels],
                            self.port_ended[[node, 0]],
                        );
                }
                44 => {
                    buffered_drained = self.spectral_denoisers[node]
                        .as_mut()
                        .expect("prepared spectral denoiser")
                        .process(
                            &mut self.dry[..channels],
                            &mut self.wet[..channels],
                            frame,
                            self.port_ended[[node, 0]],
                        )?;
                }
                26 => {
                    frequency_shifter_drained = self.frequency_shifters[node]
                        .as_mut()
                        .expect("prepared frequency shifter")
                        .process(
                            &mut self.dry[..channels],
                            &mut self.wet[..channels],
                            self.resolved[[node, 0]],
                            rate,
                            self.port_ended[[node, 0]],
                        )?;
                }
                25 => {
                    self.process_filters(node, channels, rate)?;
                    let peak = self.wet[..channels]
                        .iter()
                        .map(|v| v.abs())
                        .fold(0.0, f64::max);
                    let (gain, reduction) = compressor::gain(
                        peak,
                        [
                            self.resolved[[node, 0]],
                            self.resolved[[node, 5]],
                            self.resolved[[node, 6]],
                            self.resolved[[node, 7]],
                            self.resolved[[node, 8]],
                            0.0,
                        ],
                        self.reductions[node],
                        rate,
                        &mut self.compressor_coefficients[node],
                        -self.resolved[[node, 9]],
                    )?;
                    self.reductions[node] = reduction;
                    for (channel, value) in self.wet[..channels].iter_mut().enumerate() {
                        *value = self.dry[channel] + (gain - 1.0) * *value;
                        if !value.is_finite() {
                            return Err(NativeError::Message("Non-finite dynamic EQ output"));
                        }
                    }
                }
                24 => self.multibands[node]
                    .as_mut()
                    .expect("prepared multiband")
                    .process(&mut self.wet[..channels], self.resolved.row(node), rate)?,
                23 => {
                    self.transients[node]
                        .as_mut()
                        .expect("prepared transient shaper")
                        .process(
                            &mut self.wet[..channels],
                            self.resolved[[node, 0]],
                            self.resolved[[node, 3]],
                            self.rate,
                            self.port_ended[[node, 0]],
                        )?;
                }
                22 => {
                    limiter_drained = self.limiters[node]
                        .as_mut()
                        .expect("prepared limiter")
                        .process(
                            &mut self.dry[..channels],
                            &mut self.wet[..channels],
                            self.resolved[[node, 0]],
                            self.resolved[[node, 3]],
                            self.rate,
                            self.port_ended[[node, 0]],
                        )?;
                }
                21 => {
                    octave_drained = self.octaves[node]
                        .as_mut()
                        .expect("prepared octave divider")
                        .process(
                            &mut self.wet[..channels],
                            [
                                self.resolved[[node, 0]],
                                self.resolved[[node, 3]],
                                self.resolved[[node, 4]],
                            ],
                            self.rate,
                            self.parameters[[node, 5]],
                            self.tail_thresholds[node],
                            self.port_ended[[node, 0]],
                        )?;
                }
                20 => {
                    bitcrusher_drained = self.bitcrushers[node]
                        .as_mut()
                        .expect("prepared bitcrusher")
                        .process(
                            &mut self.wet[..channels],
                            self.resolved[[node, 0]],
                            self.resolved[[node, 3]],
                            self.port_ended[[node, 0]],
                        )?;
                }
                19 => {
                    let convolution = self.convolutions[node]
                        .as_mut()
                        .expect("prepared convolution");
                    if self.resolved[[node, 0]] != convolution.partition as f64
                        || self.resolved[[node, 1]] != 1.0
                        || self.resolved[[node, 2]] != 1.0
                    {
                        return Err(NativeError::Message("Convolution configuration is fixed"));
                    }
                    convolution_drained = convolution.process(
                        self.port_values
                            .index_axis(Axis(0), node)
                            .row(0)
                            .slice_axis(Axis(0), numpy::ndarray::Slice::from(..self.widths[first])),
                        &mut self.wet[..channels],
                        self.port_ended[[node, 0]],
                    )?;
                }
                18 => self.resonants[node]
                    .as_mut()
                    .expect("prepared resonant delay")
                    .process(
                        &self.dry[..channels],
                        &mut self.wet[..channels],
                        &mut self.filtered[..channels],
                        self.resolved[[node, 3]],
                        rate,
                        self.tail_thresholds[node],
                    )?,
                5 | 17 => self.process_tap_delay(node, channels, rate)?,
                6 => self.process_modulated_delay(node, channels, rate)?,
                7 => {
                    let detector = self.sources[[node, 1]] as usize;
                    let peak = (0..self.widths[detector])
                        .map(|channel| self.port_values[[node, 1, channel]].abs())
                        .fold(0.0, f64::max);
                    let (gain, reduction) = compressor::gain(
                        peak,
                        [
                            self.resolved[[node, 0]],
                            self.resolved[[node, 3]],
                            self.resolved[[node, 4]],
                            self.resolved[[node, 5]],
                            self.resolved[[node, 6]],
                            self.resolved[[node, 7]],
                        ],
                        self.reductions[node],
                        rate,
                        &mut self.compressor_coefficients[node],
                        f64::NEG_INFINITY,
                    )?;
                    self.reductions[node] = reduction;
                    for value in &mut self.wet[..channels] {
                        *value *= gain;
                    }
                }
                8 => self.process_reverb(node, first, rate)?,
                9 => self.phasers[node]
                    .as_mut()
                    .expect("prepared phaser")
                    .process(
                        &mut self.wet[..channels],
                        [
                            self.resolved[[node, 0]],
                            self.resolved[[node, 3]],
                            self.resolved[[node, 4]],
                            self.resolved[[node, 5]],
                        ],
                        rate,
                    )?,
                10 => self.highpasses[node]
                    .as_mut()
                    .expect("prepared highpass")
                    .process(&mut self.wet[..channels], self.resolved[[node, 0]], rate)?,
                11 => self.matrices[node]
                    .as_mut()
                    .expect("prepared routing matrix")
                    .process(
                        self.port_values.index_axis(Axis(0), node).row(0),
                        &mut self.wet[..channels],
                    )?,
                12 => self.mixers[node]
                    .as_mut()
                    .expect("prepared mixer")
                    .process(
                        self.port_values.index_axis(Axis(0), node),
                        self.resolved.row(node),
                        &mut self.wet[..channels],
                    )?,
                15 | 16 => {
                    let detector = self.sources[[node, 1]] as usize;
                    let peak = (0..self.widths[detector])
                        .map(|c| self.port_values[[node, 1, c]].abs())
                        .fold(0.0, f64::max);
                    let gain = if self.kinds[node] == 15 {
                        self.gates[node]
                            .as_mut()
                            .expect("prepared gate")
                            .advance(
                                peak,
                                [
                                    self.resolved[[node, 0]],
                                    self.resolved[[node, 3]],
                                    self.resolved[[node, 4]],
                                    self.resolved[[node, 5]],
                                    self.resolved[[node, 6]],
                                ],
                                rate,
                            )
                            .map_err(|_| {
                                NativeError::Message("Invalid gate parameters or hold frame format")
                            })?
                    } else {
                        let gain = dynamics::expand_gain(
                            self.expansion_gains[node],
                            peak,
                            [
                                self.resolved[[node, 0]],
                                self.resolved[[node, 3]],
                                self.resolved[[node, 4]],
                                self.resolved[[node, 5]],
                            ],
                            rate,
                        )
                        .map_err(|_| NativeError::Message("Invalid expander parameters"))?;
                        self.expansion_gains[node] = gain;
                        gain
                    };
                    for value in &mut self.wet[..channels] {
                        *value *= gain;
                    }
                }
                14 | 45 => {
                    let ended = self.port_ended[[node, 0]];
                    let level = if let Some(tracker) = &mut self.pitch_trackers[node] {
                        tracker.process(self.port_values[[node, 0, 0]], ended)
                    } else {
                        let width = self.widths[first];
                        let peak = (0..width)
                            .map(|channel| self.port_values[[node, 0, channel]].abs())
                            .fold(0.0, f64::max);
                        let level = self.follower_coefficients[node]
                            .advance(
                                self.follower_levels[node],
                                peak,
                                [self.resolved[[node, 0]], self.resolved[[node, 3]]],
                                rate,
                                self.resolved[[node, 4]],
                            )
                            .map_err(|_| {
                                NativeError::Message("Invalid follower controls or level")
                            })?;
                        self.follower_levels[node] = if ended && level < self.tail_thresholds[node]
                        {
                            0.0
                        } else {
                            level
                        };
                        self.follower_levels[node]
                    };
                    if self.parameters.get((node, 6)) == Some(&1.0) {
                        match self.resolved[[node, 5]] {
                            0.0 => {}
                            1.0 => self.held_follower_levels[node] = Some(level),
                            2.0 => self.held_follower_levels[node] = None,
                            _ => {
                                return Err(NativeError::Message(
                                    "Invalid follower capture command",
                                ));
                            }
                        }
                        self.parameters[[node, 5]] = 0.0;
                    }
                    self.wet[0] = self.held_follower_levels[node].unwrap_or(level);
                }
                _ => {
                    let position = self.resolved[[node, 0]];
                    if !(0.0..=1.0).contains(&position) {
                        return Err(NativeError::Message(
                            "Crossfader position must be in [0, 1]",
                        ));
                    }
                    let (left, right) = if self.crossfader_laws[node].expect("prepared crossfader")
                        && position > 0.0
                        && position < 1.0
                    {
                        ((PI * position / 2.0).cos(), (PI * position / 2.0).sin())
                    } else {
                        (1.0 - position, position)
                    };
                    for (channel, value) in self.wet[..channels].iter_mut().enumerate() {
                        *value = self.port_values[[node, 0, channel]] * left
                            + self.port_values[[node, 1, channel]] * right;
                        if !value.is_finite() {
                            return Err(NativeError::Message("Non-finite crossfader output"));
                        }
                    }
                }
            }
            let drained = if matches!(self.kinds[node], 12 | 13) {
                self.port_ended
                    .row(node)
                    .iter()
                    .take(ports)
                    .all(|value| *value)
            } else {
                self.port_ended[[node, 0]]
                    && match self.kinds[node] {
                        2 | 25 => self
                            .filter_rows
                            .iter()
                            .enumerate()
                            .filter(|(_, filter)| filter.node == node)
                            .all(|(stage, _)| {
                                (0..channels).all(|channel| {
                                    (0..2).all(|state| {
                                        self.filter_states[[stage, channel, state]].abs()
                                            < self.tail_thresholds[node]
                                    })
                                })
                            }),
                        3 => granulator_drained,
                        4 => waveshaper_drained,
                        26 => frequency_shifter_drained,
                        27..=31 | 33..=38 | 40..=44 => buffered_drained,
                        14 => self.follower_levels[node] < self.tail_thresholds[node],
                        19 => convolution_drained,
                        20 => bitcrusher_drained,
                        21 => octave_drained,
                        22 => limiter_drained,
                        24 => self.multibands[node]
                            .as_ref()
                            .expect("prepared multiband")
                            .drained(self.tail_thresholds[node]),
                        18 => self.resonants[node]
                            .as_ref()
                            .is_some_and(|r| r.drained(self.tail_thresholds[node])),
                        5 | 17 => self.tap_delays[node].as_ref().is_some_and(|delay| {
                            delay.non_silent == 0
                                && self.wet[..channels]
                                    .iter()
                                    .all(|v| v.abs() < self.tail_thresholds[node])
                                && delay.damping.as_ref().is_none_or(|d| {
                                    d.memory
                                        .iter()
                                        .all(|v| v.abs() < self.tail_thresholds[node])
                                })
                        }),
                        6 => self.modulated_delays[node]
                            .as_ref()
                            .is_some_and(|delay| delay.non_silent == 0),
                        8 => {
                            let reverb = self.reverbs[node].as_ref().expect("prepared reverb");
                            self.tap_delays[node]
                                .as_ref()
                                .is_some_and(|delay| delay.non_silent == 0)
                                && reverb.non_silent == 0
                                && reverb
                                    .damping
                                    .iter()
                                    .all(|value| value.abs() < self.tail_thresholds[node])
                        }
                        9 => {
                            let phaser = self.phasers[node].as_ref().expect("prepared phaser");
                            phaser
                                .stages
                                .iter()
                                .chain(phaser.feedback.iter())
                                .all(|value| value.abs() < self.tail_thresholds[node])
                        }
                        10 => self.highpasses[node]
                            .as_ref()
                            .expect("prepared highpass")
                            .memory
                            .iter()
                            .all(|value| value.abs() < self.tail_thresholds[node]),
                        _ => true,
                    }
            };
            self.ended[node + inputs] = drained;
            for channel in 0..channels {
                self.values[[node + inputs, channel]] =
                    if drained && !matches!(self.kinds[node], 14 | 45) {
                        0.0
                    } else {
                        (1.0 - mix) * self.dry[channel] + mix * self.wet[channel]
                    };
            }
        }
        Ok(())
    }

    fn apply_action(&mut self, action: &[f64], frame: usize) -> NativeResult<()> {
        let kind = action[1] as usize;
        let node = action[2] as usize;
        let parameter = action[3] as usize;
        let duration = action[5] as usize;
        if action[1] != kind as f64 || action[2] != node as f64 || action[5] != duration as f64 {
            return Err(NativeError::Message("Invalid live effect action"));
        }
        if kind == 2 {
            if node >= self.input_routes.len() || self.ended[node] || action[3..] != [0.0, 0.0, 0.0]
            {
                return Err(NativeError::Message("Invalid or repeated live input end"));
            }
            self.ended[node] = true;
            if node == self.main_input {
                if let Some(generators) = &mut self.generators {
                    generators.release(frame)?;
                }
            }
            return Ok(());
        }
        if kind == 3 {
            if action[2..] != [0.0, 0.0, 0.0, 0.0] {
                return Err(NativeError::Message("Invalid live effect stop"));
            }
            self.stopped = true;
            return Ok(());
        }
        if node >= self.parameters.nrows() {
            return Err(NativeError::Message("Invalid live effect node"));
        }
        if self.kinds[node] == 11 {
            return Err(NativeError::Message("Routing matrices have no actions"));
        }
        if self.kinds[node] == 19 {
            return Err(NativeError::Message("Convolution is always wet"));
        }
        if matches!(kind, 4 | 5) {
            if action[3..] != [0.0, 0.0, 0.0] {
                return Err(NativeError::Message("Invalid capture action"));
            }
            if matches!(self.kinds[node], 14 | 45) && self.parameters.get((node, 6)) == Some(&1.0) {
                if self.stopped {
                    if kind == 5 {
                        return Ok(());
                    }
                    return Err(NativeError::Message("Capture requires a running graph"));
                }
                self.parameters[[node, 5]] = if kind == 5 { 2.0 } else { 1.0 };
                return Ok(());
            }
            let buffer = self.captured_buffers[node]
                .as_mut()
                .ok_or(NativeError::Message("Capture requires a captured buffer"))?;
            if self.stopped || self.ended[node + self.input_routes.len()] {
                return if kind == 5 {
                    Ok(())
                } else {
                    Err(NativeError::Message("Capture requires live input"))
                };
            }
            return buffer.enqueue(frame, kind == 5);
        }
        if kind == 6 {
            let command = match action[3..] {
                [0.0, 0.0, 0.0] => LooperCommand::Record,
                [1.0, 0.0, 0.0] => LooperCommand::Play,
                [2.0, 0.0, 0.0] => LooperCommand::Stop,
                _ => return Err(NativeError::Message("Invalid looper command")),
            };
            if self.stopped {
                return if command == LooperCommand::Stop {
                    Ok(())
                } else {
                    Err(NativeError::Message("Looper requires a running graph"))
                };
            }
            return self.loopers[node]
                .as_mut()
                .ok_or(NativeError::Message("Looper command requires a looper"))?
                .enqueue(frame, command);
        }
        if kind == 1 {
            if !matches!(self.kinds[node], 3 | 29)
                || action[3] != 0.0
                || !matches!(action[4], 0.0 | 1.0)
                || duration != 0
            {
                return Err(NativeError::Message("Invalid live freeze action"));
            }
            self.parameters[[node, 9]] = action[4];
            return Ok(());
        }
        if kind != 0 || action[3] != parameter as f64 || parameter >= self.parameters.ncols() {
            return Err(NativeError::Message("Invalid live effect parameter action"));
        }
        if self.kinds[node] == 24 && !(7..25).contains(&parameter) {
            return Err(NativeError::Message(
                "Multiband crossover profile is fixed and always wet",
            ));
        }
        if self.kinds[node] == 45 {
            return Err(NativeError::Message("Pitch tracker parameters are fixed"));
        }
        if self.kinds[node] == 25 && parameter > 9 {
            return Err(NativeError::Message("Invalid dynamic EQ parameter action"));
        }
        if self.kinds[node] == 2
            && self.filter_rows.iter().any(|filter| {
                filter.node == node && matches!(filter.design, FilterDesign::Equalizer { .. })
            })
            && !matches!(parameter, 1 | 2)
            && !self
                .filter_rows
                .iter()
                .any(|filter| filter.addresses(node, parameter))
        {
            return Err(NativeError::Message("Invalid equalizer parameter action"));
        }
        if self.kinds[node] == 26
            && (parameter > 2 || (parameter == 0 && !(-2000.0..=2000.0).contains(&action[4])))
        {
            return Err(NativeError::Message("Invalid frequency shift action"));
        }
        if self.kinds[node] == 27
            && (parameter > 2
                || (parameter == 0
                    && (self.parameters[[node, 3]] != 1.0 || !(0.0..=1.0).contains(&action[4]))))
        {
            return Err(NativeError::Message("Invalid scrub position action"));
        }
        if matches!(self.kinds[node], 28..=38 | 40 | 41 | 43 | 44) && !matches!(parameter, 1 | 2) {
            return Err(NativeError::Message(
                "Invalid buffered effect parameter action",
            ));
        }
        if self.kinds[node] == 42
            && (parameter > 2 || (parameter == 0 && !(0.0..=1.0).contains(&action[4])))
        {
            return Err(NativeError::Message(
                "Invalid spectral morph parameter action",
            ));
        }
        if self.kinds[node] == 18 && !matches!(parameter, 1..=3) {
            return Err(NativeError::Message(
                "Resonant tuning is fixed at preparation",
            ));
        }
        if self.kinds[node] == 4 && parameter > 4 {
            return Err(NativeError::Message(
                "Invalid waveshaper fixed-curve action",
            ));
        }
        if self.kinds[node] == 21 && parameter > 4 {
            return Err(NativeError::Message(
                "Invalid octave divider fixed-field action",
            ));
        }
        if self.kinds[node] == 22 && parameter > 3 {
            return Err(NativeError::Message(
                "Invalid limiter fixed-lookahead action",
            ));
        }
        if self.kinds[node] == 23 && parameter > 3 {
            return Err(NativeError::Message(
                "Invalid transient shaper fixed-profile action",
            ));
        }
        if self.kinds[node] == 20
            && (parameter > 3 || (matches!(parameter, 0 | 3) && duration != 0))
        {
            return Err(NativeError::Message(
                "Invalid bitcrusher parameter or integer ramp",
            ));
        }
        if self.kinds[node] == 12 {
            if parameter < 3
                || parameter >= 3 + 3 * self.port_names[node].len()
                || ((parameter - 3) % 3 != 0 && (duration != 0 || !matches!(action[4], 0.0 | 1.0)))
            {
                return Err(NativeError::Message(
                    "Invalid mixer parameter or selector request",
                ));
            }
        } else if self.kinds[node] == 13 && parameter != 0 {
            return Err(NativeError::Message(
                "Crossfader has only a position parameter",
            ));
        } else if self.kinds[node] == 14 && (!matches!(parameter, 0 | 3) || action[4] < 0.0) {
            return Err(NativeError::Message("Invalid follower parameter action"));
        } else if self.kinds[node] == 15 && (parameter > 6 || (parameter >= 3 && action[4] < 0.0)) {
            return Err(NativeError::Message("Invalid gate parameter action"));
        } else if self.kinds[node] == 16
            && (parameter > 5
                || (parameter == 3 && action[4] < 1.0)
                || (parameter >= 4 && action[4] < 0.0))
        {
            return Err(NativeError::Message("Invalid expander parameter action"));
        } else if matches!(self.kinds[node], 5 | 17) && !matches!(parameter, 0..=3 | 5) {
            return Err(NativeError::Message("Invalid tap delay parameter action"));
        } else if matches!(self.kinds[node], 5 | 17)
            && parameter == 5
            && self.tap_delays[node]
                .as_ref()
                .is_some_and(|d| d.damping.is_none())
        {
            return Err(NativeError::Message("Tap delay damping is not prepared"));
        }
        let ramp = ParameterRamp {
            start: self.parameters[[node, parameter]],
            target: action[4],
            duration,
            remaining: duration,
        };
        self.parameters[[node, parameter]] = ramp.value();
        self.ramps[[node, parameter]] = (duration != 0).then_some(ramp);
        Ok(())
    }

    fn set_frozen(&mut self, node: usize, frozen: bool) {
        let granular = self.granulators[node]
            .as_mut()
            .expect("validated live granulator");
        if frozen && !granular.frozen {
            granular.frozen_start = granular.history_start;
        }
        granular.frozen = frozen;
    }

    fn advance_ramps(&mut self) {
        for (parameter, slot) in self.parameters.iter_mut().zip(self.ramps.iter_mut()) {
            if let Some(mut ramp) = *slot {
                ramp.remaining -= 1;
                *parameter = ramp.value();
                *slot = (ramp.remaining != 0).then_some(ramp);
            }
        }
    }

    fn process_filters(&mut self, node: usize, channels: usize, rate: f64) -> NativeResult<()> {
        for (stage, filter) in self.filter_rows.iter().enumerate() {
            if filter.node != node {
                continue;
            }
            let coefficients = match (filter.design, &mut self.filter_coefficients[stage]) {
                (
                    FilterDesign::Resonant {
                        response,
                        minimum,
                        maximum,
                        boundary,
                    },
                    FilterCoefficients::Resonant(cache),
                ) => {
                    let cutoff = self.resolved[[node, filter.parameter]];
                    let q = self.resolved[[node, filter.parameter + 1]];
                    if q <= 0.0 {
                        return Err(NativeError::Message("Invalid live filter cutoff/Q"));
                    }
                    let cutoff = boundary
                        .resolve(cutoff, minimum, maximum)
                        .ok_or(NativeError::Message("Invalid live filter cutoff/Q"))?;
                    let coefficients = cache
                        .get(cutoff, q, rate)
                        .map_err(|_| NativeError::Message("Invalid live filter cutoff/Q"))?;
                    ResolvedFilter::Resonant(response, coefficients)
                }
                (
                    FilterDesign::Equalizer {
                        response,
                        width_is_octaves,
                    },
                    FilterCoefficients::Equalizer {
                        inputs,
                        coefficients,
                    },
                ) => {
                    let requested =
                        std::array::from_fn(|i| self.resolved[[node, filter.parameter + i]]);
                    if *inputs != requested {
                        let [frequency, gain, width] = requested;
                        let next = response
                            .try_biquad_coefficients(rate, frequency, gain, width, width_is_octaves)
                            .filter(|c| c.a2.abs() < 1.0 && c.a1.abs() < 1.0 + c.a2)
                            .ok_or(NativeError::Message("Invalid live equalizer parameters"))?;
                        *coefficients = crate::filters::coefficients_array(next);
                        *inputs = requested;
                    }
                    ResolvedFilter::Equalizer(*coefficients)
                }
                _ => unreachable!("filter preparation pairs every design with its cache"),
            };
            for (channel, input) in self.wet[..channels].iter_mut().enumerate() {
                let (output, next) = coefficients.step(
                    *input,
                    [
                        self.filter_states[[stage, channel, 0]],
                        self.filter_states[[stage, channel, 1]],
                    ],
                );
                *input = output;
                for (state, value) in next.into_iter().enumerate() {
                    self.filter_states[[stage, channel, state]] =
                        if value.abs() < filter.state_floor {
                            0.0
                        } else {
                            value
                        };
                }
                if !input.is_finite() || next.iter().any(|value| !value.is_finite()) {
                    return Err(NativeError::Message("Non-finite live filter state"));
                }
            }
        }
        Ok(())
    }

    fn process_tap_delay(&mut self, node: usize, channels: usize, rate: f64) -> NativeResult<()> {
        let delay_seconds = self.resolved[[node, 0]];
        let feedback = self.resolved[[node, 3]];
        let delay = self.tap_delays[node]
            .as_mut()
            .expect("validated live tap delay");
        let frames = delay.history.nrows();
        let delay_frames = (delay_seconds * rate).max(1.0);
        if !delay_seconds.is_finite()
            || delay_seconds <= 0.0
            || delay_frames > frames as f64
            || !feedback.is_finite()
            || !(0.0..1.0).contains(&feedback)
        {
            return Err(NativeError::Message("Invalid live tap delay parameters"));
        }
        delay.retime(delay_frames)?;
        for channel in 0..channels {
            let wet = delay
                .heads
                .iter()
                .filter(|h| h.active)
                .map(|head| {
                    delay_read(&delay.history, delay.write, head.delay, channel)
                        .map(|sample| head.gain * sample)
                })
                .sum::<NativeResult<f64>>()?;
            self.filtered[channel] = wet;
            self.wet[channel] = wet;
        }
        if let Some(damping) = &mut delay.damping {
            damping.process(
                &mut self.filtered[..channels],
                self.resolved[[node, 5]],
                rate,
            )?;
            for channel in 0..channels {
                self.filtered[channel] = self.wet[channel] - self.filtered[channel];
            }
        } else if self.resolved[[node, 5]] != 0.0 {
            return Err(NativeError::Message("Tap delay damping is not prepared"));
        }
        if let Some(matrix) = &mut delay.feedback_matrix {
            matrix.process(
                ArrayView1::from(&self.filtered[..channels]),
                &mut self.routed[..channels],
            )?;
        } else {
            self.routed[..channels].copy_from_slice(&self.filtered[..channels]);
        }
        for channel in 0..channels {
            let stored = self.dry[channel] + feedback * self.routed[channel];
            if !stored.is_finite() {
                return Err(NativeError::Message("Non-finite tap delay feedback"));
            }
            let stored = if stored.abs() < delay.state_floor {
                0.0
            } else {
                stored
            };
            delay.non_silent -= usize::from(
                delay.history[[delay.write, channel]].abs() >= self.tail_thresholds[node],
            );
            delay.non_silent += usize::from(stored.abs() >= self.tail_thresholds[node]);
            delay.history[[delay.write, channel]] = stored;
        }
        delay.write = (delay.write + 1) % frames;
        delay_math::advance_heads(&mut delay.heads, delay.current);
        Ok(())
    }

    fn process_reverb(&mut self, node: usize, input: usize, rate: f64) -> NativeResult<()> {
        let delay = self.tap_delays[node]
            .as_mut()
            .expect("prepared reverb predelay");
        let seconds = self.resolved[[node, 0]];
        if !seconds.is_finite() || seconds < 0.0 || seconds > self.parameters[[node, 6]] {
            return Err(NativeError::Message("Invalid reverb predelay"));
        }
        delay.retime(seconds * rate)?;
        let threshold = self.tail_thresholds[node];
        let mut delayed = [0.0; 2];
        for (channel, sample) in delayed.iter_mut().enumerate() {
            let dry = if self.widths[input] == 1 {
                self.port_values[[node, 0, 0]] / std::f64::consts::SQRT_2
            } else {
                self.port_values[[node, 0, channel]]
            };
            delay.non_silent -=
                usize::from(delay.history[[delay.write, channel]].abs() >= threshold);
            delay.non_silent += usize::from(dry.abs() >= threshold);
            delay.history[[delay.write, channel]] = dry;
            *sample = delay
                .heads
                .iter()
                .filter(|head| head.active)
                .map(|head| {
                    delay_read(&delay.history, delay.write, head.delay, channel)
                        .map(|sample| head.gain * sample)
                })
                .sum::<NativeResult<f64>>()?;
        }
        delay.write = (delay.write + 1) % delay.history.nrows();
        delay_math::advance_heads(&mut delay.heads, delay.current);
        let output = self.reverbs[node]
            .as_mut()
            .expect("prepared reverb")
            .process(
                delayed,
                self.resolved[[node, 3]],
                self.resolved[[node, 5]],
                rate,
                delay.state_floor,
                threshold,
            )?;
        self.wet[..2].copy_from_slice(&output);
        Ok(())
    }

    fn process_modulated_delay(
        &mut self,
        node: usize,
        channels: usize,
        rate: f64,
    ) -> NativeResult<()> {
        let base = self.resolved[[node, 0]];
        let depth = self.resolved[[node, 3]];
        let rate_hz = self.resolved[[node, 4]];
        let feedback = self.resolved[[node, 5]];
        let delay = self.modulated_delays[node]
            .as_mut()
            .expect("validated live modulated delay");
        let frames = delay.history.nrows();
        if !(0.0..1.0).contains(&feedback) {
            return Err(NativeError::Message(
                "Invalid live modulated delay parameters",
            ));
        }
        let next_phase = delay_math::advance_phase(delay.phase, rate_hz, rate)
            .map_err(|_| NativeError::Message("Invalid live modulated delay parameters"))?;
        for channel in 0..channels {
            let delay_frames = delay_math::modulated_frames(
                delay.waveform,
                delay.phase,
                delay.phase_offsets[channel],
                base,
                depth,
                rate,
            )
            .map_err(|_| NativeError::Message("Invalid live modulated delay parameters"))?;
            let wet = delay_read(&delay.history, delay.write, delay_frames, channel)
                .map_err(|_| NativeError::Message("Invalid live modulated delay read"))?;
            let stored = self.wet[channel] + feedback * wet;
            let stored = if stored.abs() < delay.state_floor {
                0.0
            } else {
                stored
            };
            delay.non_silent -= usize::from(
                delay.history[[delay.write, channel]].abs() >= self.tail_thresholds[node],
            );
            delay.non_silent += usize::from(stored.abs() >= self.tail_thresholds[node]);
            delay.history[[delay.write, channel]] = stored;
            self.wet[channel] = wet;
        }
        delay.write = (delay.write + 1) % frames;
        delay.phase = next_phase;
        Ok(())
    }

    pub(crate) fn snapshot(&self) -> EffectSnapshot {
        EffectSnapshot {
            kinds: self.kinds.clone(),
            rate: self.rate,
            main_input: self.main_input,
            tail_thresholds: self.tail_thresholds.clone(),
            ended: self.ended.clone(),
            stopped: self.stopped,
            widths: self.widths.clone(),
            input_routes: self.input_routes.clone(),
            sources: self.sources.clone(),
            port_names: self.port_names.clone(),
            controls: self.controls.clone(),
            follower_levels: self.follower_levels.clone(),
            held_follower_levels: self.held_follower_levels.clone(),
            pitch_trackers: self.pitch_trackers.clone(),
            output_source: self.output_source,
            parameters: self.parameters.clone(),
            generators: self.generators.clone(),
            ramps: self.ramps.clone(),
            filter_rows: self.filter_rows.clone(),
            filter_states: self.filter_states.clone(),
            granulators: self.granulators.clone(),
            tap_delays: self.tap_delays.clone(),
            modulated_delays: self.modulated_delays.clone(),
            reductions: self.reductions.clone(),
            reverbs: self.reverbs.clone(),
            waveshapers: self.waveshapers.clone(),
            rectifiers: self.rectifiers.clone(),
            lofi: self.lofi.clone(),
            auto_pans: self.auto_pans.clone(),
            peak_follower_limiters: self.peak_follower_limiters.clone(),
            oversampled_gates: self.oversampled_gates.clone(),
            oversampled_compressors: self.oversampled_compressors.clone(),
            sympathetic_strings: self.sympathetic_strings.clone(),
            hysteresis_distortions: self.hysteresis_distortions.clone(),
            plate_reverbs: self.plate_reverbs.clone(),
            frequency_shifters: self.frequency_shifters.clone(),
            captured_buffers: self.captured_buffers.clone(),
            loopers: self.loopers.clone(),
            spectral_freezes: self.spectral_freezes.clone(),
            spectral_blurs: self.spectral_blurs.clone(),
            spectral_delays: self.spectral_delays.clone(),
            spectral_morphs: self.spectral_morphs.clone(),
            click_reducers: self.click_reducers.clone(),
            spectral_denoisers: self.spectral_denoisers.clone(),
            phasers: self.phasers.clone(),
            highpasses: self.highpasses.clone(),
            resonants: self.resonants.clone(),
            convolutions: self.convolutions.clone(),
            bitcrushers: self.bitcrushers.clone(),
            octaves: self.octaves.clone(),
            limiters: self.limiters.clone(),
            transients: self.transients.clone(),
            multibands: self.multibands.clone(),
            mixers: self.mixers.clone(),
            gates: self.gates.clone(),
            expansion_gains: self.expansion_gains.clone(),
            alignment: self.alignment.clone(),
            control_delays: self.control_delays.clone(),
        }
    }

    pub(crate) fn validate_snapshot(&self, snapshot: &EffectSnapshot) -> PyResult<()> {
        if self.kinds != snapshot.kinds
            || self.rate != snapshot.rate
            || self.main_input != snapshot.main_input
            || self.tail_thresholds != snapshot.tail_thresholds
            || self.widths != snapshot.widths
            || self.input_routes != snapshot.input_routes
            || match (&self.generators, &snapshot.generators) {
                (Some(a), Some(b)) => {
                    a.targets != b.targets
                        || a.maps != b.maps
                        || a.route_plan != b.route_plan
                        || !a.bank.same_definition(&b.bank)
                }
                (None, None) => false,
                _ => true,
            }
            || self.sources != snapshot.sources
            || self.port_names != snapshot.port_names
            || self.controls.definitions != snapshot.controls.definitions
            || self.output_source != snapshot.output_source
            || self.filter_rows != snapshot.filter_rows
            || self
                .spectral_delays
                .iter()
                .zip(&snapshot.spectral_delays)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .spectral_blurs
                .iter()
                .zip(&snapshot.spectral_blurs)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => {
                        a.radius != b.radius || a.magnitudes.raw_dim() != b.magnitudes.raw_dim()
                    }
                    (None, None) => false,
                    _ => true,
                })
            || self.granulators.len() != snapshot.granulators.len()
            || self.tap_delays.len() != snapshot.tap_delays.len()
            || self.modulated_delays.len() != snapshot.modulated_delays.len()
            || self.highpasses.len() != snapshot.highpasses.len()
            || self.mixers.len() != snapshot.mixers.len()
            || self
                .mixers
                .iter()
                .zip(&snapshot.mixers)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .limiters
                .iter()
                .zip(&snapshot.limiters)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => a.history.raw_dim() != b.history.raw_dim(),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .convolutions
                .iter()
                .zip(&snapshot.convolutions)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .resonants
                .iter()
                .zip(&snapshot.resonants)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .highpasses
                .iter()
                .zip(&snapshot.highpasses)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .phasers
                .iter()
                .zip(&snapshot.phasers)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .plate_reverbs
                .iter()
                .zip(&snapshot.plate_reverbs)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .hysteresis_distortions
                .iter()
                .zip(&snapshot.hysteresis_distortions)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .sympathetic_strings
                .iter()
                .zip(&snapshot.sympathetic_strings)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .oversampled_compressors
                .iter()
                .zip(&snapshot.oversampled_compressors)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .oversampled_gates
                .iter()
                .zip(&snapshot.oversampled_gates)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .peak_follower_limiters
                .iter()
                .zip(&snapshot.peak_follower_limiters)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .auto_pans
                .iter()
                .zip(&snapshot.auto_pans)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .lofi
                .iter()
                .zip(&snapshot.lofi)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .rectifiers
                .iter()
                .zip(&snapshot.rectifiers)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .waveshapers
                .iter()
                .zip(&snapshot.waveshapers)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .frequency_shifters
                .iter()
                .zip(&snapshot.frequency_shifters)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .captured_buffers
                .iter()
                .zip(&snapshot.captured_buffers)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .loopers
                .iter()
                .zip(&snapshot.loopers)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .reverbs
                .iter()
                .zip(&snapshot.reverbs)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => a
                        .lines
                        .iter()
                        .map(Vec::len)
                        .ne(b.lines.iter().map(Vec::len)),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .granulators
                .iter()
                .zip(&snapshot.granulators)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .modulated_delays
                .iter()
                .zip(&snapshot.modulated_delays)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => {
                        a.history.raw_dim() != b.history.raw_dim()
                            || a.waveform != b.waveform
                            || a.phase_offsets != b.phase_offsets
                            || a.state_floor != b.state_floor
                    }
                    (None, None) => false,
                    _ => true,
                })
            || self
                .tap_delays
                .iter()
                .zip(&snapshot.tap_delays)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => {
                        a.history.raw_dim() != b.history.raw_dim()
                            || a.heads.len() != b.heads.len()
                            || a.fade_frames != b.fade_frames
                            || a.state_floor != b.state_floor
                            || match (&a.feedback_matrix, &b.feedback_matrix) {
                                (Some(a), Some(b)) => !a.same_coefficients(b),
                                (None, None) => false,
                                _ => true,
                            }
                            || match (&a.damping, &b.damping) {
                                (Some(a), Some(b)) => !a.same_capacity(b),
                                (None, None) => false,
                                _ => true,
                            }
                    }
                    (None, None) => false,
                    _ => true,
                })
            || self.parameters.raw_dim() != snapshot.parameters.raw_dim()
            || self
                .kinds
                .iter()
                .enumerate()
                .any(|(node, kind)| match *kind {
                    43 => self.parameters[[node, 0]] != snapshot.parameters[[node, 0]],
                    44 => [0, 3].into_iter().any(|slot| {
                        self.parameters[[node, slot]] != snapshot.parameters[[node, slot]]
                    }),
                    14 => self.parameters.get((node, 6)) != snapshot.parameters.get((node, 6)),
                    29 => self.parameters[[node, 8]] != snapshot.parameters[[node, 8]],
                    45 => [0, 3, 4, 6].into_iter().any(|slot| {
                        self.parameters[[node, slot]] != snapshot.parameters[[node, slot]]
                    }),
                    _ => false,
                })
            || self.crossfader_laws.iter().enumerate().any(|(node, law)| {
                law.is_some_and(|law| snapshot.parameters[[node, 3]] != f64::from(u8::from(law)))
            })
            || self.matrices.iter().enumerate().any(|(node, matrix)| {
                matrix
                    .as_ref()
                    .is_some_and(|matrix| !matrix.matches_parameters(snapshot.parameters.row(node)))
            })
            || self.filter_states.raw_dim() != snapshot.filter_states.raw_dim()
        {
            return Err(PyValueError::new_err(
                "Snapshot belongs to a different live effect graph",
            ));
        }
        Ok(())
    }

    pub(crate) fn restore(&mut self, snapshot: &EffectSnapshot) -> PyResult<()> {
        self.validate_snapshot(snapshot)?;
        self.parameters.assign(&snapshot.parameters);
        self.controls.clone_from(&snapshot.controls);
        self.follower_levels.clone_from(&snapshot.follower_levels);
        self.held_follower_levels
            .clone_from(&snapshot.held_follower_levels);
        self.pitch_trackers.clone_from(&snapshot.pitch_trackers);
        self.generators.clone_from(&snapshot.generators);
        self.ramps.assign(&snapshot.ramps);
        self.filter_states.assign(&snapshot.filter_states);
        self.granulators.clone_from(&snapshot.granulators);
        self.tap_delays.clone_from(&snapshot.tap_delays);
        self.modulated_delays.clone_from(&snapshot.modulated_delays);
        self.reductions.clone_from(&snapshot.reductions);
        self.reverbs.clone_from(&snapshot.reverbs);
        self.waveshapers.clone_from(&snapshot.waveshapers);
        self.rectifiers.clone_from(&snapshot.rectifiers);
        self.lofi.clone_from(&snapshot.lofi);
        self.auto_pans.clone_from(&snapshot.auto_pans);
        self.peak_follower_limiters
            .clone_from(&snapshot.peak_follower_limiters);
        self.oversampled_gates
            .clone_from(&snapshot.oversampled_gates);
        self.oversampled_compressors
            .clone_from(&snapshot.oversampled_compressors);
        self.sympathetic_strings
            .clone_from(&snapshot.sympathetic_strings);
        self.hysteresis_distortions
            .clone_from(&snapshot.hysteresis_distortions);
        self.plate_reverbs.clone_from(&snapshot.plate_reverbs);
        self.frequency_shifters
            .clone_from(&snapshot.frequency_shifters);
        self.captured_buffers.clone_from(&snapshot.captured_buffers);
        self.loopers.clone_from(&snapshot.loopers);
        self.spectral_freezes.clone_from(&snapshot.spectral_freezes);
        self.spectral_blurs.clone_from(&snapshot.spectral_blurs);
        self.spectral_delays.clone_from(&snapshot.spectral_delays);
        self.spectral_morphs.clone_from(&snapshot.spectral_morphs);
        self.click_reducers.clone_from(&snapshot.click_reducers);
        self.spectral_denoisers
            .clone_from(&snapshot.spectral_denoisers);
        self.phasers.clone_from(&snapshot.phasers);
        self.highpasses.clone_from(&snapshot.highpasses);
        self.resonants.clone_from(&snapshot.resonants);
        self.convolutions.clone_from(&snapshot.convolutions);
        self.bitcrushers.clone_from(&snapshot.bitcrushers);
        self.octaves.clone_from(&snapshot.octaves);
        self.limiters.clone_from(&snapshot.limiters);
        self.transients.clone_from(&snapshot.transients);
        self.multibands.clone_from(&snapshot.multibands);
        self.mixers.clone_from(&snapshot.mixers);
        self.gates.clone_from(&snapshot.gates);
        self.expansion_gains.clone_from(&snapshot.expansion_gains);
        self.alignment.clone_from(&snapshot.alignment);
        self.control_delays.clone_from(&snapshot.control_delays);
        self.ended.clone_from(&snapshot.ended);
        self.stopped = snapshot.stopped;
        Ok(())
    }
}

impl LiveTapDelay {
    fn retime(&mut self, frames: f64) -> NativeResult<()> {
        delay_math::retime(&mut self.heads, &mut self.current, frames, self.fade_frames)
            .map_err(|_| NativeError::Message("Tap retiming exceeds prepared read-head capacity"))
    }
}

fn intrinsic_latency(kind: u8, parameters: numpy::ndarray::ArrayView1<'_, f64>) -> usize {
    match kind {
        4 => 48,
        26 => ufor::effects::frequency_shifter::LATENCY,
        29 | 40..=42 | 44 => SPECTRAL_FREEZE_WINDOW_FRAMES,
        43 => 1,
        19 => parameters[0] as usize,
        22 => parameters[4] as usize,
        _ => 0,
    }
}

fn delay_read(
    history: &Array2<f64>,
    write: usize,
    delay: f64,
    channel: usize,
) -> NativeResult<f64> {
    let tap = LinearTap::new(write, history.nrows(), delay)
        .map_err(|_| NativeError::Message("Invalid live delay read"))?;
    Ok(tap.read(|frame| history[[frame, channel]]))
}

impl LiveGranulator {
    fn new(
        history_frames: usize,
        grain_frames: usize,
        maximum_grains: usize,
        channels: usize,
        freeze_crossfade_frames: usize,
        maximum_duration_seconds: f64,
    ) -> Self {
        Self {
            history: Array2::zeros((history_frames, channels)),
            history_start: 0,
            history_len: 0,
            history_write: 0,
            grains: (0..maximum_grains)
                .map(|_| LiveGrain {
                    samples: Array2::zeros((grain_frames, channels)),
                    len: 0,
                    index: 0,
                    gain: 0.0,
                    active: false,
                })
                .collect(),
            phase: 0.0,
            counter: 0,
            frame: 0,
            frozen: false,
            frozen_start: 0,
            order: vec![0; maximum_grains],
            active_count: 0,
            freeze_crossfade_frames,
            maximum_duration_seconds,
        }
    }

    fn same_capacity(&self, other: &Self) -> bool {
        self.history.raw_dim() == other.history.raw_dim()
            && self.grains.len() == other.grains.len()
            && self.order.len() == other.order.len()
            && self.freeze_crossfade_frames == other.freeze_crossfade_frames
            && self.maximum_duration_seconds == other.maximum_duration_seconds
            && self
                .grains
                .iter()
                .zip(&other.grains)
                .all(|(a, b)| a.samples.raw_dim() == b.samples.raw_dim())
    }

    fn process(
        &mut self,
        input: &mut [f64],
        parameters: [f64; 5],
        rate: f64,
        ended: bool,
    ) -> NativeResult<()> {
        let [duration_seconds, density, lookback, ratio, jitter_seconds] = parameters;
        if duration_seconds <= 0.0
            || duration_seconds > self.maximum_duration_seconds
            || density <= 0.0
            || density > rate
            || lookback < 0.0
            || ratio <= 0.0
            || jitter_seconds < 0.0
        {
            return Err(NativeError::Message("Invalid live granulator parameter"));
        }
        if !self.frozen && !ended {
            for (channel, value) in input.iter().enumerate() {
                self.history[[self.history_write, channel]] = *value;
            }
            self.history_write = (self.history_write + 1) % self.history.nrows();
            if self.history_len < self.history.nrows() {
                self.history_len += 1;
            } else {
                self.history_start += 1;
            }
        }
        let (launch, phase) = granular::advance(self.phase, density, rate);
        self.phase = phase;
        if launch {
            let launch_counter = self.counter;
            self.counter = self.counter.wrapping_add(1);
            let slot = if !ended || self.frozen {
                self.grains.iter().position(|v| !v.active)
            } else {
                None
            };
            if let Some(slot) = slot {
                let duration = (duration_seconds * rate).round_ties_even().max(2.0) as usize;
                let end = self.frame as f64 - lookback * rate
                    + jitter_seconds * rate * granular::jitter(launch_counter);
                let start = end - (duration - 1) as f64 * ratio;
                if duration <= self.grains[slot].samples.nrows()
                    && self.capture(slot, start, ratio, duration)
                {
                    let grain = &mut self.grains[slot];
                    grain.len = duration;
                    grain.index = 0;
                    grain.gain = granular::overlap_gain(density, duration_seconds);
                    grain.active = true;
                    self.order[self.active_count] = slot;
                    self.active_count += 1;
                }
            }
        }
        input.fill(0.0);
        for index in 0..self.active_count {
            let grain = &mut self.grains[self.order[index]];
            let window = granular::window(grain.index, grain.len);
            for (channel, value) in input.iter_mut().enumerate() {
                *value += grain.samples[[grain.index, channel]] * window * grain.gain;
            }
            grain.index += 1;
            if grain.index == grain.len {
                grain.active = false;
            }
        }
        let mut active = 0;
        for index in 0..self.active_count {
            if self.grains[self.order[index]].active {
                self.order[active] = self.order[index];
                active += 1;
            }
        }
        self.active_count = active;
        self.frame = self
            .frame
            .checked_add(1)
            .ok_or(NativeError::Message("Live granulator frame overflow"))?;
        Ok(())
    }

    fn capture(&mut self, slot: usize, start: f64, ratio: f64, frames: usize) -> bool {
        if self.frozen && self.history_len < 2 {
            return false;
        }
        for i in 0..frames {
            let position = start + i as f64 * ratio;
            if self.frozen {
                let crossfade = self
                    .freeze_crossfade_frames
                    .min(self.history_len.saturating_sub(1) / 2);
                let period = self.history_len - crossfade;
                let offset = (position - self.history_start as f64).rem_euclid(period as f64);
                let lower = offset.floor() as usize;
                let upper = (lower + 1) % period;
                let fraction = offset - lower as f64;
                for channel in 0..self.history.ncols() {
                    let a = self.frozen_value(lower, period, crossfade, channel);
                    let b = self.frozen_value(upper, period, crossfade, channel);
                    self.grains[slot].samples[[i, channel]] = a + (b - a) * fraction;
                }
                continue;
            }
            let lower = position.floor() as i64;
            let upper = lower + 1;
            if lower < self.history_start || upper >= self.history_start + self.history_len as i64 {
                return false;
            }
            let fraction = position - lower as f64;
            let first = self.history_index(lower);
            let second = self.history_index(upper);
            for channel in 0..self.history.ncols() {
                let a = self.history[[first, channel]];
                let b = self.history[[second, channel]];
                self.grains[slot].samples[[i, channel]] = a + (b - a) * fraction;
            }
        }
        true
    }

    fn frozen_value(&self, offset: usize, period: usize, crossfade: usize, channel: usize) -> f64 {
        if offset >= crossfade {
            return self.history[[
                self.history_index(self.history_start + offset as i64),
                channel,
            ]];
        }
        let weight = offset as f64 / crossfade as f64;
        let outgoing = self.history[[
            self.history_index(self.history_start + period as i64 + offset as i64),
            channel,
        ]];
        let incoming = self.history[[
            self.history_index(self.history_start + offset as i64),
            channel,
        ]];
        (1.0 - weight) * outgoing + weight * incoming
    }

    fn history_index(&self, frame: i64) -> usize {
        let oldest =
            (self.history_write + self.history.nrows() - self.history_len) % self.history.nrows();
        (oldest + (frame - self.history_start) as usize) % self.history.nrows()
    }
}
