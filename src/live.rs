//! One native owner for persistent generated sources and callback scratch.

use crate::amplitude::{SampleAmplitude, SampleTiming, frame_time};
use crate::band_limited;
use crate::effects::runtime::{EffectGeneratorMaps, EffectRuntime, EffectSnapshot};
use crate::error::{NativeError, NativeResult};
use crate::filters::{FilterBank, Inputs};
use crate::queue::{ActionBuffer, BATCH_ACTIONS, scratch_length, zeros};
use crate::runtime::controls::{
    CallbackControlInput, CallbackFrame, ControlBank, KEY_PRESSURE_ACTION, control_definitions,
};
use crate::runtime::generators::GeneratorBank;
use crate::runtime::preparation;
use crate::runtime::routes::RoutePlan;
use crate::runtime::{SynthRuntime, SynthRuntimeSnapshot, route_map};
use crate::sampler::{SampleBuffer, SampleTraversal};
use numpy::ndarray::{Array2, ArrayViewMut2};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PySequence;
use std::f64::consts::TAU;
use std::sync::Arc;
use ufor::envelfo::Waveform;
use ufor::modulation::math::Mapping;
use ufor::oscillator::{advance_phase, sample_at_angle};
use ufor::samples::crossfade::weight_at_position;
use ufor::samples::cursor::Cursor;
use ufor::samples::loop_points::ResolvedLoopPoints;
use ufor::samples::playback::tuned_pitch_ratio;
use ufor::samples::processing::{EqualizerBand, FilterBoundary};
use ufor::samples::routing::{PanLaw, pan_gains, stereo_matrix};
use ufor::samples::source::{
    BandLimitedWaveform, GeneratedSource, NoiseDistribution, OscillatorPairMode, Partial,
    UnisonWaveform,
};
use ufor::samples::window::SourceWindow;

type SampleEqualizerInput = (usize, usize, usize, usize, String);
type SamplerBusDefinition = (
    String,
    usize,
    [usize; 2],
    Vec<(usize, f64)>,
    Vec<(usize, usize, f64)>,
);

struct Source {
    runtime: SourceRuntime,
    actions: ActionBuffer,
    sends: Vec<(usize, f64)>,
}

struct SamplerBus {
    definition: SamplerBusDefinition,
    runtime: EffectRuntime,
    output: Array2<f64>,
}

// Each instrument sums its native slots and internal bus returns before
// processing. Routes -1 and -2 are main and host, -3-i selects insert i.
type InsertDefinition = (Vec<usize>, Vec<usize>, String);

struct Insert {
    definition: InsertDefinition,
    graph: EffectRuntime,
    output: Array2<f64>,
    alignment: Array2<f64>,
}

#[derive(Clone)]
struct InsertSnapshot {
    definition: InsertDefinition,
    graph: EffectSnapshot,
    alignment: Array2<f64>,
}

fn align(
    history: &mut Array2<f64>,
    start: usize,
    frames: usize,
    mut block: ArrayViewMut2<'_, f64>,
) {
    if history.nrows() == 0 {
        return;
    }
    let mut at = start % history.nrows();
    for frame in 0..frames {
        for channel in 0..history.ncols() {
            std::mem::swap(&mut history[[at, channel]], &mut block[[frame, channel]]);
        }
        at = (at + 1) % history.nrows();
    }
}

#[derive(Clone)]
enum SourceRuntime {
    Generated(Box<SynthRuntime>),
    Sample(Box<SampleRuntime>),
}

#[derive(Clone)]
struct FileSignal {
    buffer: SampleBuffer,
    initial_cursor: Box<Cursor>,
    end_hold_release_time_constant_seconds: Option<f64>,
    repeat_span_frames: Option<i64>,
    cursors: Vec<Cursor>,
}

#[derive(Clone, PartialEq)]
struct UnisonComponent {
    frequency_ratio: f64,
    gains: [f64; 2],
}

#[derive(Clone, PartialEq)]
enum OscillatorLayout {
    Single,
    Partials {
        tracks: Arc<[Partial]>,
        clock: f64,
        residual: Option<(Arc<[f64]>, f64)>,
    },
    Wavetable {
        bank: band_limited::Wavetable,
        scan: f64,
        target: Option<usize>,
    },
    Unison(Vec<UnisonComponent>),
    Pair {
        mode: OscillatorPairMode,
        frequency_ratio: f64,
        depth: f64,
        stereo: bool,
    },
}

impl OscillatorLayout {
    fn count(&self) -> usize {
        match self {
            Self::Single | Self::Wavetable { .. } => 1,
            Self::Unison(components) => components.len(),
            Self::Partials { tracks, .. } => tracks.len(),
            Self::Pair { .. } => 2,
        }
    }
}

#[derive(Clone)]
enum SampleSignal {
    File(FileSignal),
    Granular(crate::granular::Slot),
    Oscillator {
        reference_hz: f64,
        initial_phase: f64,
        bank: Option<&'static band_limited::Bank>,
        phases: Vec<(f64, f64)>,
        layout: OscillatorLayout,
    },
    Silence,
    Noise {
        distribution: NoiseDistribution,
        peak: f64,
        stereo: bool,
        keys: Vec<u64>,
    },
}

impl SampleSignal {
    fn same_definition(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Granular(a), Self::Granular(b)) => a.same_definition(b),
            (Self::File(a), Self::File(b)) => {
                a.initial_cursor == b.initial_cursor
                    && a.end_hold_release_time_constant_seconds
                        == b.end_hold_release_time_constant_seconds
                    && a.repeat_span_frames == b.repeat_span_frames
                    && a.buffer.audio.as_ref() == b.buffer.audio.as_ref()
            }
            (
                Self::Oscillator {
                    reference_hz: a_hz,
                    initial_phase: a_phase,
                    bank: a_bank,
                    layout: a_layout,
                    ..
                },
                Self::Oscillator {
                    reference_hz: b_hz,
                    initial_phase: b_phase,
                    bank: b_bank,
                    layout: b_layout,
                    ..
                },
            ) => {
                a_hz == b_hz
                    && a_phase == b_phase
                    && a_bank.map(|bank| bank.waveform) == b_bank.map(|bank| bank.waveform)
                    && a_layout == b_layout
            }
            (Self::Silence, Self::Silence) => true,
            (
                Self::Noise {
                    distribution: a,
                    peak: a_peak,
                    stereo: a_stereo,
                    ..
                },
                Self::Noise {
                    distribution: b,
                    peak: b_peak,
                    stereo: b_stereo,
                    ..
                },
            ) => a == b && a_peak == b_peak && a_stereo == b_stereo,
            _ => false,
        }
    }
}

fn periodic_sample(
    bank: Option<&band_limited::Bank>,
    state: &mut (f64, f64),
    frequency: f64,
    rate: f64,
    signed: bool,
) -> NativeResult<f64> {
    if !frequency.is_finite() || (!signed && frequency <= 0.0) {
        return Err(NativeError::Message(if signed {
            "Generated FM carrier frequencies must be finite"
        } else if bank.is_some() {
            "Generated band-limited frequencies must be positive and finite"
        } else {
            "Generated sine frequencies must be positive and finite"
        }));
    }
    Ok(if let Some(bank) = bank {
        bank.sample(state, frequency, rate)
    } else {
        let (phase, error) = *state;
        *state = advance_phase(phase, error, frequency, rate);
        sample_at_angle(Waveform::Sine, TAU * (phase / rate), 0.5)
    })
}

fn partial_amplitude(track: &Partial, frame: f64) -> f64 {
    let points = &track.amplitude;
    let next = points.partition_point(|p| p.frame as f64 <= frame);
    let left = points[next - 1];
    let Some(right) = points.get(next) else {
        return left.value;
    };
    let weight = (frame - left.frame as f64) / (right.frame - left.frame) as f64;
    left.value + weight * (right.value - left.value)
}

fn multi_oscillator_waveform(waveform: UnisonWaveform) -> Option<BandLimitedWaveform> {
    match waveform {
        UnisonWaveform::Sine => None,
        UnisonWaveform::Triangle => Some(BandLimitedWaveform::Triangle),
        UnisonWaveform::Square => Some(BandLimitedWaveform::Square),
        UnisonWaveform::Saw => Some(BandLimitedWaveform::Saw),
    }
}

#[derive(Clone)]
struct SampleRuntime {
    direct_gain: f64,
    controls: ControlBank,
    route_maps: Vec<Vec<Mapping>>,
    route_plan: RoutePlan,
    generators: Option<GeneratorBank>,
    route_depth_parameters: Vec<(usize, usize, usize)>,
    route_depth_scales: Vec<f64>,
    generator_active: Vec<bool>,
    crossfades: Vec<(bool, bool)>,
    filter_routes: Vec<SampleFilter>,
    equalizer_routes: Vec<SampleEqualizer>,
    // Common and slot amplitude/tuning, EQ, spatial, oscillator pair, LFO and filter parameters,
    // followed by crossfades.
    parameters: Vec<f64>,
    parameter_partials: Vec<f64>,
    filters: Vec<FilterBank>,
    filter_after_amplitude: bool,
    signal: SampleSignal,
    rate: f64,
    routes: Array2<f64>,
    spatial: Option<SampleSpatial>,
    oscillator_pair: Option<(usize, usize)>,
    modal_start: Option<usize>,
    modal_banks: Vec<crate::modal::Bank>,
    ringing: Vec<bool>,
    amplitude: SampleAmplitude,
    minimum_hold_frames: f64,
    // Onset ratios for generated slots, scaled by the asset rate for file slots.
    steps: Vec<f64>,
    gains: Vec<f64>,
    active: Vec<bool>,
    ages: Vec<usize>,
    delays: Vec<usize>,
    release_frames: Vec<Option<f64>>,
    fade_starts: Vec<Option<usize>>,
    fade_frames: Vec<f64>,
    fade_gains: Vec<f64>,
    source_values: Vec<f64>,
    frame: usize,
}

#[derive(Clone, Copy, PartialEq)]
struct SampleSpatial {
    law: PanLaw,
    axes: SampleSpatialAxes,
    pair_start: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum SampleSpatialAxes {
    Pan((usize, usize)),
    Stereo([(usize, usize); 3]),
}

#[derive(Clone, PartialEq)]
struct SampleFilter {
    cutoff: usize,
    q: usize,
    stages: usize,
    boundary: FilterBoundary,
    minimum: f64,
    maximum: f64,
}

#[derive(Clone, PartialEq)]
struct SampleEqualizer {
    band: usize,
    targets: [usize; 3],
    definition: EqualizerBand,
}

#[derive(Clone)]
enum SourceSnapshot {
    Generated(Box<SynthRuntimeSnapshot>),
    Sample(Box<SampleRuntime>),
}

#[pyclass(frozen)]
#[derive(Clone)]
pub struct LiveRuntimeSnapshot {
    sources: Vec<SourceSnapshot>,
    effects: Option<EffectSnapshot>,
    sampler_buses: Vec<(SamplerBusDefinition, EffectSnapshot)>,
    inserts: Vec<InsertSnapshot>,
    alignment: Vec<Array2<f64>>,
    #[pyo3(get)]
    frame: usize,
    failed: bool,
}

#[pyclass(unsendable)]
pub struct LiveRuntime {
    sources: Vec<Source>,
    source_scratch: Array2<f64>,
    output_scratch: Array2<f64>,
    maximum_block_frames: usize,
    channels: usize,
    action_capacity: usize,
    rate: f64,
    effects: Option<EffectRuntime>,
    sampler_buses: Vec<SamplerBus>,
    inserts: Vec<Insert>,
    alignment: Vec<Array2<f64>>,
    frame: usize,
    failed: bool,
}

#[pymethods]
impl LiveRuntime {
    #[new]
    fn new(
        py: Python<'_>,
        runtimes: Vec<Py<SynthRuntime>>,
        maximum_block_frames: usize,
        action_capacity: usize,
        batch_capacity: usize,
    ) -> PyResult<Self> {
        if runtimes.is_empty()
            || maximum_block_frames == 0
            || action_capacity == 0
            || batch_capacity == 0
            || action_capacity < BATCH_ACTIONS
        {
            return Err(PyValueError::new_err("Invalid live runtime capacity"));
        }
        scratch_length(&[maximum_block_frames, runtimes[0].borrow(py).channels()])?;
        let runtimes = runtimes
            .iter()
            .map(|v| {
                let mut runtime = v.borrow(py).clone();
                runtime.generators.prepare_patch(runtime.frame())?;
                Ok(runtime)
            })
            .collect::<PyResult<Vec<_>>>()?;
        let channels = runtimes[0].channels();
        let rate = runtimes[0].rate();
        let frame = runtimes[0].frame();
        if runtimes
            .iter()
            .any(|v| v.channels() != channels || v.rate() != rate || v.frame() != frame)
        {
            return Err(PyValueError::new_err(
                "Live runtime sources must share rate, channels, and frame",
            ));
        }
        let sources = runtimes
            .into_iter()
            .map(|runtime| {
                Ok(Source {
                    runtime: SourceRuntime::Generated(Box::new(runtime)),
                    actions: ActionBuffer::new(action_capacity, batch_capacity)?,
                    sends: Vec::new(),
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            sources,
            source_scratch: zeros((maximum_block_frames, channels))?,
            output_scratch: zeros((maximum_block_frames, channels))?,
            maximum_block_frames,
            channels,
            action_capacity,
            rate,
            effects: None,
            sampler_buses: Vec::new(),
            inserts: Vec::new(),
            alignment: Vec::new(),
            frame,
            failed: false,
        })
    }

    #[staticmethod]
    fn empty(
        rate: f64,
        channels: usize,
        maximum_block_frames: usize,
        action_capacity: usize,
    ) -> PyResult<Self> {
        if !rate.is_finite()
            || rate <= 0.0
            || channels == 0
            || maximum_block_frames == 0
            || action_capacity < BATCH_ACTIONS
        {
            return Err(PyValueError::new_err("Invalid empty live runtime"));
        }
        scratch_length(&[action_capacity, 6])?;
        Ok(Self {
            sources: vec![],
            source_scratch: zeros((maximum_block_frames, channels))?,
            output_scratch: zeros((maximum_block_frames, channels))?,
            maximum_block_frames,
            channels,
            action_capacity,
            rate,
            effects: None,
            sampler_buses: Vec::new(),
            inserts: Vec::new(),
            alignment: Vec::new(),
            frame: 0,
            failed: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (kinds, sources, parameters, output_source, filters, granulators, tap_delays, modulated_delays, widths, main_input, tail_thresholds, port_names, control_plan, impulses, batch_capacity, input_routes=None, *, sampler_bus=None))]
    fn set_effect_graph(
        &mut self,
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
        control_plan: crate::effects::runtime::controls::Definitions,
        impulses: crate::effects::runtime::convolution::Definitions<'_>,
        batch_capacity: usize,
        input_routes: Option<Vec<Vec<i64>>>,
        sampler_bus: Option<SamplerBusDefinition>,
    ) -> PyResult<()> {
        if self.frame != 0
            || (sampler_bus.is_none() && self.effects.is_some())
            || !self.alignment.is_empty()
            || batch_capacity == 0
        {
            return Err(PyValueError::new_err("Invalid live effect graph setup"));
        }
        let inputs = widths
            .len()
            .checked_sub(kinds.len())
            .ok_or_else(|| PyValueError::new_err("Invalid live effect port widths"))?;
        let routes = input_routes.unwrap_or_else(|| vec![vec![-1]]);
        if let Some((_, maximum, pair, sends, returns)) = &sampler_bus {
            if inputs != 1
                || routes != [vec![-1]]
                || kinds
                    .iter()
                    .any(|kind| !matches!(kind, 0 | 2 | 5 | 11 | 30..=38))
                || widths.first() != Some(&2)
                || widths.get(output_source) != Some(&2)
                || *maximum < self.maximum_block_frames
                || pair[0] == pair[1]
                || pair.iter().any(|channel| *channel >= self.channels)
                || sends.iter().any(|(source, gain)| {
                    !matches!(
                        self.sources.get(*source).map(|s| &s.runtime),
                        Some(SourceRuntime::Sample(_))
                    ) || !gain.is_finite()
                        || *gain < 0.0
                })
                || returns.is_empty()
                || returns.iter().any(|(input, output, gain)| {
                    *input >= 2 || *output >= self.channels || !gain.is_finite()
                })
            {
                return Err(PyValueError::new_err(
                    "Invalid native sampler effect bus setup",
                ));
            }
        } else if routes.len() != inputs
            || routes.iter().enumerate().any(|(input, route)| {
                route.is_empty()
                    || route.iter().any(|source| {
                        *source < -2 - self.inserts.len() as i64
                            || *source >= self.sources.len() as i64
                    })
                    || (route.iter().any(|source| *source < 0) && route.len() != 1)
                    || (route != &[-2] && widths[input] != self.channels)
            })
        {
            return Err(PyValueError::new_err("Invalid live effect input routing"));
        }
        let prepared = EffectRuntime::new(
            kinds,
            sources,
            parameters,
            output_source,
            filters,
            granulators,
            tap_delays,
            modulated_delays,
            self.rate,
            widths,
            main_input,
            tail_thresholds,
            port_names,
            control_plan,
            impulses,
            routes,
            self.maximum_block_frames,
            self.action_capacity,
            batch_capacity,
        )?;
        if let Some(definition) = sampler_bus {
            let bus = self.sampler_buses.len();
            for (source, gain) in &definition.3 {
                if *gain != 0.0 {
                    self.sources[*source].sends.push((bus, *gain));
                }
            }
            self.sampler_buses.push(SamplerBus {
                definition,
                runtime: prepared,
                output: zeros((self.maximum_block_frames, 2))?,
            });
        } else {
            self.output_scratch =
                zeros((self.maximum_block_frames, prepared.widths[output_source]))?;
            self.effects = Some(prepared);
        }
        Ok(())
    }

    #[pyo3(signature = (generators, maps, *, route_order=None))]
    fn set_effect_generators(
        &mut self,
        generators: &GeneratorBank,
        maps: EffectGeneratorMaps,
        route_order: Option<Vec<(usize, usize)>>,
    ) -> PyResult<()> {
        let effects = self
            .effects
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("Effect graph is not prepared"))?;
        if self.frame != 0 {
            return Err(PyValueError::new_err("Invalid live effect generator setup"));
        }
        effects.set_effect_generators(generators, maps, route_order)
    }

    fn attach_instrument(
        &mut self,
        slots: Vec<usize>,
        buses: Vec<usize>,
        identity: String,
        delay: usize,
    ) -> PyResult<()> {
        if self.frame != 0
            || slots.is_empty()
            || slots.iter().any(|i| {
                *i >= self.sources.len() || self.inserts.iter().any(|v| v.definition.0.contains(i))
            })
            || buses.iter().any(|i| {
                *i >= self.sampler_buses.len()
                    || self.inserts.iter().any(|v| v.definition.1.contains(i))
            })
            || self
                .effects
                .as_ref()
                .is_none_or(|g| g.input_routes != [vec![-1]])
            || self.output_scratch.ncols() != self.channels
            || !self.alignment.is_empty()
        {
            return Err(PyValueError::new_err(
                "Invalid instrument effect attachment",
            ));
        }
        let output = zeros((self.maximum_block_frames, self.channels))?;
        let alignment = zeros((delay, self.channels))?;
        self.inserts.push(Insert {
            definition: (slots, buses, identity),
            graph: self.effects.take().unwrap(),
            output,
            alignment,
        });
        Ok(())
    }

    fn set_mix_latency(&mut self, frames: usize) -> PyResult<()> {
        if self.frame != 0 || !self.alignment.is_empty() {
            return Err(PyValueError::new_err("Invalid mix latency setup"));
        }
        self.alignment = if let Some(graph) = &self.effects {
            graph
                .input_routes
                .iter()
                .enumerate()
                .map(|(i, route)| zeros((if route[0] < -2 { 0 } else { frames }, graph.widths[i])))
                .collect::<PyResult<_>>()?
        } else {
            vec![zeros((frames, self.channels))?]
        };
        Ok(())
    }

    fn submit_effects(&mut self, actions: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let Some(effects) = &mut self.effects else {
            return Err(PyValueError::new_err("Live runtime has no effect graph"));
        };
        effects.actions.validate(&actions, self.failed, "effect")?;
        effects.actions.publish(&actions);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (traversal, routes, envelope, minimum_hold_frames, voices, batch_capacity, filters, filter_after_amplitude, *, max_records=10000, direct_gain=1.0, stage_controls=None))]
    fn add_sample(
        &mut self,
        traversal: &SampleTraversal,
        routes: PyReadonlyArray2<'_, f64>,
        envelope: String,
        minimum_hold_frames: f64,
        voices: usize,
        batch_capacity: usize,
        filters: Inputs<'_>,
        filter_after_amplitude: bool,
        max_records: usize,
        direct_gain: f64,
        stage_controls: Option<(usize, Vec<String>)>,
    ) -> PyResult<usize> {
        let cursor = traversal.start();
        if cursor.rate() != self.rate {
            return Err(PyValueError::new_err("Invalid live sample source"));
        }
        let signal = SampleSignal::File(FileSignal {
            buffer: traversal.buffer.clone(),
            initial_cursor: Box::new(cursor),
            end_hold_release_time_constant_seconds: traversal
                .end_hold_release_time_constant_seconds,
            repeat_span_frames: traversal.repeat_span_frames,
            cursors: Vec::new(),
        });
        self.add_sampler_slot(
            signal,
            routes,
            envelope,
            minimum_hold_frames,
            voices,
            batch_capacity,
            filters,
            filter_after_amplitude,
            max_records,
            direct_gain,
            stage_controls,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (source, reference_hz, routes, envelope, voices, batch_capacity, filters, filter_after_amplitude, *, max_records=10000, direct_gain=1.0, stage_controls=None, wavetable=None, scan_target=None, residual=None, grains=None))]
    fn add_generated_sample(
        &mut self,
        source: &str,
        reference_hz: Option<f64>,
        routes: PyReadonlyArray2<'_, f64>,
        envelope: String,
        voices: usize,
        batch_capacity: usize,
        filters: Inputs<'_>,
        filter_after_amplitude: bool,
        max_records: usize,
        direct_gain: f64,
        stage_controls: Option<(usize, Vec<String>)>,
        wavetable: Option<&band_limited::Wavetable>,
        scan_target: Option<usize>,
        residual: Option<(PyReadonlyArray1<'_, f64>, u64)>,
        grains: Option<(PyReadonlyArray1<'_, f64>, u32, usize, usize)>,
    ) -> PyResult<usize> {
        let source = serde_json::from_str(source)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let oscillator =
            |phase_cycles: f64, waveform: Option<BandLimitedWaveform>, layout: OscillatorLayout| {
                let reference_hz = reference_hz
                    .filter(|value| value.is_finite() && *value > 0.0)
                    .ok_or_else(|| {
                        PyValueError::new_err(if waveform.is_some() {
                            "Invalid live band-limited reference pitch"
                        } else {
                            "Invalid live sine reference pitch"
                        })
                    })?;
                Ok::<_, PyErr>(SampleSignal::Oscillator {
                    reference_hz,
                    initial_phase: (phase_cycles * self.rate).rem_euclid(self.rate),
                    bank: waveform.map(band_limited::Bank::prepare),
                    phases: Vec::new(),
                    layout,
                })
            };
        let signal = match source {
            GeneratedSource::Wavetable {
                cycles,
                phase_cycles,
                scan,
            } => {
                let bank = wavetable
                    .filter(|b| b.cycles == cycles.len())
                    .ok_or_else(|| PyValueError::new_err("Missing or incompatible cycle bank"))?;
                oscillator(
                    phase_cycles,
                    None,
                    OscillatorLayout::Wavetable {
                        bank: bank.clone(),
                        scan,
                        target: scan_target,
                    },
                )?
            }
            GeneratedSource::Partials {
                frame_rate_hz,
                partials,
                residual_slice,
            } => {
                let noise = match (residual_slice, residual) {
                    (None, None) => None,
                    (Some(_), Some((values, rate)))
                        if rate > 0
                            && !values.is_empty()
                            && values.as_array().iter().all(|v| v.is_finite()) =>
                    {
                        Some((values.as_array().iter().copied().collect(), rate as f64))
                    }
                    _ => return Err(PyValueError::new_err("Invalid partial residual")),
                };
                oscillator(
                    0.0,
                    None,
                    OscillatorLayout::Partials {
                        tracks: partials.into(),
                        clock: frame_rate_hz as f64,
                        residual: noise,
                    },
                )?
            }
            GeneratedSource::Granular { .. } => {
                let (samples, native, start, limit) =
                    grains.ok_or_else(|| PyValueError::new_err("Missing granular recording"))?;
                SampleSignal::Granular(crate::granular::Slot::prepare(
                    samples.as_slice()?,
                    native as f64 / self.rate,
                    start,
                    limit,
                    voices,
                )?)
            }
            GeneratedSource::Sine { phase_cycles } => {
                oscillator(phase_cycles, None, OscillatorLayout::Single)?
            }
            GeneratedSource::BandLimited {
                waveform,
                phase_cycles,
            } => oscillator(phase_cycles, Some(waveform), OscillatorLayout::Single)?,
            GeneratedSource::Silence {} => SampleSignal::Silence,
            GeneratedSource::OscillatorPair {
                phase_cycles,
                waveform,
                mode,
                modulator_detune_cents,
                depth,
                stereo,
            } => oscillator(
                phase_cycles,
                multi_oscillator_waveform(waveform),
                OscillatorLayout::Pair {
                    mode,
                    frequency_ratio: (modulator_detune_cents / 1200.0).exp2(),
                    depth,
                    stereo,
                },
            )?,
            GeneratedSource::Unison {
                phase_cycles,
                waveform,
                voices,
            } => oscillator(
                phase_cycles,
                multi_oscillator_waveform(waveform),
                OscillatorLayout::Unison(
                    voices
                        .into_iter()
                        .map(|voice| UnisonComponent {
                            frequency_ratio: (voice.detune_cents / 1200.0).exp2(),
                            gains: [voice.left_gain, voice.right_gain],
                        })
                        .collect(),
                ),
            )?,
            GeneratedSource::Noise {
                distribution,
                peak,
                stereo,
            } => SampleSignal::Noise {
                distribution,
                peak,
                stereo,
                keys: Vec::new(),
            },
        };
        self.add_sampler_slot(
            signal,
            routes,
            envelope,
            0.0,
            voices,
            batch_capacity,
            filters,
            filter_after_amplitude,
            max_records,
            direct_gain,
            stage_controls,
        )
    }

    fn submit(&mut self, source: usize, actions: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let Some(source) = self.sources.get_mut(source) else {
            return Err(PyValueError::new_err("Unknown live runtime source"));
        };
        source.actions.validate(&actions, self.failed, "source")?;
        source.actions.publish(&actions);
        Ok(())
    }

    #[pyo3(signature = (sources, effects, instruments=None))]
    fn submit_block(
        &mut self,
        sources: std::collections::BTreeMap<usize, PyReadonlyArray2<'_, f64>>,
        effects: Option<PyReadonlyArray2<'_, f64>>,
        instruments: Option<std::collections::BTreeMap<usize, PyReadonlyArray2<'_, f64>>>,
    ) -> PyResult<()> {
        for (&index, rows) in &sources {
            let source = self
                .sources
                .get(index)
                .ok_or_else(|| PyValueError::new_err("Unknown live runtime source"))?;
            source.actions.validate(rows, self.failed, "source")?;
        }
        let instruments = instruments.unwrap_or_default();
        for (&index, rows) in &instruments {
            let insert = self
                .inserts
                .get(index)
                .ok_or_else(|| PyValueError::new_err("Unknown instrument effect"))?;
            insert.graph.actions.validate(rows, self.failed, "effect")?;
        }
        if let Some(rows) = effects {
            self.submit_effects(rows)?;
        }
        for (index, rows) in instruments {
            self.inserts[index].graph.actions.publish(&rows);
        }
        // The single owner holds exclusive access through validation and publication.
        for (index, rows) in sources {
            let source = &mut self.sources[index];
            source.actions.publish(&rows);
        }
        Ok(())
    }

    fn modular_faults(&self, source: usize) -> PyResult<Vec<(usize, &str)>> {
        match self.sources.get(source).map(|s| &s.runtime) {
            Some(SourceRuntime::Generated(runtime)) => Ok(runtime.modular_faults()),
            _ => Err(PyValueError::new_err("Expected generated live source")),
        }
    }

    fn active_slots(&self, source: usize) -> PyResult<Vec<bool>> {
        self.sources
            .get(source)
            .map(|v| v.runtime.active_slots())
            .ok_or_else(|| PyValueError::new_err("Unknown live runtime source"))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (source, controls, smoothing, parameters, maps, context_capacity, crossfades, filters, equalizer=None, *, spatial=None, spatial_pair_start=0, oscillator_pair=None, modal_bank=None, lfo_parameter_count=0, named_stage_controls=0, callback_controls=None))]
    fn set_sample_controls(
        &mut self,
        source: usize,
        controls: PyReadonlyArray2<'_, f64>,
        smoothing: Vec<(u64, u64)>,
        parameters: Vec<f64>,
        maps: Vec<(usize, Vec<(f64, f64)>)>,
        context_capacity: usize,
        crossfades: Vec<(bool, bool)>,
        filters: Vec<(usize, usize, usize, bool, f64, f64)>,
        equalizer: Option<Vec<SampleEqualizerInput>>,
        spatial: Option<(&str, Vec<(usize, usize)>)>,
        spatial_pair_start: usize,
        oscillator_pair: Option<(usize, usize)>,
        modal_bank: Option<(&str, usize)>,
        lfo_parameter_count: usize,
        named_stage_controls: usize,
        callback_controls: Option<Vec<CallbackControlInput>>,
    ) -> PyResult<()> {
        let Some(Source {
            runtime: SourceRuntime::Sample(runtime),
            ..
        }) = self.sources.get_mut(source)
        else {
            return Err(PyValueError::new_err("Invalid live sample source"));
        };
        let eq = equalizer.unwrap_or_default();
        let granular = match &runtime.signal {
            SampleSignal::Granular(slot) => Some(slot.start),
            _ => None,
        };
        let scan = match &runtime.signal {
            SampleSignal::Oscillator {
                layout: OscillatorLayout::Wavetable { target, .. },
                ..
            } => *target,
            _ => None,
        };
        if self.frame != 0
            || scan.is_some_and(|i| i < 4 || i >= parameters.len() / 3)
            || granular.is_some_and(|i| i < 4 || i > (parameters.len() / 3).saturating_sub(4))
            || (spatial.is_none() && spatial_pair_start != 0)
            || parameters.len() % 3 != 0
            || (parameters.len() / 3).checked_sub(
                4 + 2 * filters.len()
                    + 3 * eq.len()
                    + spatial.as_ref().map_or(0, |(_, indices)| 2 * indices.len())
                    + 2 * usize::from(oscillator_pair.is_some())
                    + usize::from(scan.is_some())
                    + 4 * usize::from(granular.is_some())
                    + 3 * usize::from(modal_bank.is_some())
                    + crossfades.len(),
            ) != Some(lfo_parameter_count)
            || parameters.iter().any(|v| !v.is_finite())
            || parameters
                .chunks_exact(3)
                .any(|p| p[0] < p[1] || p[0] > p[2])
        {
            return Err(PyValueError::new_err(
                "Invalid live sample parameters or state",
            ));
        }
        let modal = if let Some((document, start)) = modal_bank {
            if start < 4 || start > parameters.len() / 3 - 3 {
                return Err(PyValueError::new_err("Invalid modal parameter positions"));
            }
            Some(crate::modal::Bank::prepare(
                document,
                runtime.routes.nrows(),
                runtime.rate,
            )?)
        } else {
            None
        };
        if oscillator_pair.is_some_and(|(detune, depth)| {
            detune == depth
                || detune >= parameters.len() / 3
                || depth >= parameters.len() / 3
                || !matches!(
                    &runtime.signal,
                    SampleSignal::Oscillator {
                        layout: OscillatorLayout::Pair { .. },
                        ..
                    }
                )
        }) {
            return Err(PyValueError::new_err(
                "Invalid live oscillator pair targets",
            ));
        }
        let spatial = spatial
            .map(|(law, indices)| {
                let parameter_count = parameters.len() / 3;
                let mut unique = std::collections::BTreeSet::new();
                let axes = match (runtime.routes.nrows(), indices.as_slice()) {
                    (1 | 2, [pan]) => SampleSpatialAxes::Pan(*pan),
                    (2, [balance, width, position]) => {
                        SampleSpatialAxes::Stereo([*balance, *width, *position])
                    }
                    _ => return Err(PyValueError::new_err("Invalid live sample spatial axes")),
                };
                let canonical_routes =
                    runtime
                        .routes
                        .rows()
                        .into_iter()
                        .enumerate()
                        .all(|(source, row)| {
                            row.iter().enumerate().all(|(i, value)| {
                                let channel = i.checked_sub(spatial_pair_start);
                                let active = if runtime.routes.nrows() == 1 {
                                    matches!(channel, Some(0 | 1))
                                } else {
                                    channel == Some(source)
                                };
                                *value == if active { 1.0 } else { 0.0 }
                            })
                        });
                if !canonical_routes
                    || !self.channels.is_multiple_of(2)
                    || !spatial_pair_start.is_multiple_of(2)
                    || self.channels.saturating_sub(spatial_pair_start) < 2
                    || indices.iter().any(|&(common, slot)| {
                        common >= parameter_count
                            || slot >= parameter_count
                            || !unique.insert(common)
                            || !unique.insert(slot)
                    })
                {
                    return Err(PyValueError::new_err("Invalid live sample spatial targets"));
                }
                Ok(SampleSpatial {
                    law: crate::performance::parse_pan_law(law)?,
                    axes,
                    pair_start: spatial_pair_start,
                })
            })
            .transpose()?;
        let equalizer_routes = eq
            .into_iter()
            .map(|(band, f, g, w, json)| {
                let targets = [f, g, w];
                if band >= runtime.filters[0].equalizer_stages()
                    || targets.iter().any(|i| *i >= parameters.len() / 3)
                {
                    return Err(PyValueError::new_err("Invalid live sample EQ routes"));
                }
                let definition = serde_json::from_str(&json)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                Ok(SampleEqualizer {
                    band,
                    targets,
                    definition,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let (definitions, states) = control_definitions(controls, &smoothing)?;
        if filters
            .iter()
            .any(|&(cutoff, q, stages, _, minimum, maximum)| {
                cutoff >= parameters.len() / 3
                    || q >= parameters.len() / 3
                    || stages == 0
                    || !minimum.is_finite()
                    || !maximum.is_finite()
                    || minimum <= 0.0
                    || minimum >= maximum
                    || maximum >= self.rate / 2.0
            })
            || (!filters.is_empty()
                && filters
                    .iter()
                    .try_fold(0usize, |total, f| total.checked_add(f.2))
                    != Some(runtime.filters[0].resonant_stages()))
        {
            return Err(PyValueError::new_err("Invalid live sample filter routes"));
        }
        let (first_stage, stages) = runtime
            .amplitude
            .stage_controls()
            .unwrap_or((maps.len(), 0));
        if first_stage != maps.len()
            || first_stage
                .checked_add(stages)
                .and_then(|n| n.checked_add(named_stage_controls))
                != Some(definitions.len())
            || definitions[first_stage..]
                .iter()
                .zip(&smoothing[first_stage..])
                .any(|(control, (n, _))| {
                    control.scope != 1
                        || control.minimum != 0.0
                        || control.maximum != 1.0
                        || *n != 0
                })
            || definitions
                .iter()
                .any(|d| d.parameter >= parameters.len() / 3)
        {
            return Err(PyValueError::new_err("Invalid live sample control routes"));
        }
        let maps = maps
            .into_iter()
            .map(|(kind, points)| route_map(kind, points))
            .collect::<PyResult<Vec<_>>>()?;
        if runtime.generators.is_some() {
            return Err(PyValueError::new_err(
                "Sample controls must be configured before generators",
            ));
        }
        runtime.parameter_partials = vec![0.0; definitions.len()];
        runtime.controls =
            ControlBank::new(definitions, states, runtime.active.len(), context_capacity);
        runtime.controls.prepare_callback_depths(
            callback_controls.unwrap_or_default(),
            self.maximum_block_frames,
            self.rate as f32,
        )?;
        if runtime.amplitude.uses_callback() {
            runtime.controls.enable_envelope_callbacks();
        }
        runtime.route_maps[0] = maps;
        runtime.route_plan = RoutePlan::prepare(
            parameters.len() / 3,
            None,
            &runtime.route_maps,
            &runtime.controls,
            None,
        )?;
        runtime.parameters = parameters;
        runtime.spatial = spatial;
        runtime.oscillator_pair = oscillator_pair;
        runtime.modal_start = modal_bank.map(|(_, start)| start);
        runtime.modal_banks = modal.map_or_else(Vec::new, |bank| vec![bank; runtime.active.len()]);
        runtime.crossfades = crossfades;
        runtime.equalizer_routes = equalizer_routes;
        runtime.filter_routes = filters
            .into_iter()
            .map(
                |(cutoff, q, stages, clamp, minimum, maximum)| SampleFilter {
                    cutoff,
                    q,
                    stages,
                    boundary: if clamp {
                        FilterBoundary::Clamp
                    } else {
                        FilterBoundary::Error
                    },
                    minimum,
                    maximum,
                },
            )
            .collect();
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (source, generators, maps, lfo_parameters=None, route_depth_parameters=None, *, route_order=None))]
    fn set_sample_generators(
        &mut self,
        source: usize,
        generators: &GeneratorBank,
        maps: Vec<Vec<(usize, Vec<(f64, f64)>)>>,
        lfo_parameters: Option<Vec<(usize, Option<usize>, Option<usize>)>>,
        route_depth_parameters: Option<Vec<(usize, usize, usize)>>,
        route_order: Option<Vec<(usize, usize)>>,
    ) -> PyResult<()> {
        let Some(Source {
            runtime: SourceRuntime::Sample(runtime),
            ..
        }) = self.sources.get_mut(source)
        else {
            return Err(PyValueError::new_err("Invalid live sample source"));
        };
        if self.frame != 0
            || generators.rate != self.rate
            || generators.patch_states.len() != runtime.active.len()
            || generators.parameter_count != runtime.parameters.len() / 3
            || maps.len() != 4
        {
            return Err(PyValueError::new_err(
                "Invalid live sample generator layout or state",
            ));
        }
        let maps = maps
            .into_iter()
            .enumerate()
            .map(|(kind, maps)| generators.prepare_route_maps(kind + 1, maps))
            .collect::<PyResult<Vec<_>>>()?;
        let route_depth_parameters = route_depth_parameters.unwrap_or_default();
        if !generators.capture_indices_valid(
            runtime.route_maps[0].len()..runtime.controls.control_definitions.len(),
        ) {
            return Err(PyValueError::new_err(
                "Invalid live modulation envelope controls",
            ));
        }
        for &(_, _, parameter) in &route_depth_parameters {
            if parameter >= generators.parameter_count
                || runtime.parameters[3 * parameter + 1] < -1.0
                || runtime.parameters[3 * parameter + 2] > 1.0
            {
                return Err(PyValueError::new_err("Invalid live sample route depth"));
            }
        }
        let mut generators = generators.clone();
        generators.prepare_audio_lfos(lfo_parameters.unwrap_or_default())?;
        generators.prepare_patch(0)?;
        let mut route_maps = vec![runtime.route_maps[0].clone()];
        route_maps.extend(maps);
        let mut route_plan = RoutePlan::prepare(
            runtime.parameters.len() / 3,
            route_order.as_deref(),
            &route_maps,
            &runtime.controls,
            Some(&generators),
        )?;
        if route_depth_parameters
            .iter()
            .any(|&(_, _, parameter)| route_plan.has_generators(parameter))
        {
            return Err(PyValueError::new_err(
                "Live sample route depth requires control sources",
            ));
        }
        route_plan.set_depths(&route_depth_parameters)?;
        runtime
            .parameter_partials
            .resize(route_maps.iter().map(Vec::len).sum(), 0.0);
        runtime.route_maps = route_maps;
        runtime.route_plan = route_plan;
        runtime.route_depth_scales = if route_depth_parameters.is_empty() {
            Vec::new()
        } else {
            vec![1.0; runtime.parameters.len() / 3]
        };
        runtime.route_depth_parameters = route_depth_parameters;
        if generators.uses_envelope_callback() {
            runtime.controls.enable_envelope_callbacks();
        }
        runtime.generators = Some(generators);
        Ok(())
    }

    fn active_contexts(&self, source: usize) -> PyResult<Vec<bool>> {
        let Some(source) = self.sources.get(source) else {
            return Err(PyValueError::new_err("Unknown live runtime source"));
        };
        source.runtime.active_contexts()
    }

    #[pyo3(signature = (output, inputs=None))]
    fn process_into(
        &mut self,
        py: Python<'_>,
        output: &Bound<'_, PyAny>,
        inputs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        #[cfg(feature = "allocation-audit")]
        let call_audit = crate::heap_audit::Scope::native_call();
        let result = (|| -> PyResult<()> {
            let mut output = output.extract::<PyReadwriteArray2<'_, f64>>()?;
            let inputs = inputs.map(|v| v.cast::<PySequence>()).transpose()?;
            if !output.is_c_contiguous()
                || output.shape()[0] == 0
                || output.shape()[0] > self.maximum_block_frames
                || output.shape()[1] != self.output_scratch.ncols()
            {
                return Err(PyValueError::new_err("Invalid live runtime output"));
            }
            let frames = output.shape()[0];
            let expected = self.effects.as_ref().map_or(0, |effects| {
                effects
                    .input_routes
                    .iter()
                    .filter(|route| *route == &[-2])
                    .count()
            });
            if inputs.map_or(Ok(0), |v| v.len())? != expected {
                return Err(PyValueError::new_err(
                    "Live host inputs do not match the prepared graph",
                ));
            }
            if let Some(effects) = &mut self.effects {
                let mut host = 0;
                for (input, route) in effects.input_routes.iter().enumerate() {
                    if route == &[-2] {
                        let array = inputs.unwrap().get_item(host)?;
                        let array = array.extract::<PyReadonlyArray2<'_, f64>>()?;
                        let values = array.as_array();
                        if values.shape() != [frames, effects.widths[input]]
                            || values.iter().any(|value| !value.is_finite())
                        {
                            return Err(PyValueError::new_err("Invalid live host input"));
                        }
                        // Only scratch changes here; validation errors leave actions
                        // queued and all persistent DSP state unadvanced.
                        for ((frame, channel), value) in values.indexed_iter() {
                            effects.inputs[[input, frame, channel]] = *value;
                        }
                        host += 1;
                    } else {
                        for frame in 0..frames {
                            for channel in 0..effects.widths[input] {
                                effects.inputs[[input, frame, channel]] = 0.0;
                            }
                        }
                    }
                }
            }
            let result = py.detach(|| {
                #[cfg(feature = "allocation-audit")]
                let audit = crate::heap_audit::Scope::new();
                let result = self.process(frames);
                #[cfg(feature = "allocation-audit")]
                audit.finish(result.is_ok());
                result
            });
            if let Err(error) = result {
                output.as_array_mut().fill(0.0);
                self.failed = true;
                // Construct the Python exception only after native processing and its audit end.
                return Err(error.into());
            }
            for (target, value) in output
                .as_array_mut()
                .iter_mut()
                .zip(self.output_scratch.iter())
            {
                *target = *value;
            }
            Ok(())
        })();
        #[cfg(feature = "allocation-audit")]
        call_audit.finish(result.is_ok());
        result
    }

    fn snapshot(&self) -> PyResult<LiveRuntimeSnapshot> {
        if self.sources.iter().any(|v| !v.actions.rows().is_empty())
            || self
                .inserts
                .iter()
                .any(|v| !v.graph.actions.rows().is_empty())
            || self
                .effects
                .as_ref()
                .is_some_and(|v| !v.actions.rows().is_empty())
        {
            return Err(PyValueError::new_err(
                "Cannot snapshot a live runtime with queued actions",
            ));
        }
        Ok(LiveRuntimeSnapshot {
            sources: self.sources.iter().map(|v| v.runtime.snapshot()).collect(),
            effects: self.effects.as_ref().map(EffectRuntime::snapshot),
            inserts: self
                .inserts
                .iter()
                .map(|v| InsertSnapshot {
                    definition: v.definition.clone(),
                    graph: v.graph.snapshot(),
                    alignment: v.alignment.clone(),
                })
                .collect(),
            alignment: self.alignment.clone(),
            sampler_buses: self
                .sampler_buses
                .iter()
                .map(|bus| (bus.definition.clone(), bus.runtime.snapshot()))
                .collect(),
            frame: self.frame,
            failed: self.failed,
        })
    }

    fn validate_snapshot(&self, snapshot: &LiveRuntimeSnapshot) -> PyResult<()> {
        if snapshot.failed {
            return Err(PyValueError::new_err(
                "Cannot restore a failed live snapshot",
            ));
        }
        if snapshot.sources.len() != self.sources.len() {
            return Err(PyValueError::new_err(
                "Snapshot belongs to a different live runtime",
            ));
        }
        if snapshot.effects.is_some() != self.effects.is_some() {
            return Err(PyValueError::new_err(
                "Snapshot belongs to a different live effect graph",
            ));
        }
        for (source, state) in self.sources.iter().zip(&snapshot.sources) {
            source.runtime.validate_snapshot(state)?;
        }
        if let (Some(effects), Some(state)) = (&self.effects, &snapshot.effects) {
            effects.validate_snapshot(state)?;
        }
        if self.inserts.len() != snapshot.inserts.len()
            || self
                .alignment
                .iter()
                .map(|v| v.dim())
                .ne(snapshot.alignment.iter().map(|v| v.dim()))
        {
            return Err(PyValueError::new_err("Different instrument effect routing"));
        }
        for (insert, state) in self.inserts.iter().zip(&snapshot.inserts) {
            if insert.definition != state.definition
                || insert.alignment.dim() != state.alignment.dim()
            {
                return Err(PyValueError::new_err(
                    "Different instrument effect attachment",
                ));
            }
            insert.graph.validate_snapshot(&state.graph)?;
        }
        if self.sampler_buses.len() != snapshot.sampler_buses.len() {
            return Err(PyValueError::new_err(
                "Snapshot belongs to different live sampler effect buses",
            ));
        }
        for (bus, (definition, state)) in self.sampler_buses.iter().zip(&snapshot.sampler_buses) {
            if &bus.definition != definition {
                return Err(PyValueError::new_err(
                    "Snapshot belongs to different live sampler effect buses",
                ));
            }
            bus.runtime.validate_snapshot(state)?;
        }
        Ok(())
    }

    fn restore(&mut self, snapshot: &LiveRuntimeSnapshot) -> PyResult<()> {
        self.validate_snapshot(snapshot)?;
        self.alignment.clone_from(&snapshot.alignment);
        for (insert, state) in self.inserts.iter_mut().zip(&snapshot.inserts) {
            insert.graph.restore(&state.graph)?;
            insert.graph.actions.clear();
            insert.alignment.assign(&state.alignment);
        }
        for (source, state) in self.sources.iter_mut().zip(&snapshot.sources) {
            source.runtime.restore(state)?;
            source.actions.clear();
        }
        if let (Some(effects), Some(state)) = (&mut self.effects, &snapshot.effects) {
            effects.restore(state)?;
            effects.actions.clear();
        }
        for (bus, (_, state)) in self.sampler_buses.iter_mut().zip(&snapshot.sampler_buses) {
            bus.runtime.restore(state)?;
        }
        self.frame = snapshot.frame;
        self.failed = false;
        Ok(())
    }

    fn failed(&self) -> bool {
        self.failed
    }

    #[getter]
    fn effects_drained(&self) -> bool {
        self.effects.as_ref().is_some_and(|effects| effects.stopped)
    }
}

impl LiveRuntime {
    #[allow(clippy::too_many_arguments)]
    fn add_sampler_slot(
        &mut self,
        mut signal: SampleSignal,
        routes: PyReadonlyArray2<'_, f64>,
        envelope: String,
        minimum_hold_frames: f64,
        voices: usize,
        batch_capacity: usize,
        filters: Inputs<'_>,
        filter_after_amplitude: bool,
        max_records: usize,
        direct_gain: f64,
        stage_controls: Option<(usize, Vec<String>)>,
    ) -> PyResult<usize> {
        let source_channels = match &signal {
            SampleSignal::File(file) => file.buffer.audio.ncols(),
            SampleSignal::Noise { stereo, .. } => 1 + usize::from(*stereo),
            SampleSignal::Oscillator {
                layout: OscillatorLayout::Unison(_) | OscillatorLayout::Pair { stereo: true, .. },
                ..
            } => 2,
            _ => 1,
        };
        if self.frame != 0
            || voices == 0
            || batch_capacity == 0
            || routes.shape() != [source_channels, self.channels]
            || routes.as_array().iter().any(|v| !v.is_finite())
            || !minimum_hold_frames.is_finite()
            || minimum_hold_frames < 0.0
            || !direct_gain.is_finite()
            || direct_gain < 0.0
        {
            return Err(PyValueError::new_err("Invalid live sample source"));
        }
        if let SampleSignal::File(file) = &mut signal {
            if file.end_hold_release_time_constant_seconds.is_none() {
                file.initial_cursor.settle(0);
            }
            if file.initial_cursor.state().exhausted.is_some() {
                return Err(PyValueError::new_err("Live sample starts exhausted"));
            }
        }
        let rate = self.rate;
        let filters = FilterBank::new(Some(filters), rate, 1, source_channels)?;
        let amplitude = if let Some((first_control, names)) = stage_controls {
            if names.is_empty()
                || minimum_hold_frames != 0.0
                || rate.fract() != 0.0
                || rate >= i64::MAX as f64
                || matches!(&signal, SampleSignal::File(file) if file.end_hold_release_time_constant_seconds.is_some())
            {
                return Err(PyValueError::new_err(
                    "Invalid live stage-controlled amplitude profile",
                ));
            }
            SampleAmplitude::StageEntry {
                definition: preparation::stage_amplitude(
                    &envelope,
                    rate as i64,
                    max_records,
                    first_control,
                    &names,
                )?,
                voices: vec![None; voices],
                first_control,
                control_count: names.len(),
            }
        } else {
            SampleAmplitude::fixed(
                preparation::amplitudes(vec![envelope], rate, max_records)?.remove(0),
                voices,
            )?
        };
        match &mut signal {
            SampleSignal::File(file) => file.cursors.resize(voices, *file.initial_cursor),
            SampleSignal::Oscillator {
                initial_phase,
                phases,
                layout,
                ..
            } => {
                let count = voices
                    .checked_mul(layout.count())
                    .ok_or_else(|| PyValueError::new_err("Live oscillator count overflow"))?;
                phases.resize(count, (*initial_phase, 0.0));
            }
            SampleSignal::Silence | SampleSignal::Granular(_) => {}
            SampleSignal::Noise { keys, .. } => keys.resize(voices, 0),
        }
        let runtime = SampleRuntime {
            direct_gain,
            controls: ControlBank::new(Vec::new(), Vec::new(), voices, 0),
            route_maps: vec![Vec::new(); 5],
            route_plan: RoutePlan::default(),
            generators: None,
            route_depth_parameters: Vec::new(),
            route_depth_scales: Vec::new(),
            generator_active: vec![false; voices],
            crossfades: Vec::new(),
            filter_routes: Vec::new(),
            equalizer_routes: Vec::new(),
            parameters: vec![
                1.0, 0.0, 1e300, 0.0, -120000.0, 120000.0, 1.0, 0.0, 1e300, 0.0, -120000.0,
                120000.0,
            ],
            parameter_partials: Vec::new(),
            filters: vec![filters; voices],
            filter_after_amplitude,
            signal,
            rate,
            routes: routes.as_array().to_owned(),
            spatial: None,
            oscillator_pair: None,
            modal_start: None,
            modal_banks: Vec::new(),
            ringing: vec![false; voices],
            amplitude,
            minimum_hold_frames,
            steps: vec![1.0; voices],
            gains: vec![0.0; voices],
            active: vec![false; voices],
            ages: vec![0; voices],
            delays: vec![0; voices],
            release_frames: vec![None; voices],
            fade_starts: vec![None; voices],
            fade_frames: vec![1.0; voices],
            fade_gains: vec![1.0; voices],
            source_values: vec![0.0; source_channels],
            frame: 0,
        };
        self.sources.push(Source {
            runtime: SourceRuntime::Sample(Box::new(runtime)),
            actions: ActionBuffer::new(self.action_capacity, batch_capacity)?,
            sends: Vec::new(),
        });
        Ok(self.sources.len() - 1)
    }

    fn process(&mut self, frames: usize) -> NativeResult<()> {
        let output_channels = self.output_scratch.ncols();
        for value in self
            .output_scratch
            .iter_mut()
            .take(frames * output_channels)
        {
            *value = 0.0;
        }
        if self.failed {
            return Ok(());
        }
        for bus in &mut self.sampler_buses {
            bus.runtime.inputs.fill(0.0);
            bus.output.fill(0.0);
        }
        for insert in &mut self.inserts {
            insert.graph.inputs.fill(0.0);
            insert.output.fill(0.0);
        }
        for (index, source) in self.sources.iter_mut().enumerate() {
            let mut scratch = ArrayViewMut2::from_shape(
                (frames, self.channels),
                &mut self
                    .source_scratch
                    .as_slice_mut()
                    .expect("owned callback scratch")[..frames * self.channels],
            )
            .expect("validated callback scratch shape");
            source
                .runtime
                .render_into(scratch.view_mut(), source.actions.rows())?;
            source.actions.clear();
            for &(index, gain) in &source.sends {
                let bus = &mut self.sampler_buses[index];
                let pair = bus.definition.2;
                for frame in 0..frames {
                    for channel in 0..2 {
                        bus.runtime.inputs[[0, frame, channel]] +=
                            scratch[[frame, pair[channel]]] * gain;
                    }
                }
            }
            let gain = match &source.runtime {
                SourceRuntime::Generated(_) => 1.0,
                SourceRuntime::Sample(runtime) => runtime.direct_gain,
            };
            let insert = self
                .inserts
                .iter_mut()
                .find(|v| v.definition.0.contains(&index));
            let attached = insert.is_some();
            if let Some(insert) = insert {
                for ((frame, channel), value) in scratch.indexed_iter() {
                    insert.graph.inputs[[0, frame, channel]] += *value * gain;
                }
            }
            if let Some(effects) = &mut self.effects {
                for (input, route) in effects.input_routes.iter().enumerate() {
                    if (!attached && route == &[-1]) || route.contains(&(index as i64)) {
                        for ((frame, channel), value) in scratch.indexed_iter() {
                            effects.inputs[[input, frame, channel]] += *value * gain;
                        }
                    }
                }
            } else if !attached {
                for (mixed, value) in self.output_scratch.iter_mut().zip(scratch.iter()) {
                    *mixed += *value * gain;
                }
            }
        }
        for (index, bus) in self.sampler_buses.iter_mut().enumerate() {
            if bus.runtime.inputs.iter().any(|value| !value.is_finite()) {
                return Err(NativeError::Message("Non-finite live sampler effect input"));
            }
            bus.runtime.process(&mut bus.output, frames, self.frame)?;
            if bus
                .output
                .iter()
                .take(frames * 2)
                .any(|value| !value.is_finite())
            {
                return Err(NativeError::Message(
                    "Non-finite live sampler effect output",
                ));
            }
            let mut insert = self
                .inserts
                .iter_mut()
                .find(|v| v.definition.1.contains(&index));
            for &(source, target, gain) in &bus.definition.4 {
                if let Some(insert) = &mut insert {
                    for frame in 0..frames {
                        insert.graph.inputs[[0, frame, target]] +=
                            bus.output[[frame, source]] * gain;
                    }
                } else if let Some(effects) = &mut self.effects {
                    for (input, route) in effects.input_routes.iter().enumerate() {
                        if route == &[-1] {
                            for frame in 0..frames {
                                effects.inputs[[input, frame, target]] +=
                                    bus.output[[frame, source]] * gain;
                            }
                        }
                    }
                } else {
                    for frame in 0..frames {
                        self.output_scratch[[frame, target]] += bus.output[[frame, source]] * gain;
                    }
                }
            }
        }
        // Align the direct mix, dry taps and host streams before adding wet audio.
        for (i, history) in self.alignment.iter_mut().enumerate() {
            let block = match &mut self.effects {
                Some(graph) => graph.inputs.index_axis_mut(numpy::ndarray::Axis(0), i),
                None => self.output_scratch.view_mut(),
            };
            align(history, self.frame, frames, block);
        }
        for (index, insert) in self.inserts.iter_mut().enumerate() {
            let stop = insert
                .graph
                .actions
                .rows()
                .chunks_exact(6)
                .find(|a| a[1] == 3.0)
                .map(|a| a[0] as usize);
            insert
                .graph
                .process(&mut insert.output, frames, self.frame)?;
            align(
                &mut insert.alignment,
                self.frame,
                frames,
                insert.output.view_mut(),
            );
            if let Some(stop) = stop {
                insert.alignment.fill(0.0);
                for v in insert.output.iter_mut().skip(stop * self.channels) {
                    *v = 0.0;
                }
            }
            if insert
                .output
                .iter()
                .take(frames * self.channels)
                .any(|v| !v.is_finite())
            {
                return Err(NativeError::Message("Non-finite instrument effect output"));
            }
            if let Some(graph) = &mut self.effects {
                for (i, route) in graph.input_routes.iter().enumerate() {
                    if route == &[-1] || route == &[-3 - index as i64] {
                        for frame in 0..frames {
                            for channel in 0..self.channels {
                                graph.inputs[[i, frame, channel]] +=
                                    insert.output[[frame, channel]];
                            }
                        }
                    }
                }
            } else {
                for (out, value) in self
                    .output_scratch
                    .iter_mut()
                    .zip(&insert.output)
                    .take(frames * self.channels)
                {
                    *out += value;
                }
            }
        }
        if let Some(effects) = &mut self.effects {
            effects.process(&mut self.output_scratch, frames, self.frame)?;
        }
        if self
            .output_scratch
            .iter()
            .take(frames * output_channels)
            .any(|v| !v.is_finite())
        {
            return Err(NativeError::Message("Non-finite live runtime output"));
        }
        self.frame = self
            .frame
            .checked_add(frames)
            .ok_or(NativeError::Message("Live runtime frame overflow"))?;
        Ok(())
    }
}

impl SourceRuntime {
    fn active_slots(&self) -> Vec<bool> {
        match self {
            Self::Generated(runtime) => runtime.active_slots(),
            Self::Sample(runtime) => runtime.active.clone(),
        }
    }

    fn active_contexts(&self) -> PyResult<Vec<bool>> {
        match self {
            Self::Generated(runtime) => Ok(runtime.active_contexts()),
            Self::Sample(runtime) => Ok(runtime
                .controls
                .context_kinds
                .iter()
                .map(|k| *k != 0)
                .collect()),
        }
    }

    fn render_into(&mut self, output: ArrayViewMut2<'_, f64>, actions: &[f64]) -> NativeResult<()> {
        match self {
            Self::Generated(runtime) => runtime.render_into(output, 0.0, 1.0, 0.0, actions),
            Self::Sample(runtime) => runtime.render_into(output, actions),
        }
    }

    fn snapshot(&self) -> SourceSnapshot {
        match self {
            Self::Generated(runtime) => SourceSnapshot::Generated(Box::new(runtime.snapshot())),
            Self::Sample(runtime) => SourceSnapshot::Sample(runtime.clone()),
        }
    }

    fn validate_snapshot(&self, snapshot: &SourceSnapshot) -> PyResult<()> {
        match (self, snapshot) {
            (Self::Generated(runtime), SourceSnapshot::Generated(state)) => {
                runtime.validate_snapshot(state)
            }
            (Self::Sample(runtime), SourceSnapshot::Sample(state)) => {
                if runtime.routes != state.routes
                    || runtime.direct_gain != state.direct_gain
                    || runtime.spatial != state.spatial
                    || runtime.oscillator_pair != state.oscillator_pair
                    || runtime.modal_start != state.modal_start
                    || runtime
                        .modal_banks
                        .iter()
                        .zip(&state.modal_banks)
                        .any(|(a, b)| !a.same_definition(b))
                    || runtime.rate != state.rate
                    || runtime.active.len() != state.active.len()
                    || !runtime.signal.same_definition(&state.signal)
                    || runtime.controls.control_definitions != state.controls.control_definitions
                    || runtime.controls.context_kinds.len() != state.controls.context_kinds.len()
                    || !runtime.controls.same_callback_depths(&state.controls)
                    || runtime.route_maps != state.route_maps
                    || runtime.route_depth_parameters != state.route_depth_parameters
                    || runtime.route_plan != state.route_plan
                    || match (&runtime.generators, &state.generators) {
                        (Some(a), Some(b)) => !a.same_definition(b),
                        (None, None) => false,
                        _ => true,
                    }
                    || runtime.crossfades != state.crossfades
                    || runtime.filter_routes != state.filter_routes
                    || runtime.equalizer_routes != state.equalizer_routes
                    || runtime.parameters != state.parameters
                    || runtime.filter_after_amplitude != state.filter_after_amplitude
                    || !runtime
                        .filters
                        .iter()
                        .zip(&state.filters)
                        .all(|(a, b)| a.same_definition(b))
                    || !runtime.amplitude.same_definition(&state.amplitude)
                    || runtime.minimum_hold_frames != state.minimum_hold_frames
                {
                    return Err(PyValueError::new_err(
                        "Snapshot belongs to a different live sample source",
                    ));
                }
                Ok(())
            }
            _ => Err(PyValueError::new_err(
                "Snapshot belongs to a different live source kind",
            )),
        }
    }

    fn restore(&mut self, snapshot: &SourceSnapshot) -> PyResult<()> {
        self.validate_snapshot(snapshot)?;
        match (self, snapshot) {
            (Self::Generated(runtime), SourceSnapshot::Generated(state)) => runtime.restore(state),
            (Self::Sample(runtime), SourceSnapshot::Sample(state)) => {
                runtime.clone_from(state);
                Ok(())
            }
            _ => unreachable!("validated source kind"),
        }
    }
}

impl SampleRuntime {
    fn start_generators(&mut self, voice: usize, frame: usize) -> NativeResult<()> {
        if !self.generator_active[voice] {
            if let Some(generators) = &mut self.generators {
                generators.start_patch(voice, frame)?;
                for lfo in generators.audio_lfos.iter_mut().flatten() {
                    lfo.reset(voice);
                }
            }
            self.generator_active[voice] = true;
        }
        Ok(())
    }

    fn parameter(&mut self, voice: usize, parameter: usize, frame: usize) -> NativeResult<f64> {
        let domain = &self.parameters[parameter * 3..parameter * 3 + 3];
        let value = self.route_plan.evaluate(
            parameter,
            domain[0],
            voice,
            frame,
            &self.controls,
            self.generators.as_ref(),
            &self.route_depth_scales,
            &self.route_maps,
            &mut self.parameter_partials,
        )?;
        if value < domain[1] || value > domain[2] {
            return Err(NativeError::Message(
                "Modulated sample parameter is outside its domain",
            ));
        }
        Ok(value)
    }

    fn observe_route_depths(&mut self, voice: usize, frame: usize) -> NativeResult<()> {
        for index in 0..self.route_depth_parameters.len() {
            let (_, _, parameter) = self.route_depth_parameters[index];
            self.route_depth_scales[parameter] = self.parameter(voice, parameter, frame)?;
        }
        Ok(())
    }

    fn observe_audio_lfos(
        &mut self,
        voice: usize,
        frame: usize,
        offset: usize,
    ) -> NativeResult<()> {
        let Some(generators) = &self.generators else {
            return Ok(());
        };
        for source in 0..generators.audio_lfos.len() {
            let Some(lfo) = &self.generators.as_ref().unwrap().audio_lfos[source] else {
                continue;
            };
            let (rate, depth) = (lfo.rate, lfo.depth);
            let rate = match rate.0 {
                Some(parameter) => {
                    let rate_offset = offset.min(self.ages[voice]);
                    self.controls
                        .set_key_pressure_rate_offset(Some(rate_offset));
                    let value = self.parameter(voice, parameter, frame);
                    self.controls.set_key_pressure_rate_offset(None);
                    value?
                }
                None => rate.1,
            };
            let depth = match depth.0 {
                Some(parameter) => self.parameter(voice, parameter, frame)?,
                None => depth.1,
            };
            self.generators.as_mut().unwrap().audio_lfos[source]
                .as_mut()
                .unwrap()
                .step(voice, rate, depth)?;
        }
        Ok(())
    }

    fn excitation(
        &mut self,
        voice: usize,
        frame: usize,
        source_frame: i64,
        offset: usize,
        callback: CallbackFrame<'_>,
    ) -> NativeResult<Option<f64>> {
        let age = self.ages[voice] as f64;
        let terminal_release = if let SampleSignal::File(file) = &mut self.signal {
            let cursor = &mut file.cursors[voice];
            if let Some(release_frame) = self.release_frames[voice] {
                if age >= release_frame.ceil() && !cursor.state().released {
                    cursor.release();
                }
            }
            cursor.settle(source_frame);
            if cursor.state().exhausted.is_some() {
                return Ok(None);
            }
            if cursor.state().terminal_at == Some(source_frame) {
                Some(
                    file.end_hold_release_time_constant_seconds
                        .expect("held-end cursor has a prepared release time constant"),
                )
            } else {
                None
            }
        } else {
            None
        };
        let (value, complete) = self.amplitude.observe(
            voice,
            SampleTiming {
                frame: source_frame,
                age: self.ages[voice],
                release: self.release_frames[voice],
                terminal_release,
            },
            &self.controls,
            callback,
        )?;
        if terminal_release.is_some() {
            self.release_frames[voice] =
                Some(self.release_frames[voice].map_or(age, |previous| previous.min(age)));
            if let SampleSignal::File(file) = &mut self.signal {
                file.cursors[voice].release();
            }
        }
        if complete {
            return Ok(None);
        }
        if self.modal_start.is_none() {
            self.observe_audio_lfos(voice, frame, offset)?;
            self.observe_route_depths(voice, frame)?;
        }
        let mut level =
            value * self.parameter(voice, 0, frame)? * self.parameter(voice, 2, frame)?;
        for index in 0..self.crossfades.len() {
            let position = self.parameter(
                voice,
                self.parameters.len() / 3 - self.crossfades.len() + index,
                frame,
            )?;
            let (inward, equal_power) = self.crossfades[index];
            level *= weight_at_position(position, inward, equal_power);
        }
        let step = tuned_pitch_ratio(
            self.steps[voice],
            self.parameter(voice, 1, frame)?,
            self.parameter(voice, 3, frame)?,
        )
        .map_err(|_| NativeError::Message("Invalid live sample advance"))?;
        let (detune_ratio, depth_scale) = match self.oscillator_pair {
            Some((detune, depth)) => (
                (self.parameter(voice, detune, frame)? / 1200.0).exp2(),
                self.parameter(voice, depth, frame)?,
            ),
            None => (1.0, 1.0),
        };
        let scan = match &self.signal {
            SampleSignal::Oscillator {
                layout:
                    OscillatorLayout::Wavetable {
                        target: Some(i), ..
                    },
                ..
            } => Some(self.parameter(voice, *i, frame)?),
            _ => None,
        };
        let grain_parameters = if let SampleSignal::Granular(slot) = &self.signal {
            let start = slot.start;
            if start > (self.parameters.len() / 3).saturating_sub(4) || start < 4 {
                return Err(NativeError::Message("Missing granular controls"));
            }
            [
                self.parameter(voice, start, frame)?,
                self.parameter(voice, start + 1, frame)?,
                self.parameter(voice, start + 2, frame)?,
                self.parameter(voice, start + 3, frame)?,
            ]
        } else {
            [0.0; 4]
        };
        let end_gain = match &mut self.signal {
            SampleSignal::Granular(slot) => {
                self.source_values[0] = slot.sample(voice, self.rate, step, grain_parameters)?;
                1.0
            }
            SampleSignal::File(file) => {
                let cursor = &mut file.cursors[voice];
                // Reject unsupported steps without constructing a cursor error on the heap.
                if cursor.state().plays_remaining > 0
                    && file
                        .repeat_span_frames
                        .is_some_and(|span| step / cursor.rate() > span as f64)
                {
                    return Err(NativeError::Message(
                        "One output tick cannot advance farther than the explicit repeat span",
                    ));
                }
                let end_gain = cursor.end_gain(source_frame, step);
                let Some(read) = cursor.read_plan(source_frame) else {
                    return Ok(None);
                };
                for (channel, value) in self.source_values.iter_mut().enumerate() {
                    *value = read.sample(|index| file.buffer.audio[[index as usize, channel]]);
                }
                end_gain
            }
            SampleSignal::Oscillator {
                reference_hz,
                bank,
                phases,
                layout,
                ..
            } => {
                let frequency = step * *reference_hz;
                match layout {
                    OscillatorLayout::Partials {
                        tracks,
                        clock,
                        residual,
                    } => {
                        let age = self.ages[voice] as f64;
                        let at = age * *clock / self.rate;
                        let start = voice * tracks.len();
                        let mut value = 0.0;
                        for (track, state) in
                            tracks.iter().zip(&mut phases[start..start + tracks.len()])
                        {
                            let hz = step * track.frequency_hz;
                            let tone = periodic_sample(None, state, hz, self.rate, false)?;
                            if hz < self.rate * 0.5 {
                                value += tone * track.gain * partial_amplitude(track, at);
                            }
                        }
                        if let Some((samples, rate)) = residual {
                            let position = age * *rate / self.rate;
                            let i = position as usize;
                            if let Some(&left) = samples.get(i) {
                                let right = samples.get(i + 1).copied().unwrap_or(left);
                                value += left + (position - i as f64) * (right - left);
                            }
                        }
                        self.source_values[0] = value;
                    }
                    OscillatorLayout::Wavetable {
                        bank,
                        scan: default,
                        ..
                    } => {
                        if !frequency.is_finite() || frequency <= 0.0 {
                            return Err(NativeError::Message("Invalid wavetable frequency"));
                        }
                        self.source_values[0] = bank.sample(
                            &mut phases[voice],
                            frequency,
                            self.rate,
                            scan.unwrap_or(*default),
                        );
                    }
                    OscillatorLayout::Single => {
                        self.source_values[0] = periodic_sample(
                            *bank,
                            &mut phases[voice],
                            frequency,
                            self.rate,
                            false,
                        )?;
                    }
                    OscillatorLayout::Unison(components) => {
                        let start = voice * components.len();
                        self.source_values.fill(0.0);
                        for (component, state) in components
                            .iter()
                            .zip(&mut phases[start..start + components.len()])
                        {
                            let sample = periodic_sample(
                                *bank,
                                state,
                                frequency * component.frequency_ratio,
                                self.rate,
                                false,
                            )?;
                            for (output, gain) in self.source_values.iter_mut().zip(component.gains)
                            {
                                *output += sample * gain;
                            }
                        }
                    }
                    OscillatorLayout::Pair {
                        mode,
                        frequency_ratio,
                        depth,
                        ..
                    } => {
                        let carrier = voice * 2;
                        let modulator = periodic_sample(
                            *bank,
                            &mut phases[carrier + 1],
                            frequency * *frequency_ratio * detune_ratio,
                            self.rate,
                            false,
                        )? * (*depth * depth_scale);
                        let fm = *mode == OscillatorPairMode::Frequency;
                        let carrier_frequency = if fm {
                            frequency * (1.0 + modulator)
                        } else {
                            frequency
                        };
                        let sample = periodic_sample(
                            *bank,
                            &mut phases[carrier],
                            carrier_frequency,
                            self.rate,
                            fm,
                        )?;
                        self.source_values
                            .fill(if fm { sample } else { sample * modulator });
                    }
                }
                1.0
            }
            SampleSignal::Silence => {
                self.source_values[0] = 0.0;
                1.0
            }
            SampleSignal::Noise {
                distribution,
                peak,
                keys,
                ..
            } => {
                crate::noise::sampler_frame(
                    *distribution,
                    *peak,
                    keys[voice],
                    self.ages[voice] as u64,
                    &mut self.source_values,
                );
                1.0
            }
        };
        let amplitude = level * self.gains[voice];
        if self.filter_after_amplitude {
            for value in &mut self.source_values {
                *value *= amplitude;
            }
        }
        for index in 0..self.equalizer_routes.len() {
            let [f, g, w] = self.equalizer_routes[index].targets;
            let inputs = [
                self.parameter(voice, f, frame)?,
                self.parameter(voice, g, frame)?,
                self.parameter(voice, w, frame)?,
            ];
            let route = &self.equalizer_routes[index];
            self.filters[voice].update_equalizer(route.band, &route.definition, inputs)?;
        }
        if self.filter_routes.is_empty() {
            self.filters[voice].process(0, &mut self.source_values)?;
        } else {
            let mut stage = 0;
            for index in 0..self.filter_routes.len() {
                let route = self.filter_routes[index].clone();
                let cutoff = self.parameter(voice, route.cutoff, frame)?;
                let q = self.parameter(voice, route.q, frame)?;
                if q <= 0.0 {
                    return Err(NativeError::Message("Invalid live sample filter cutoff/Q"));
                }
                let cutoff = route
                    .boundary
                    .resolve(cutoff, route.minimum, route.maximum)
                    .ok_or(NativeError::Message("Invalid live sample filter cutoff/Q"))?;
                for _ in 0..route.stages {
                    self.filters[voice].process_stage(
                        self.frame + offset,
                        stage,
                        cutoff,
                        q,
                        &mut self.source_values,
                    )?;
                    stage += 1;
                }
            }
            self.filters[voice].process_equalizer(
                0,
                self.frame + offset,
                &mut self.source_values,
            )?;
        }
        if let SampleSignal::File(file) = &mut self.signal {
            file.cursors[voice]
                .advance(step, source_frame + 1)
                .map_err(|_| NativeError::Message("Invalid live sample advance"))?;
        }
        Ok(Some(
            end_gain
                * if self.filter_after_amplitude {
                    1.0
                } else {
                    amplitude
                },
        ))
    }

    fn render_into(
        &mut self,
        mut output: ArrayViewMut2<'_, f64>,
        actions: &[f64],
    ) -> NativeResult<()> {
        let frames = output.nrows();
        if output.ncols() != self.routes.ncols()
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
            return Err(NativeError::Message("Invalid live sample block"));
        }
        output.fill(0.0);
        self.controls.start_envelope_callback();
        self.controls.start_callback_depths(frames, actions)?;
        let mut action = 0;
        let channels = output.ncols();
        for offset in 0..frames {
            let frame = self
                .frame
                .checked_add(offset)
                .ok_or(NativeError::Message("Live sample frame overflow"))?;
            if action < actions.len() && actions[action] as usize == offset {
                if let Some(generators) = &mut self.generators {
                    generators.settle_patches(&self.generator_active, frame, false)?;
                }
            }
            while action < actions.len() && actions[action] as usize == offset {
                self.apply_action(&actions[action..action + 6], frame)?;
                action += 6;
            }
            for voice in 0..self.active.len() {
                if self.active[voice] && self.delays[voice] == 0 {
                    self.start_generators(voice, frame)?;
                }
            }
            if let Some(generators) = &mut self.generators {
                generators.settle_patches(&self.generator_active, frame, true)?;
            }
            if let SampleSignal::Granular(slot) = &mut self.signal {
                slot.begin_frame(&self.active, &self.ringing);
            }
            for index in 0..self.active.len() {
                let voice = match &self.signal {
                    SampleSignal::Granular(slot) => slot.order[index],
                    _ => index,
                };
                if !self.active[voice] {
                    continue;
                }
                if self.delays[voice] > 0 {
                    self.delays[voice] -= 1;
                    continue;
                }
                let callback = CallbackFrame {
                    offset: offset as u32,
                    actions,
                };
                if let Some(generators) = &mut self.generators {
                    generators.observe_patch(voice, frame, &self.controls, Some(callback))?;
                }
                let fade = self.fade_starts[voice].map_or(1.0, |start| {
                    self.fade_gains[voice]
                        * (1.0 - (self.ages[voice] - start) as f64 / self.fade_frames[voice])
                            .max(0.0)
                });
                if fade == 0.0 {
                    self.active[voice] = false;
                    continue;
                }
                let source_frame = i64::try_from(frame)
                    .map_err(|_| NativeError::Message("Live sample frame overflow"))?;
                if self.modal_start.is_some() {
                    self.observe_audio_lfos(voice, frame, offset)?;
                    self.observe_route_depths(voice, frame)?;
                }
                let excitation = if self.ringing[voice] {
                    None
                } else {
                    self.excitation(voice, frame, source_frame, offset, callback)?
                };
                let output_gain = if let Some(index) = self.modal_start {
                    if let Some(gain) = excitation {
                        for sample in &mut self.source_values {
                            *sample *= gain;
                        }
                    } else {
                        self.ringing[voice] = true;
                        self.source_values.fill(0.0);
                    }
                    let controls = [
                        self.parameter(voice, index, frame)?,
                        self.parameter(voice, index + 1, frame)?,
                        self.parameter(voice, index + 2, frame)?,
                    ];
                    if self.modal_banks[voice].process(
                        &mut self.source_values,
                        controls,
                        self.ringing[voice],
                    )? {
                        self.active[voice] = false;
                        continue;
                    }
                    fade
                } else if let Some(gain) = excitation {
                    fade * gain
                } else {
                    self.active[voice] = false;
                    continue;
                };
                if let Some(spatial) = self.spatial {
                    let stereo = self.source_values.len() == 2;
                    let mut resolve = |(common, slot), neutral| -> NativeResult<f64> {
                        Ok(self.parameter(voice, common, frame)? - neutral
                            + self.parameter(voice, slot, frame)?)
                    };
                    let invalid = |_| {
                        NativeError::Message("Live sample spatial position is outside its domain")
                    };
                    let mixed = match spatial.axes {
                        SampleSpatialAxes::Pan(axis) => {
                            let [left, right] = pan_gains(resolve(axis, 0.0)?, spatial.law, stereo)
                                .map_err(invalid)?;
                            [
                                (self.source_values[0] * output_gain) * left,
                                (self.source_values[usize::from(stereo)] * output_gain) * right,
                            ]
                        }
                        SampleSpatialAxes::Stereo([balance, width, position]) => {
                            let matrix = stereo_matrix(
                                resolve(balance, 0.0)?,
                                resolve(width, 1.0)?,
                                resolve(position, 0.0)?,
                                spatial.law,
                            )
                            .map_err(invalid)?;
                            let left = self.source_values[0] * output_gain;
                            let right = self.source_values[1] * output_gain;
                            [
                                left * matrix[0][0] + right * matrix[1][0],
                                left * matrix[0][1] + right * matrix[1][1],
                            ]
                        }
                    };
                    for (i, sample) in mixed.into_iter().enumerate() {
                        output[[offset, spatial.pair_start + i]] += sample;
                    }
                } else {
                    for channel in 0..channels {
                        let mixed = self
                            .source_values
                            .iter()
                            .enumerate()
                            .map(|(source, value)| value * self.routes[[source, channel]])
                            .sum::<f64>();
                        output[[offset, channel]] += mixed * output_gain;
                    }
                }
                self.ages[voice] += 1;
            }
            for (running, active) in self.generator_active.iter_mut().zip(&self.active) {
                *running &= *active;
            }
            self.controls.advance();
        }
        self.controls.retire_trigger_contexts(&self.active);
        self.frame = self
            .frame
            .checked_add(frames)
            .ok_or(NativeError::Message("Live sample frame overflow"))?;
        Ok(())
    }

    fn apply_action(&mut self, action: &[f64], frame: usize) -> NativeResult<()> {
        let kind = action[1] as usize;
        if action[1] != kind as f64 || action[2] != action[2] as usize as f64 {
            return Err(NativeError::Message("Invalid live sample action"));
        }
        if action[1] == KEY_PRESSURE_ACTION as f64 {
            // These events were consumed when preparing the full callback.
            return Ok(());
        }
        if (7..=11).contains(&kind) {
            let mut control_action = [0.0; 6];
            control_action.copy_from_slice(action);
            control_action[1] -= 3.0;
            return self.controls.apply(&control_action);
        }
        if (12..=16).contains(&kind) {
            let mut generator_action = [0.0; 6];
            generator_action.copy_from_slice(action);
            generator_action[1] -= 4.0;
            let voice = action[2] as usize;
            if (13..=15).contains(&kind)
                && action[2] == voice as f64
                && voice < self.active.len()
                && self.active[voice]
                && self.delays[voice] == 0
            {
                self.start_generators(voice, frame)?;
            }
            let Some(generators) = &mut self.generators else {
                return Err(NativeError::Message("Sample source has no generators"));
            };
            return generators.apply_action(
                &generator_action,
                &self.generator_active,
                frame,
                generators.rate,
            );
        }
        let voice = action[2] as usize;
        if voice >= self.active.len() {
            return Err(NativeError::Message("Invalid live sample action"));
        }
        match kind {
            0 => {
                let (step, gain, offset, noise_key) =
                    if matches!(self.signal, SampleSignal::Noise { .. }) {
                        let (low, high) = (action[3] as u32, action[4] as u32);
                        if f64::from(low) != action[3] || f64::from(high) != action[4] {
                            return Err(NativeError::Message("Invalid live sampler noise key"));
                        }
                        (
                            1.0,
                            action[5],
                            0.0,
                            u64::from(low) | (u64::from(high) << 32),
                        )
                    } else {
                        (action[3], action[4], action[5], 0)
                    };
                if self.active[voice]
                    || !step.is_finite()
                    || step <= 0.0
                    || !gain.is_finite()
                    || gain < 0.0
                {
                    return Err(NativeError::Message("Invalid live sample start"));
                }
                let valid_offset = match self.signal {
                    SampleSignal::File(_) => {
                        offset.fract() == 0.0 && offset.abs() <= 9007199254740992.0
                    }
                    SampleSignal::Oscillator { .. } => (0.0..1.0).contains(&offset),
                    SampleSignal::Silence
                    | SampleSignal::Noise { .. }
                    | SampleSignal::Granular(_) => offset == 0.0,
                };
                if !valid_offset {
                    return Err(NativeError::Message("Invalid live sample offset"));
                }
                self.active[voice] = true;
                self.generator_active[voice] = false;
                self.ringing[voice] = false;
                if let Some(bank) = self.modal_banks.get_mut(voice) {
                    bank.states.fill(0.0);
                }
                match &mut self.signal {
                    SampleSignal::Granular(slot) => slot.reset(voice),
                    SampleSignal::File(file) => {
                        if file.repeat_span_frames.is_some() && offset != 0.0 {
                            return Err(NativeError::Message(
                                "An explicit repeat span requires no onset offsets",
                            ));
                        }
                        let cursor = &mut file.cursors[voice];
                        *cursor = *file.initial_cursor;
                        self.active[voice] = cursor
                            .offset_start(offset as i64, frame as i64)
                            .map_err(|_| NativeError::Message("Live sample offset overflow"))?;
                    }
                    SampleSignal::Oscillator {
                        initial_phase,
                        phases,
                        layout,
                        ..
                    } => {
                        let count = layout.count();
                        let states = &mut phases[voice * count..(voice + 1) * count];
                        if let OscillatorLayout::Partials { tracks, .. } = layout {
                            for (state, track) in states.iter_mut().zip(tracks.iter()) {
                                *state = (track.phase_cycles * self.rate, 0.0);
                            }
                        } else {
                            states.fill((
                                (*initial_phase + offset * self.rate).rem_euclid(self.rate),
                                0.0,
                            ));
                        }
                    }
                    SampleSignal::Silence => {}
                    SampleSignal::Noise { keys, .. } => keys[voice] = noise_key,
                }
                self.steps[voice] = step;
                self.gains[voice] = gain;
                self.ages[voice] = 0;
                self.controls.reset_voice(voice);
                self.filters[voice].reset_voice();
                self.delays[voice] = 0;
                self.amplitude.reset(voice);
                self.release_frames[voice] = None;
                self.fade_starts[voice] = None;
                self.fade_gains[voice] = 1.0;
            }
            18 => {
                let SampleSignal::File(file) = &mut self.signal else {
                    return Err(NativeError::Message(
                        "Generated sources do not use source windows",
                    ));
                };
                let [start, end, terminal] = [action[3], action[4], action[5]];
                if !self.active[voice]
                    || self.ages[voice] != 0
                    || (terminal != 0.0) != file.end_hold_release_time_constant_seconds.is_some()
                    || ![start, end, terminal]
                        .iter()
                        .all(|v| (0.0..=9007199254740992.0).contains(v) && v.fract() == 0.0)
                {
                    return Err(NativeError::Message("Invalid live sample source window"));
                }
                file.cursors[voice] = file.cursors[voice]
                    .with_source_window(SourceWindow {
                        start_frame: start as i64,
                        end_frame: end as i64,
                        terminal_frame: (terminal != 0.0).then_some(terminal as i64 - 1),
                    })
                    .ok_or(NativeError::Message("Invalid live sample source window"))?;
            }
            19 => {
                let SampleSignal::File(file) = &mut self.signal else {
                    return Err(NativeError::Message(
                        "Generated sources do not use callback loop points",
                    ));
                };
                let [start, end, fade] = [action[3], action[4], action[5]];
                if ![start, end, fade]
                    .iter()
                    .all(|v| (0.0..=9007199254740992.0).contains(v) && v.fract() == 0.0)
                {
                    return Err(NativeError::Message("Invalid live sample loop points"));
                }
                if self.active[voice] {
                    file.cursors[voice]
                        .update_loop_points(ResolvedLoopPoints {
                            start_frame: start as i64,
                            end_frame: end as i64,
                            pre_entry_fade_frames: fade as i64,
                        })
                        .map_err(|_| NativeError::Message("Invalid live sample loop points"))?;
                }
            }
            1 | 17 => {
                let time_constant = (kind == 17).then_some(action[3]);
                if time_constant.is_some_and(|v| {
                    !v.is_finite() || v < 0.0 || action[4] != 0.0 || action[5] != 0.0
                }) {
                    return Err(NativeError::Message("Invalid live sample choke release"));
                }
                let previous = self.release_frames[voice];
                if !self.active[voice] || (previous.is_some() && time_constant.is_none()) {
                    return Ok(());
                }
                if self.delays[voice] > 0 {
                    self.active[voice] = false;
                    self.generator_active[voice] = false;
                    return Ok(());
                }
                let hold = if time_constant.is_some() {
                    0.0
                } else {
                    self.minimum_hold_frames
                };
                if previous.is_none() {
                    self.start_generators(voice, frame)?;
                    if let Some(generators) = &mut self.generators {
                        generators.release_voice(
                            voice,
                            frame,
                            self.ages[voice],
                            frame_time(hold)?,
                        )?;
                    }
                }
                let age = self.ages[voice];
                if let Some(seconds) = time_constant {
                    self.amplitude
                        .choke_release(voice, age, previous, seconds)?;
                }
                let release_frame = (age as f64).max(hold);
                self.release_frames[voice] =
                    Some(previous.map_or(release_frame, |v| v.min(release_frame)));
            }
            2 => {
                self.active[voice] = false;
                self.generator_active[voice] = false;
            }
            3 => {
                if !self.active[voice] || action[3] <= 0.0 || action[4] < 0.0 || action[5] != 0.0 {
                    return Err(NativeError::Message("Invalid live sample control"));
                }
                self.steps[voice] = action[3];
                self.gains[voice] = action[4];
            }
            4 => {
                let command = action[3] as usize;
                if action[3] != command as f64
                    || command > 5
                    || !action[4].is_finite()
                    || action[5] != 0.0
                {
                    return Err(NativeError::Message("Invalid live amplitude command"));
                }
                if !self.active[voice] {
                    return Ok(());
                }
                self.amplitude.command(
                    voice,
                    self.ages[voice],
                    self.release_frames[voice],
                    command,
                    action[4],
                )?;
            }
            5 => {
                if !action[3].is_finite()
                    || action[3] <= 0.0
                    || action[4] != 0.0
                    || action[5] != 0.0
                {
                    return Err(NativeError::Message("Invalid live sample fade"));
                }
                if self.active[voice] {
                    if self.delays[voice] > 0 {
                        self.active[voice] = false;
                        self.generator_active[voice] = false;
                        return Ok(());
                    }
                    if let Some(start) = self.fade_starts[voice] {
                        self.fade_gains[voice] *= (1.0
                            - (self.ages[voice] - start) as f64 / self.fade_frames[voice])
                            .max(0.0);
                    }
                    self.fade_starts[voice] = Some(self.ages[voice]);
                    self.fade_frames[voice] = action[3];
                }
            }
            6 => {
                if !action[3].is_finite()
                    || action[3] < 0.0
                    || action[3].fract() != 0.0
                    || action[3] > 9007199254740992.0
                    || action[4] != 0.0
                    || action[5] != 0.0
                {
                    return Err(NativeError::Message("Invalid live sample delay"));
                }
                self.delays[voice] = action[3] as usize;
            }
            _ => return Err(NativeError::Message("Unknown live sample action")),
        }
        Ok(())
    }
}
