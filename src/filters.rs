//! Per-sample trapezoidal filters, shared by oscillator and sample voices.
use crate::error::{NativeError, NativeResult};
use numpy::ndarray::{Array2, Array3, Axis};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::BTreeMap;
use ufor::codec::{self, Format};
use ufor::effects::state_variable::Coefficients as StateVariable;
use ufor::samples::processing::{
    BiquadCoefficients, EqualizerBand, FilterResponse, ResonantFilter,
};

pub type Inputs<'py> = (
    Vec<u8>,
    PyReadonlyArray3<'py, f64>,
    PyReadonlyArray3<'py, f64>,
);
type RenderedFilters<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray3<f64>>);
type ParameterArrays<'py> = BTreeMap<(String, String), PyReadonlyArray1<'py, f64>>;
type VoiceParameters<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray3<f64>>,
);

pub(crate) fn response_code(response: FilterResponse) -> u8 {
    match response {
        FilterResponse::Lowpass => 0,
        FilterResponse::Highpass => 1,
        FilterResponse::Bandpass => 2,
        FilterResponse::Notch => 3,
    }
}

pub(crate) fn biquad_step(input: f64, state: [f64; 2], coefficients: [f64; 5]) -> (f64, [f64; 2]) {
    let [b0, b1, b2, a1, a2] = coefficients;
    let output = b0 * input + state[0];
    let first = b1 * input - a1 * output + state[1];
    let second = b2 * input - a2 * output;
    (output, [first, second])
}

#[pyclass(frozen)]
pub(crate) struct PreparedSampleEqualizer {
    slot: Vec<PreparedBand>,
    common: Vec<PreparedBand>,
    rate: f64,
}

struct PreparedBand {
    definition: EqualizerBand,
    targets: [(String, String); 3],
    defaults: [f64; 3],
    static_coefficients: [f64; 5],
}

#[pymethods]
impl PreparedSampleEqualizer {
    #[new]
    fn new(slot: &str, common: &str, rate: i64) -> PyResult<Self> {
        if rate <= 0 {
            return Err(PyValueError::new_err("Filter sample rate must be positive"));
        }
        let rate = rate as f64;
        Ok(Self {
            slot: prepare_equalizer_bands(slot, rate)?,
            common: prepare_equalizer_bands(common, rate)?,
            rate,
        })
    }

    fn resolve<'py>(
        &self,
        py: Python<'py>,
        slot: ParameterArrays<'py>,
        common: ParameterArrays<'py>,
        frames: usize,
    ) -> PyResult<Option<Bound<'py, PyArray3<f64>>>> {
        if !slot
            .keys()
            .chain(common.keys())
            .any(|(name, _)| name.starts_with("eq-"))
        {
            return Ok(None);
        }
        let mut output = Array3::zeros((frames, self.slot.len() + self.common.len(), 5));
        let groups = self
            .slot
            .iter()
            .map(|band| (band, &slot))
            .chain(self.common.iter().map(|band| (band, &common)));
        for ((band, parameters), mut destination) in groups.zip(output.axis_iter_mut(Axis(1))) {
            let inputs = band
                .targets
                .each_ref()
                .map(|target| parameters.get(target).map(|series| series.as_array()));
            if inputs.iter().flatten().any(|series| series.len() != frames) {
                return Err(PyValueError::new_err(
                    "EQ parameters must match the frame count",
                ));
            }
            let mut previous = band.defaults;
            let mut coefficients = band.static_coefficients;
            for (frame, mut row) in destination.outer_iter_mut().enumerate() {
                let [frequency, gain, width] = std::array::from_fn(|index| {
                    inputs[index]
                        .as_ref()
                        .map_or(band.defaults[index], |series| series[frame])
                });
                let values = [frequency, gain, width];
                if values != previous {
                    coefficients = coefficients_array(
                        band.definition
                            .biquad_coefficients_at(self.rate, frequency, gain, width)
                            .map_err(|error| PyValueError::new_err(error.to_string()))?,
                    );
                    previous = values;
                }
                for (field, value) in row.iter_mut().zip(coefficients) {
                    *field = value;
                }
            }
        }
        Ok(Some(output.into_pyarray(py)))
    }
}

fn prepare_equalizer_bands(document: &str, rate: f64) -> PyResult<Vec<PreparedBand>> {
    let document = codec::parse_value(document, Format::Json)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let definitions: Vec<EqualizerBand> = serde_json::from_value(document)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    definitions
        .into_iter()
        .map(|definition| {
            let name = format!("eq-{}", definition.name().as_str());
            let width_name = if definition.bandwidth_octaves().is_some() {
                "bandwidth_octaves"
            } else {
                "resonance"
            };
            let width = definition
                .bandwidth_octaves()
                .or(definition.resonance())
                .expect("validated EQ width");
            let defaults = [definition.frequency_hz(), definition.gain_db(), width];
            let static_coefficients = coefficients_array(
                definition
                    .biquad_coefficients(rate)
                    .map_err(|error| PyValueError::new_err(error.to_string()))?,
            );
            Ok(PreparedBand {
                definition,
                targets: ["frequency_hz", "gain_db", width_name]
                    .map(|field| (name.clone(), field.to_owned())),
                defaults,
                static_coefficients,
            })
        })
        .collect()
}

pub(crate) fn coefficients_array(c: BiquadCoefficients) -> [f64; 5] {
    [c.b0, c.b1, c.b2, c.a1, c.a2]
}

#[pyclass(frozen)]
pub(crate) struct PreparedFilterParameters {
    filters: Vec<PreparedResonantFilter>,
}

struct PreparedResonantFilter {
    definition: ResonantFilter,
    bounds: Option<(f64, f64)>,
    targets: [(String, String); 2],
}

#[pymethods]
impl PreparedFilterParameters {
    #[new]
    fn new(document: &str, rate: i64) -> PyResult<Self> {
        if rate <= 0 {
            return Err(PyValueError::new_err("Filter sample rate must be positive"));
        }
        let document = codec::parse_value(document, Format::Json)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let definitions: Vec<ResonantFilter> = serde_json::from_value(document)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            filters: definitions
                .into_iter()
                .map(|filter| {
                    let target = format!("filter-{}", filter.name().as_str());
                    let bounds = filter.cutoff_bounds(rate as f64).ok();
                    PreparedResonantFilter {
                        definition: filter,
                        bounds,
                        targets: ["cutoff_hz", "q"].map(|field| (target.clone(), field.to_owned())),
                    }
                })
                .collect(),
        })
    }

    fn stage_layout(&self) -> (Vec<usize>, Vec<usize>) {
        self.filters
            .iter()
            .enumerate()
            .flat_map(|(index, prepared)| {
                let filter = &prepared.definition;
                std::iter::repeat_n(
                    (index, usize::from(response_code(filter.response()))),
                    usize::from(filter.stages()),
                )
            })
            .unzip()
    }

    #[pyo3(signature = (frames, values=None, start=0))]
    fn resolve<'py>(
        &self,
        py: Python<'py>,
        frames: usize,
        values: Option<PyReadonlyArray3<'py, f64>>,
        start: i64,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let mut values = if let Some(values) = values {
            if values.shape() != [frames, self.filters.len(), 2] {
                return Err(PyValueError::new_err(
                    "Filter parameters must have shape (frames, filters, 2)",
                ));
            }
            if frames == 0 || self.filters.is_empty() {
                Array3::zeros((frames, self.filters.len(), 2))
            } else {
                values.as_array().to_owned()
            }
        } else {
            self.default_values(frames)
        };
        self.apply_boundaries(&mut values, start)?;
        Ok(values.into_pyarray(py))
    }

    fn resolve_processing<'py>(
        &self,
        py: Python<'py>,
        values: ParameterArrays<'py>,
        tuning_default: f64,
        start: i64,
        frames: usize,
    ) -> PyResult<VoiceParameters<'py>> {
        let tuning = processing_array(py, &values, "tuning_cents", tuning_default, frames);
        let gains = processing_array(py, &values, "amplitude", 1.0, frames);
        let mut parameters = self.default_values(frames);
        for (prepared, mut band) in self.filters.iter().zip(parameters.axis_iter_mut(Axis(1))) {
            for (field, target) in prepared.targets.iter().enumerate() {
                if let Some(series) = values.get(target) {
                    let view = series.as_array();
                    if view.len() != frames && view.len() != 1 {
                        return Err(PyValueError::new_err(
                            "Filter parameters must match the frame count",
                        ));
                    }
                    let mut column = band.column_mut(field);
                    if view.len() == 1 {
                        column.fill(view[0]);
                    } else {
                        column.assign(&view);
                    }
                }
            }
        }
        self.apply_boundaries(&mut parameters, start)?;
        Ok((tuning, gains, parameters.into_pyarray(py)))
    }
}

impl PreparedFilterParameters {
    fn default_values(&self, frames: usize) -> Array3<f64> {
        Array3::from_shape_fn((frames, self.filters.len(), 2), |(_, filter, field)| {
            let definition = &self.filters[filter].definition;
            [definition.cutoff_hz(), definition.q()][field]
        })
    }

    fn apply_boundaries(&self, values: &mut Array3<f64>, start: i64) -> PyResult<()> {
        for (index, prepared) in self.filters.iter().enumerate() {
            let filter = &prepared.definition;
            let name = filter.name().as_str();
            let (minimum, maximum) = prepared.bounds.ok_or_else(|| {
                PyValueError::new_err(format!("Filter {name}: invalid cutoff bounds"))
            })?;
            for (frame, mut row) in values
                .index_axis_mut(numpy::ndarray::Axis(1), index)
                .outer_iter_mut()
                .enumerate()
            {
                let cutoff = filter.boundary().resolve(row[0], minimum, maximum);
                let q = row[1];
                if let Some(cutoff) = cutoff.filter(|_| q.is_finite() && q > 0.0) {
                    row[0] = cutoff;
                } else {
                    let frame = i128::from(start) + frame as i128;
                    return Err(PyValueError::new_err(format!(
                        "Filter {name}: invalid cutoff/Q at frame {frame}"
                    )));
                }
            }
        }
        Ok(())
    }
}

fn processing_array<'py>(
    py: Python<'py>,
    values: &ParameterArrays<'py>,
    field: &str,
    default: f64,
    frames: usize,
) -> Bound<'py, PyArray1<f64>> {
    if let Some(array) = values.get(&("processing".to_owned(), field.to_owned())) {
        return (**array).clone();
    }
    vec![default; frames].into_pyarray(py)
}

#[derive(Clone)]
pub struct FilterBank {
    coefficients: Vec<Coefficients>,
    responses: Vec<u8>,
    resonant_stages: usize,
    pub states: Array3<f64>,
    values: Array3<f64>,
    voice_equalizer: Vec<Option<([f64; 3], [f64; 5])>>,
    rate: f64,
}

#[derive(Clone, Default)]
pub(crate) struct Coefficients {
    cached: Option<([f64; 3], StateVariable)>,
}

impl Coefficients {
    pub(crate) fn get(
        &mut self,
        cutoff: f64,
        q: f64,
        rate: f64,
    ) -> Result<StateVariable, ufor::error::Error> {
        let inputs = [cutoff, q, rate];
        if let Some((_, coefficients)) = self.cached.filter(|(cached, _)| *cached == inputs) {
            return Ok(coefficients);
        }
        let coefficients = StateVariable::new(cutoff, q, rate)?;
        self.cached = Some((inputs, coefficients));
        Ok(coefficients)
    }
}

impl FilterBank {
    pub(crate) fn resonant_stages(&self) -> usize {
        self.resonant_stages
    }

    pub fn same_definition(&self, other: &Self) -> bool {
        self.responses == other.responses && self.values == other.values && self.rate == other.rate
    }

    pub fn new(
        inputs: Option<Inputs<'_>>,
        rate: f64,
        frames: usize,
        channels: usize,
    ) -> NativeResult<Self> {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(NativeError::Message("Invalid native filter rate"));
        }
        let Some((responses, states, values)) = inputs else {
            return Ok(Self {
                coefficients: vec![],
                responses: vec![],
                resonant_stages: 0,
                states: Array3::zeros((0, channels, 2)),
                values: Array3::zeros((frames, 0, 2)),
                voice_equalizer: Vec::new(),
                rate,
            });
        };
        let stages = responses.len();
        let resonant_stages = responses.iter().take_while(|r| **r < 4).count();
        let width = if resonant_stages == stages { 2 } else { 5 };
        if responses[resonant_stages..].iter().any(|r| *r != 4)
            || states.shape()[0] != stages
            || states.shape()[2] != 2
            || (stages != 0 && states.shape()[1] != channels)
            || values.shape() != [frames, stages, width]
            || states.as_array().iter().any(|v| !v.is_finite())
        {
            return Err(NativeError::Message("Invalid native filter buffers"));
        }
        let values = values.as_array().to_owned();
        for i in 0..frames {
            for j in 0..resonant_stages {
                let (cutoff, q) = (values[[i, j, 0]], values[[i, j, 1]]);
                if !cutoff.is_finite()
                    || cutoff <= 0.0
                    || cutoff >= rate / 2.0
                    || !q.is_finite()
                    || q <= 0.0
                {
                    return Err(NativeError::Message("Invalid native filter cutoff/Q"));
                }
            }
            for j in resonant_stages..stages {
                if (0..5).any(|k| !values[[i, j, k]].is_finite()) {
                    return Err(NativeError::Message("Invalid native EQ coefficients"));
                }
            }
        }
        Ok(Self {
            coefficients: vec![Coefficients::default(); resonant_stages],
            responses,
            resonant_stages,
            states: states.as_array().to_owned(),
            values,
            voice_equalizer: vec![None; stages - resonant_stages],
            rate,
        })
    }

    pub fn process(&mut self, frame: usize, sources: &mut [f64]) -> NativeResult<()> {
        for j in 0..self.resonant_stages {
            self.process_stage(
                frame,
                j,
                self.values[[frame, j, 0]],
                self.values[[frame, j, 1]],
                sources,
            )?;
        }
        self.process_equalizer(frame, frame, sources)
    }

    pub(crate) fn process_equalizer(
        &mut self,
        values_frame: usize,
        output_frame: usize,
        sources: &mut [f64],
    ) -> NativeResult<()> {
        for j in self.resonant_stages..self.responses.len() {
            let coefficients = self.voice_equalizer[j - self.resonant_stages].map_or_else(
                || std::array::from_fn(|k| self.values[[values_frame, j, k]]),
                |(_, c)| c,
            );
            for (c, sample) in sources.iter_mut().enumerate() {
                let (output, [first, second]) = biquad_step(
                    *sample,
                    [self.states[[j, c, 0]], self.states[[j, c, 1]]],
                    coefficients,
                );
                if !output.is_finite() || !first.is_finite() || !second.is_finite() {
                    return Err(NativeError::FilterOutput(output_frame));
                }
                self.states[[j, c, 0]] = first;
                self.states[[j, c, 1]] = second;
                *sample = output;
            }
        }
        Ok(())
    }

    pub(crate) fn reset_voice(&mut self) {
        self.states.fill(0.0);
        self.voice_equalizer.fill(None);
    }

    pub(crate) fn update_equalizer(
        &mut self,
        band: usize,
        definition: &EqualizerBand,
        inputs: [f64; 3],
    ) -> NativeResult<()> {
        let entry = self
            .voice_equalizer
            .get_mut(band)
            .ok_or(NativeError::Message("Unknown live EQ band"))?;
        if entry.is_none_or(|(previous, _)| previous != inputs) {
            let [frequency, gain, width] = inputs;
            let c = definition
                .biquad_coefficients_at(self.rate, frequency, gain, width)
                .map_err(|_| NativeError::Message("Invalid live EQ parameters"))?;
            *entry = Some((inputs, coefficients_array(c)));
        }
        Ok(())
    }

    pub(crate) fn equalizer_stages(&self) -> usize {
        self.voice_equalizer.len()
    }

    pub(crate) fn process_stage(
        &mut self,
        frame: usize,
        j: usize,
        cutoff: f64,
        q: f64,
        sources: &mut [f64],
    ) -> NativeResult<()> {
        let response = self.responses[j];
        let coefficients = self.coefficients[j]
            .get(cutoff, q, self.rate)
            .map_err(|_| NativeError::FilterOutput(frame))?;
        for (c, input) in sources.iter_mut().enumerate() {
            let step = coefficients.step(*input, [self.states[[j, c, 0]], self.states[[j, c, 1]]]);
            *input = match response {
                0 => step.low,
                1 => *input - step.band - step.low,
                2 => step.band,
                _ => *input - step.band,
            };
            self.states[[j, c, 0]] = step.state[0];
            self.states[[j, c, 1]] = step.state[1];
            if !input.is_finite() || step.state.iter().any(|value| !value.is_finite()) {
                return Err(NativeError::FilterOutput(frame));
            }
        }
        Ok(())
    }
}

#[pyfunction]
pub fn render_filters<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray2<'py, f64>,
    rate: f64,
    filters: Inputs<'py>,
) -> PyResult<RenderedFilters<'py>> {
    let mut bank = FilterBank::new(Some(filters), rate, samples.shape()[0], samples.shape()[1])?;
    let mut audio: Array2<f64> = samples.as_array().to_owned();
    let (audio, states) = py.detach(move || -> PyResult<_> {
        let mut sources = vec![0.0; audio.ncols()];
        for i in 0..audio.nrows() {
            for (c, value) in sources.iter_mut().enumerate() {
                *value = audio[[i, c]];
            }
            bank.process(i, &mut sources)?;
            for (c, value) in sources.iter().enumerate() {
                audio[[i, c]] = *value;
            }
        }
        Ok((audio, bank.states))
    })?;
    Ok((audio.into_pyarray(py), states.into_pyarray(py)))
}
