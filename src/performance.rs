//! Portable preparation for MIDI conversion and instrument traces.

use numpy::ndarray::{Array2, Array3, Axis};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt, PyList};
use ufor::codec::{self, Format};
use ufor::envelfo::{PreparationLimits, Waveform};
use ufor::identifier::Identifier;
use ufor::oscillator::{Oscillator, PhaseOrigin, phase_at_frame};
use ufor::performance_binding::{ControlValue, HeldNotes, MidiBindings, RepeatedKeyRelease};
use ufor::samples::playback::{self, sample_step, tuned_pitch_ratio};
use ufor::samples::routing::{
    ChannelRoute, PanLaw, channel_matrix, pan_gains, sampler_matrix, stereo_matrix,
};
use ufor::score::Score;
use ufor::synth::{SynthInstrument, score::SynthInstrumentScore, trace};
use ufor::synth_pitch;
use ufor::time::{PpqnClock, duration_frames};
use ufor::yamaha::{
    Dx7Voice, FourOperatorAdditionalGlobals, FourOperatorGlobals, FourOperatorModel, Tx81zVoice,
    Wt11Voice,
};
use ufor::yamaha::{dx7, tx81z};

use crate::score_library::PreparedScoreLibrary;

type OperatorTuning<'py> = (PyReadonlyArray1<'py, f64>, PyReadonlyArray1<'py, f64>);

#[pyfunction]
pub(crate) fn prepare_tx81z_operators<'py>(
    py: Python<'py>,
    patch: &[u8],
    additional: &[u8],
) -> PyResult<PreparedTx81z<'py>> {
    let voice = Tx81zVoice::new(patch, additional)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let operators = voice.operators().map_err(PyValueError::new_err)?;
    for operator in operators.iter().rev() {
        for (value, flag) in [
            (
                operator.amplitude_modulation_enable,
                "amplitude modulation enable",
            ),
            (operator.fixed_frequency, "fixed frequency flag"),
        ] {
            if value > 1 {
                return Err(PyValueError::new_err(format!(
                    "TX81Z operator {} {flag} must be 0 or 1",
                    operator.number
                )));
            }
        }
    }
    let operators = operators
        .into_iter()
        .map(|operator| {
            let voice = PyDict::new(py);
            voice.set_item("number", operator.number)?;
            for (field, value) in [
                ("attack_rate", operator.attack_rate),
                ("decay_1_rate", operator.decay_1_rate),
                ("decay_2_rate", operator.decay_2_rate),
                ("release_rate", operator.release_rate),
                ("decay_1_level", operator.decay_1_level),
                ("level_scaling", operator.level_scaling),
                ("rate_scaling", operator.rate_scaling),
                ("eg_bias_sensitivity", operator.eg_bias_sensitivity),
                (
                    "key_velocity_sensitivity",
                    operator.key_velocity_sensitivity,
                ),
                ("output_level", operator.output_level),
                ("coarse", operator.coarse),
                ("detune", operator.detune),
            ] {
                voice.set_item(field, value)?;
            }
            voice.set_item(
                "amplitude_modulation_enable",
                operator.amplitude_modulation_enable != 0,
            )?;
            let extra = PyDict::new(py);
            extra.set_item("number", operator.number)?;
            extra.set_item("fixed_frequency", operator.fixed_frequency != 0)?;
            extra.set_item("fixed_frequency_range", operator.fixed_frequency_range)?;
            extra.set_item("fine", operator.fine)?;
            extra.set_item("waveform", operator.waveform)?;
            extra.set_item("eg_shift", operator.eg_shift)?;
            Ok((voice, extra))
        })
        .collect::<PyResult<_>>()?;
    Ok((voice.algorithm(), voice.feedback(), operators))
}

type PreparedTx81z<'py> = (u8, u8, Vec<Tx81zOperatorPair<'py>>);
type Tx81zOperatorPair<'py> = (Bound<'py, PyDict>, Bound<'py, PyDict>);

#[pyfunction]
pub(crate) fn prepare_tx81z_globals<'py>(
    py: Python<'py>,
    patch: &[u8],
    wt11: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let model = if wt11 {
        FourOperatorModel::Wt11
    } else {
        FourOperatorModel::Tx81z
    };
    let globals = FourOperatorGlobals::new(patch, model).map_err(PyValueError::new_err)?;
    let result = PyDict::new(py);
    result.set_item("pitch_bend_range", globals.pitch_bend_range)?;
    result.set_item("modulation_wheel_pitch", globals.modulation_wheel_pitch)?;
    result.set_item(
        "modulation_wheel_amplitude",
        globals.modulation_wheel_amplitude,
    )?;
    result.set_item("breath_pitch", globals.breath_pitch)?;
    result.set_item("breath_amplitude", globals.breath_amplitude)?;
    for (name, value) in [
        ("lfo_speed", globals.lfo_speed),
        ("lfo_delay", globals.lfo_delay),
        ("pitch_modulation_depth", globals.pitch_modulation_depth),
        (
            "amplitude_modulation_depth",
            globals.amplitude_modulation_depth,
        ),
        ("lfo_waveform", globals.lfo_waveform),
        (
            "pitch_modulation_sensitivity",
            globals.pitch_modulation_sensitivity,
        ),
        (
            "amplitude_modulation_sensitivity",
            globals.amplitude_modulation_sensitivity,
        ),
        ("transpose", globals.transpose),
        ("portamento_time", globals.portamento_time),
        ("foot_volume", globals.foot_volume),
        ("breath_pitch_bias", globals.breath_pitch_bias),
        ("breath_eg_bias", globals.breath_eg_bias),
    ] {
        result.set_item(name, value)?;
    }
    result.set_item("lfo_sync", globals.lfo_sync)?;
    result.set_item("mono", globals.mono)?;
    result.set_item("portamento_mode", globals.portamento_mode)?;
    Ok(result)
}

#[pyfunction]
pub(crate) fn prepare_tx81z_additional_globals(additional: &[u8]) -> PyResult<(u8, u8, u8)> {
    let globals = FourOperatorAdditionalGlobals::new(additional).map_err(PyValueError::new_err)?;
    Ok((
        globals.reverb_rate,
        globals.foot_pitch,
        globals.foot_amplitude,
    ))
}

type PreparedWt11<'py> = (
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    (u8, u8, u8),
    (u8, u8, u8),
    (u8, u8, u8, u8),
    u8,
);

#[pyfunction]
pub(crate) fn prepare_dx7_globals<'py>(
    py: Python<'py>,
    patch: &[u8],
) -> PyResult<Bound<'py, PyList>> {
    let voice = Dx7Voice::new(patch).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let parameters = voice.global_parameters().map_err(PyValueError::new_err)?;
    PyList::new(py, parameters)
}

#[pyfunction]
pub(crate) fn prepare_dx7_algorithm(number: u8) -> PyResult<Dx7Routing> {
    let algorithm =
        dx7::algorithm(number).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let mut sources = std::array::from_fn(|_| Vec::new());
    for &(source, destination) in algorithm.edges() {
        sources[destination - 1].push(source - 1);
    }
    let (source, destination) = algorithm.feedback();
    Ok((
        algorithm.operator_order().map(|number| number - 1),
        sources,
        algorithm
            .carriers()
            .iter()
            .map(|number| number - 1)
            .collect(),
        (source - 1, destination - 1),
    ))
}

type Dx7Routing = ([usize; 6], [Vec<usize>; 6], Vec<usize>, (usize, usize));

#[pyfunction]
pub(crate) fn prepare_tx81z_algorithm(number: u8) -> PyResult<Tx81zRouting> {
    let algorithm =
        tx81z::algorithm(number).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let mut sources = std::array::from_fn(|_| Vec::new());
    for &(source, destination) in algorithm.edges {
        sources[destination - 1].push(source - 1);
    }
    Ok((
        tx81z::OPERATOR_ORDER.map(|number| number - 1),
        sources,
        algorithm.carriers.iter().map(|number| number - 1).collect(),
        tx81z::FEEDBACK_OPERATOR - 1,
    ))
}

type Tx81zRouting = ([usize; 4], [Vec<usize>; 4], Vec<usize>, usize);

#[pyfunction]
pub(crate) fn prepare_dx7_pitch_envelope<'py>(
    py: Python<'py>,
    patch: &[u8],
) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
    let voice = Dx7Voice::new(patch).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let pitch = voice.pitch_envelope().map_err(PyValueError::new_err)?;
    Ok((
        PyList::new(py, pitch.rates)?,
        PyList::new(py, pitch.levels)?,
    ))
}

type Dx7Operators<'py> = (u8, u8, Vec<Bound<'py, PyDict>>);

#[pyfunction]
pub(crate) fn prepare_dx7_operators<'py>(
    py: Python<'py>,
    patch: &[u8],
) -> PyResult<Dx7Operators<'py>> {
    let voice = Dx7Voice::new(patch).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let operators = voice.operators().map_err(PyValueError::new_err)?;
    if operators.iter().any(|operator| {
        operator
            .rates
            .iter()
            .chain(&operator.levels)
            .any(|&value| value > 99)
    }) {
        return Err(PyValueError::new_err(
            "DX7 envelope rates and levels must be from 0 through 99",
        ));
    }
    let operators = operators
        .into_iter()
        .map(|operator| {
            let values = PyDict::new(py);
            values.set_item("number", operator.number)?;
            values.set_item("rates", PyList::new(py, operator.rates)?)?;
            values.set_item("levels", PyList::new(py, operator.levels)?)?;
            values.set_item("breakpoint", operator.breakpoint)?;
            values.set_item("left_depth", operator.left_depth)?;
            values.set_item("right_depth", operator.right_depth)?;
            values.set_item("left_curve", operator.left_curve)?;
            values.set_item("right_curve", operator.right_curve)?;
            values.set_item("rate_scaling", operator.rate_scaling)?;
            values.set_item(
                "amplitude_modulation_sensitivity",
                operator.amplitude_modulation_sensitivity,
            )?;
            values.set_item(
                "key_velocity_sensitivity",
                operator.key_velocity_sensitivity,
            )?;
            values.set_item("output_level", operator.output_level)?;
            values.set_item(
                "frequency_mode",
                if operator.fixed_frequency {
                    "fixed"
                } else {
                    "ratio"
                },
            )?;
            values.set_item("coarse", operator.coarse)?;
            values.set_item("fine", operator.fine)?;
            values.set_item("detune", operator.detune)?;
            Ok(values)
        })
        .collect::<PyResult<_>>()?;
    Ok((voice.algorithm(), voice.feedback(), operators))
}

#[pyfunction]
pub(crate) fn prepare_wt11_patch<'py>(
    py: Python<'py>,
    patch: &[u8],
    additional: &[u8],
    additional2: &[u8],
) -> PyResult<PreparedWt11<'py>> {
    let voice = Wt11Voice::new(patch, additional, additional2)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    if let Some(error) = voice.parameter_diagnostic() {
        return Err(PyValueError::new_err(error));
    }
    let (mut ordered_voice, ordered_additional) = voice.tx81z_operator_order();
    // Keep the authored bias for WT11 admission and give the TX81Z core neutral bias.
    let breath_pitch_bias = ordered_voice[75];
    ordered_voice[75] = 50;
    let pitch = voice.pitch_envelope().map_err(PyValueError::new_err)?;
    let [rate1, rate2, rate3] = pitch.rates;
    let [level1, level2, level3] = pitch.levels;
    let aftertouch = voice.aftertouch().map_err(PyValueError::new_err)?;
    Ok((
        PyBytes::new(py, &ordered_voice),
        PyBytes::new(py, &ordered_additional),
        (rate1, rate2, rate3),
        (level1, level2, level3),
        (
            aftertouch.pitch,
            aftertouch.amplitude,
            aftertouch.pitch_bias,
            aftertouch.eg_bias,
        ),
        breath_pitch_bias,
    ))
}

#[pyfunction]
pub(crate) fn prepare_hold_frames(seconds: &str, sample_rate: i64) -> PyResult<(i64, i64)> {
    ufor::quantity::exact(seconds, "seconds")
        .and_then(|seconds| duration_frames(seconds, sample_rate))
        .map(|frames| (frames.numerator(), frames.denominator()))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyclass(frozen)]
pub(crate) struct PreparedMidiBindings(MidiBindings);

#[pyclass]
pub(crate) struct MidiHeldNotes(HeldNotes);

#[pymethods]
impl MidiHeldNotes {
    #[new]
    fn new(source: String, limit: usize) -> PyResult<Self> {
        Identifier::new(source)
            .and_then(|source| HeldNotes::new(source, limit))
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn source(&self) -> &str {
        self.0.source().as_str()
    }

    fn stopped(&self) -> bool {
        self.0.stopped()
    }

    fn note_on(
        &mut self,
        channel: u8,
        key: u8,
        velocity: u8,
        bindings: &PreparedMidiBindings,
    ) -> PyResult<(String, f64, f64)> {
        self.0
            .note_on(channel, key, velocity, bindings.0.tuning(channel))
            .map(|note| (note.trigger_id, note.velocity, note.pitch_hz))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn note_off(&mut self, channel: u8, key: u8, oldest: bool) -> PyResult<String> {
        let policy = if oldest {
            RepeatedKeyRelease::Oldest
        } else {
            RepeatedKeyRelease::Newest
        };
        self.0
            .note_off(channel, key, policy)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn report_loss(&mut self) {
        self.0.report_loss();
    }

    fn restart(&mut self) {
        self.0.restart();
    }

    fn finish(&mut self) -> PyResult<()> {
        self.0
            .finish()
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

#[pymethods]
impl PreparedMidiBindings {
    #[new]
    fn new(score: &str, context: &str) -> PyResult<Self> {
        codec::parse_midi_bindings(score, context, Format::Json, PreparationLimits::default())
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    #[staticmethod]
    fn from_library(selector: &str, library: &PreparedScoreLibrary) -> PyResult<Self> {
        let limits = PreparationLimits::default();
        let prepare = || {
            let selector = selector.parse()?;
            library.0.prepare_midi_bindings(&selector, limits)
        };
        prepare()
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn parts(&self) -> Vec<&str> {
        self.0.parts().map(Identifier::as_str).collect()
    }

    fn note_route(&self, channel: u8) -> Option<(&str, bool)> {
        self.0
            .note_route(channel)
            .map(|(part, release)| (part.as_str(), release == RepeatedKeyRelease::Oldest))
    }

    fn control_change(
        &self,
        channel: u8,
        controller: u8,
        value: u8,
    ) -> PyResult<Option<(&str, &str, f64)>> {
        control_value(self.0.control_change(channel, controller, value))
    }

    fn pitch_bend(&self, channel: u8, value: i16) -> PyResult<Option<(&str, &str, f64)>> {
        control_value(self.0.pitch_bend(channel, value))
    }

    fn channel_pressure(&self, channel: u8, value: u8) -> PyResult<Option<(&str, &str, f64)>> {
        control_value(self.0.channel_pressure(channel, value))
    }

    fn program_change(&self, channel: u8, value: u8) -> PyResult<Option<(&str, &str, f64)>> {
        control_value(self.0.program_change(channel, value))
    }

    fn polyphonic_pressure(
        &self,
        channel: u8,
        key: u8,
        value: u8,
    ) -> PyResult<Option<(&str, f64)>> {
        self.0
            .polyphonic_pressure(channel, key, value)
            .map(|route| route.map(|(part, pressure)| (part.as_str(), pressure)))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

fn control_value(
    result: Result<Option<ControlValue<'_>>, ufor::error::Error>,
) -> PyResult<Option<(&str, &str, f64)>> {
    result
        .map(|value| {
            value.map(|mapped| (mapped.part.as_str(), mapped.control.as_str(), mapped.value))
        })
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyclass]
pub(crate) struct MidiFileClock(PpqnClock);

#[pymethods]
impl MidiFileClock {
    #[new]
    fn new(ticks_per_quarter: u16, sample_rate: i64) -> PyResult<Self> {
        PpqnClock::new(ticks_per_quarter, sample_rate)
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    #[pyo3(signature = (tick, next_tempo=None))]
    fn advance(&mut self, tick: i64, next_tempo: Option<u32>) -> PyResult<i64> {
        self.0
            .advance(tick, next_tempo)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

#[pyfunction]
pub(crate) fn integer_sample_rate(document: &str) -> PyResult<Option<i64>> {
    codec::parse_timebase(document, Format::Json)
        .map(|timebase| timebase.rate().integer_hz())
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyfunction]
#[pyo3(signature = (inputs, outputs, routes, spatial=None))]
pub(crate) fn prepare_channel_routes(
    inputs: Vec<String>,
    outputs: Vec<String>,
    routes: Vec<(String, String, f64)>,
    spatial: Option<(&str, f64, f64)>,
) -> PyResult<Vec<Vec<f64>>> {
    let routes: Vec<_> = routes
        .into_iter()
        .map(|(input, output, gain)| ChannelRoute {
            input,
            output,
            gain,
        })
        .collect();
    let matrix = if let Some((law, pan, balance)) = spatial {
        let law = parse_pan_law(law)?;
        sampler_matrix(&inputs, &outputs, &routes, law, pan, balance)
    } else {
        channel_matrix(&inputs, &outputs, &routes)
    };
    matrix.map_err(|error| PyValueError::new_err(error.to_string()))
}

pub(crate) fn parse_pan_law(law: &str) -> PyResult<PanLaw> {
    serde_json::from_value(serde_json::Value::String(law.to_owned()))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyfunction]
pub(crate) fn sample_pan_gains<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray1<'py, f64>,
    law: &str,
    stereo: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let law = parse_pan_law(law)?;
    let positions = positions.as_array();
    let mut gains = Array2::zeros((positions.len(), 2));
    for (mut row, &position) in gains.rows_mut().into_iter().zip(positions) {
        let [left, right] = pan_gains(position, law, stereo)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        row[0] = left;
        row[1] = right;
    }
    Ok(gains.into_pyarray(py))
}

#[pyfunction]
pub(crate) fn sample_stereo_matrices<'py>(
    py: Python<'py>,
    balance: PyReadonlyArray1<'py, f64>,
    width: PyReadonlyArray1<'py, f64>,
    position: PyReadonlyArray1<'py, f64>,
    law: &str,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let law = parse_pan_law(law)?;
    let balance = balance.as_array();
    let width = width.as_array();
    let position = position.as_array();
    if balance.len() != width.len() || balance.len() != position.len() {
        return Err(PyValueError::new_err("Mismatched stereo control arrays"));
    }
    let mut matrices = Array3::zeros((balance.len(), 2, 2));
    for (i, mut matrix) in matrices.axis_iter_mut(Axis(0)).enumerate() {
        let coefficients = stereo_matrix(balance[i], width[i], position[i], law)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        for (element, value) in matrix.iter_mut().zip(coefficients.into_iter().flatten()) {
            *element = value;
        }
    }
    Ok(matrices.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (pitch_hz, tuning, operator=None))]
pub(crate) fn tuned_frequencies<'py>(
    py: Python<'py>,
    pitch_hz: f64,
    tuning: PyReadonlyArray1<'py, f64>,
    operator: Option<OperatorTuning<'py>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let tuning = tuning.as_array();
    let frequencies = if let Some((ratios, cents)) = operator {
        let ratios = ratios.as_array();
        let cents = cents.as_array();
        if ratios.len() != tuning.len() || cents.len() != tuning.len() {
            return Err(PyValueError::new_err(
                "Mismatched FM operator tuning arrays",
            ));
        }
        tuning
            .iter()
            .zip(ratios.iter())
            .zip(cents.iter())
            .map(|((&tuning, &ratio), &cents)| {
                synth_pitch::operator_frequency(pitch_hz, ratio, tuning, cents)
            })
            .collect::<Result<Vec<_>, _>>()
    } else {
        tuning
            .iter()
            .map(|&cents| synth_pitch::frequency(pitch_hz, cents))
            .collect::<Result<Vec<_>, _>>()
    };
    Ok(frequencies
        .map_err(|error| PyValueError::new_err(error.to_string()))?
        .into_pyarray(py))
}

#[pyfunction]
pub(crate) fn tuned_sample_ratios<'py>(
    py: Python<'py>,
    base: f64,
    tuning: PyReadonlyArray1<'py, f64>,
    layer: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let tuning = tuning.as_array();
    let layer = layer.as_array();
    if tuning.len() != layer.len() {
        return Err(PyValueError::new_err("Mismatched sample tuning arrays"));
    }
    let ratios = tuning
        .iter()
        .zip(layer.iter())
        .map(|(&cents, &layer_cents)| tuned_pitch_ratio(base, cents, layer_cents))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(ratios.into_pyarray(py))
}

#[pyfunction]
pub(crate) fn sample_steps<'py>(
    py: Python<'py>,
    ratios: PyReadonlyArray1<'py, f64>,
    native_rate: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let steps = ratios
        .as_array()
        .iter()
        .map(|&ratio| sample_step(ratio, native_rate))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(steps.into_pyarray(py))
}

#[pyfunction]
pub(crate) fn prepare_sample_tuning_bounds(layers: Vec<(f64, String)>) -> PyResult<Vec<f64>> {
    layers
        .iter()
        .map(|(static_cents, document)| {
            let modulation = codec::parse_modulation(document, Format::Json)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            Ok(playback::maximum_tuning_cents(
                *static_cents,
                modulation.parameters(),
            ))
        })
        .collect()
}

#[pyfunction]
pub(crate) fn maximum_sample_step(
    base: f64,
    native_rate: f64,
    common_cents: f64,
    layer_cents: f64,
) -> f64 {
    playback::maximum_sample_step(base, native_rate, common_cents, layer_cents)
}

#[pyclass(frozen)]
pub(crate) struct PreparedOscillator(Oscillator);

#[pyfunction]
pub(crate) fn oscillator_phase(
    frame: &Bound<'_, PyAny>,
    frequency_hz: f64,
    sample_rate: i64,
) -> PyResult<f64> {
    let origin = if frame.is_instance_of::<PyInt>() {
        PhaseOrigin::Whole(frame.extract()?)
    } else {
        PhaseOrigin::Fractional(frame.extract()?)
    };
    phase_at_frame(origin, frequency_hz, sample_rate)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pymethods]
impl PreparedOscillator {
    #[new]
    fn new(document: &str) -> PyResult<Self> {
        codec::parse_oscillator(document, Format::Json)
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn shape(&self) -> (u8, f64) {
        let waveform = match self.0.waveform() {
            Waveform::Sine => 0,
            Waveform::Square => 1,
            Waveform::Triangle => 2,
            Waveform::Parabolic => 3,
        };
        (waveform, self.0.duty_cycle_f64())
    }

    fn gain(&self, note: i64) -> PyResult<f64> {
        self.0
            .gain(note)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

#[pyclass(frozen)]
pub(crate) struct PreparedSynthScore {
    score: Box<SynthInstrumentScore>,
    limits: PreparationLimits,
}

#[pymethods]
impl PreparedSynthScore {
    #[new]
    #[pyo3(signature = (document, *, max_records=10_000))]
    fn new(document: &str, max_records: usize) -> PyResult<Self> {
        let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
        let limits = PreparationLimits::new(max_records).map_err(invalid)?;
        let Score::SynthInstrument(score) =
            codec::parse_score(document, Format::Json, limits).map_err(invalid)?
        else {
            return Err(PyValueError::new_err("expected a synth instrument score"));
        };
        Ok(Self { score, limits })
    }

    fn output_layout(&self) -> (Option<i64>, Vec<String>) {
        let stream = &self.score.output().stream;
        let rate = self
            .score
            .timebases()
            .iter()
            .find(|timebase| timebase.name() == &stream.timebase)
            .expect("validated synth audio timebase")
            .rate()
            .integer_hz();
        (rate, stream.channels.clone())
    }

    fn document(&self) -> PyResult<String> {
        serde_json::to_string(&self.score).map_err(|error| PyValueError::new_err(error.to_string()))
    }

    #[pyo3(signature = (events, seed, *, clock=None))]
    fn prepare_trace(
        &self,
        events: Vec<String>,
        seed: u64,
        clock: Option<(&str, i64)>,
    ) -> PyResult<String> {
        synth_trace(self.score.body(), &events, seed, clock, self.limits)
    }
}

#[pyfunction]
#[pyo3(signature = (document, events, seed, *, clock=None, max_records=10_000))]
pub(crate) fn prepare_synth_trace(
    document: &str,
    events: Vec<String>,
    seed: u64,
    clock: Option<(&str, i64)>,
    max_records: usize,
) -> PyResult<String> {
    let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
    let limits = PreparationLimits::new(max_records).map_err(invalid)?;
    let instrument =
        codec::parse_synth_instrument(document, Format::Json, limits).map_err(invalid)?;
    synth_trace(&instrument, &events, seed, clock, limits)
}

fn synth_trace(
    instrument: &SynthInstrument,
    events: &[String],
    seed: u64,
    clock: Option<(&str, i64)>,
    limits: PreparationLimits,
) -> PyResult<String> {
    let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
    let events = events
        .iter()
        .map(|event| codec::parse_performance_event(event, Format::Json))
        .collect::<Result<Vec<_>, _>>()
        .map_err(invalid)?;
    let tempo = clock
        .map(|(tempo, rate)| {
            codec::parse_tempo_map(tempo, Format::Json, limits).map(|tempo| (tempo, rate))
        })
        .transpose()
        .map_err(invalid)?;
    let trace = trace::prepare(
        instrument,
        &events,
        seed,
        tempo.as_ref().map(|(tempo, rate)| (tempo, *rate)),
    )
    .map_err(invalid)?;
    serde_json::to_string(&trace).map_err(|error| PyValueError::new_err(error.to_string()))
}
