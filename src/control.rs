//! Offline control ramp adapters for uFor's exact seconds clock.
use numpy::{IntoPyArray, PyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};
use ufor::codec::{self, Format};
use ufor::control::tempo::TempoMap;
use ufor::envelfo::PreparationLimits;
use ufor::number::Rational;
use ufor::samples::controls::{ControlDeclaration, ControlState};

pub(crate) mod callback;
use callback::{CallbackControlState, fill_callback_control, map_control};

type CallbackState = (f32, f32, f32);

#[pyfunction]
#[pyo3(signature = (curve, rate, initial, events, previous, frames))]
pub(crate) fn sample_callback_control<'py>(
    py: Python<'py>,
    curve: (Vec<f64>, f32, f32),
    rate: u32,
    initial: f32,
    events: Vec<(usize, f32)>,
    previous: Option<CallbackState>,
    frames: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, CallbackState)> {
    let (points, step, smooth_seconds) = curve;
    if !(2..=128).contains(&points.len())
        || points.iter().any(|&v| v.abs() > f64::from(f32::MAX / 4.0))
        || !step.is_finite()
        || step < 0.0
        || !(0.0..=1.0).contains(&initial)
        || !smooth_seconds.is_finite()
        || smooth_seconds < 0.0
        || rate == 0
    {
        return Err(value_error("Invalid callback control definition"));
    }
    let smooth_frames = (smooth_seconds * rate as f32) as usize;
    let mut state = if let Some((current, target, increment)) = previous {
        if !current.is_finite() || !target.is_finite() || !increment.is_finite() {
            return Err(value_error("Invalid callback control state"));
        }
        CallbackControlState {
            current,
            target,
            increment,
        }
    } else {
        CallbackControlState::new(map_control(&points, initial))
    };
    let mut output = vec![0.0; frames];
    fill_callback_control(
        &points,
        step,
        smooth_frames,
        initial,
        events,
        &mut state,
        &mut output,
    )?;
    Ok((
        output.into_pyarray(py),
        (state.current, state.target, state.increment),
    ))
}

#[pyclass(frozen)]
pub(crate) struct PreparedTempoMap(pub(crate) TempoMap);

#[pymethods]
impl PreparedTempoMap {
    #[new]
    fn new(document: &str) -> PyResult<Self> {
        codec::parse_tempo_map(document, Format::Json, PreparationLimits::default())
            .map(Self)
            .map_err(value_error)
    }

    fn beat_at(&self, seconds: (i64, i64)) -> PyResult<(i64, i64)> {
        self.0
            .beat_at(ratio(seconds)?)
            .map(pair)
            .map_err(value_error)
    }

    fn elapsed_beats(&self, start: (i64, i64), end: (i64, i64)) -> PyResult<(i64, i64)> {
        self.0
            .elapsed_beats(ratio(start)?, ratio(end)?)
            .map(pair)
            .map_err(value_error)
    }

    fn time_for_elapsed_beat(&self, beat: (i64, i64)) -> PyResult<Option<(i64, i64)>> {
        self.0
            .time_for_elapsed_beat(ratio(beat)?)
            .map(|seconds| seconds.map(pair))
            .map_err(value_error)
    }
}

#[pyfunction]
pub(crate) fn sample_control_ramp<'py>(
    py: Python<'py>,
    state: &str,
    start: i64,
    frames: usize,
    rate: i64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let state: ControlState = serde_json::from_str(state).map_err(value_error)?;
    let mut output = vec![0.0; frames];
    state
        .fill_frames(start, rate, &mut output)
        .map_err(value_error)?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (declaration, at, smoothing, value=None))]
pub(crate) fn initial_control_ramp(
    declaration: &str,
    at: (i64, i64),
    smoothing: (i64, i64),
    value: Option<f64>,
) -> PyResult<String> {
    let declaration: ControlDeclaration = serde_json::from_str(declaration).map_err(value_error)?;
    let state = ControlState::initial(&declaration, ratio(at)?, ratio(smoothing)?, value)
        .map_err(value_error)?;
    serde_json::to_string(&state).map_err(value_error)
}

#[pyfunction]
pub(crate) fn apply_control_ramp(
    declaration: &str,
    state: &str,
    at: (i64, i64),
    ordinal: i64,
    value: f64,
) -> PyResult<String> {
    let declaration: ControlDeclaration = serde_json::from_str(declaration).map_err(value_error)?;
    let state: ControlState = serde_json::from_str(state).map_err(value_error)?;
    let state = state
        .apply(&declaration, ratio(at)?, ordinal, value)
        .map_err(value_error)?;
    serde_json::to_string(&state).map_err(value_error)
}

fn ratio((numerator, denominator): (i64, i64)) -> PyResult<Rational> {
    Rational::new(numerator, denominator).map_err(value_error)
}

fn pair(ratio: Rational) -> (i64, i64) {
    (ratio.numerator(), ratio.denominator())
}

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}
