//! Offline control ramp adapters for uFor's exact seconds clock.
use numpy::{IntoPyArray, PyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};
use ufor::codec::{self, Format};
use ufor::control::tempo::TempoMap;
use ufor::envelfo::PreparationLimits;
use ufor::number::Rational;
use ufor::samples::controls::{ControlDeclaration, ControlState};

#[pyclass(frozen, skip_from_py_object)]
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
