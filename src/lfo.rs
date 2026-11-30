//! Native offline sampling from a portable LFO definition and exact anchor.
use crate::control::PreparedTempoMap;
use numpy::{IntoPyArray, PyArray2, ndarray::Array2};
use pyo3::{exceptions::PyValueError, prelude::*};
use ufor::codec::{self, Format};
use ufor::envelfo::{
    Body, Clock, PreparationLimits,
    lfo_block::{self, Motion},
};
use ufor::number::Rational;

type Ratio = (i64, i64);
type Position = (Ratio, Ratio, Ratio, Ratio, i8, bool);

#[pyfunction]
#[pyo3(signature = (document, position, start, frames, sample_rate, interval, tempo=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_lfo<'py>(
    py: Python<'py>,
    document: &str,
    position: Position,
    start: i64,
    frames: usize,
    sample_rate: i64,
    interval: i64,
    tempo: Option<&PreparedTempoMap>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
    let definition = codec::parse_generator(document, Format::Json, PreparationLimits::default())
        .map_err(invalid)?;
    let Body::Lfo(lfo) = definition.body() else {
        return Err(PyValueError::new_err("Expected an LFO definition"));
    };
    if interval <= 0 || !matches!(position.4, -1 | 1) {
        return Err(PyValueError::new_err("Invalid LFO interval or direction"));
    }
    let motion = if position.5 {
        Motion::Paused
    } else if position.4 == -1 {
        Motion::Reverse
    } else {
        Motion::Forward
    };
    let rational = |(n, d)| Rational::new(n, d).map_err(invalid);
    let anchor = lfo_block::Anchor {
        at: rational(position.0)?,
        coordinate: rational(position.1)?,
        age: rational(position.2)?,
        rate: rational(position.3)?,
    };
    if lfo.stopped_rate_hz().is_some() && (tempo.is_none() || motion != Motion::Forward) {
        return Err(PyValueError::new_err(
            "Stopped-rate transport LFO requires a host tempo map and forward motion",
        ));
    }
    let output = py
        .detach(|| {
            if let Some(tempo) = tempo.filter(|_| lfo.stopped_rate_hz().is_some()) {
                lfo_block::sample_transport_exact(
                    &definition,
                    anchor.at,
                    start,
                    frames,
                    sample_rate,
                    &tempo.0,
                )
            } else if definition.settings().clock() == Clock::Seconds && motion == Motion::Forward {
                lfo_block::sample(lfo, anchor, start, frames, sample_rate, interval)
            } else {
                lfo_block::sample_exact(
                    &definition,
                    anchor,
                    motion,
                    start,
                    frames,
                    sample_rate,
                    tempo.map(|map| &map.0),
                )
            }
        })
        .map_err(invalid)?;
    let output = Array2::from_shape_vec((frames, 2), output.into_flattened())
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}
