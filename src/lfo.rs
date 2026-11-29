//! Native offline sampling from a portable LFO definition and exact anchor.
use numpy::{IntoPyArray, PyArray2, ndarray::Array2};
use pyo3::{exceptions::PyValueError, prelude::*};
use ufor::codec::{self, Format};
use ufor::envelfo::{Body, Clock, PreparationLimits, lfo_block};
use ufor::number::Rational;

type Ratio = (i64, i64);

#[pyfunction]
pub(crate) fn render_lfo<'py>(
    py: Python<'py>,
    document: &str,
    anchor: (Ratio, Ratio, Ratio, Ratio),
    start: i64,
    frames: usize,
    sample_rate: i64,
    interval: i64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
    let definition = codec::parse_generator(document, Format::Json, PreparationLimits::default())
        .map_err(invalid)?;
    let Body::Lfo(lfo) = definition.body() else {
        return Err(PyValueError::new_err("Expected an LFO definition"));
    };
    if definition.settings().clock() != Clock::Seconds {
        return Err(PyValueError::new_err(
            "Block LFO rendering requires a seconds clock",
        ));
    }
    let rational = |(n, d)| Rational::new(n, d).map_err(invalid);
    let anchor = lfo_block::Anchor {
        at: rational(anchor.0)?,
        coordinate: rational(anchor.1)?,
        age: rational(anchor.2)?,
        rate: rational(anchor.3)?,
    };
    let output = py
        .detach(|| lfo_block::sample(lfo, anchor, start, frames, sample_rate, interval))
        .map_err(invalid)?;
    let output = Array2::from_shape_vec((frames, 2), output.into_flattened())
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}
