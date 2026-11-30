//! Evaluate prepared modulation declarations against offline source arrays.

use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use std::collections::BTreeMap;
use ufor::{
    codec::{self, Format},
    modulation::{Modulation, PreparedEvaluation, SourceValue},
};

type SourceArrays<'py> = BTreeMap<String, PyReadonlyArray2<'py, f64>>;
type BaseArrays<'py> = BTreeMap<(String, String), PyReadonlyArray1<'py, f64>>;
type RouteScales<'py> = BTreeMap<String, PyReadonlyArray1<'py, f64>>;

#[pyclass(frozen)]
pub(crate) struct PreparedModulation(PreparedEvaluation<Modulation>);

#[pymethods]
impl PreparedModulation {
    #[new]
    fn new(document: &str) -> PyResult<Self> {
        let definition = codec::parse_modulation(document, Format::Json)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self(PreparedEvaluation::new(definition)))
    }

    #[pyo3(signature = (signals, frames, defaults=None, *, route_scales=None))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        signals: SourceArrays<'py>,
        frames: usize,
        defaults: Option<BaseArrays<'py>>,
        route_scales: Option<RouteScales<'py>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let definition = self.0.definition();
        let mut source_arrays = vec![None; definition.sources().len()];
        for (name, signal) in &signals {
            let index = self.0.source_index(name).ok_or_else(|| {
                PyValueError::new_err(format!("Unknown modulation source {name}"))
            })?;
            if signal.shape() != [frames, 2] {
                return Err(PyValueError::new_err(format!(
                    "Invalid modulation signal {name}"
                )));
            }
            source_arrays[index] = Some(signal.as_array());
        }
        for route in definition.routes() {
            if !signals.contains_key(route.source().as_str()) {
                return Err(PyValueError::new_err(format!(
                    "missing modulation source {}",
                    route.source().as_str()
                )));
            }
        }
        let mut base_arrays = vec![None; definition.parameters().len()];
        if let Some(defaults) = &defaults {
            for ((name, parameter), values) in defaults {
                let index = self.0.parameter_index(name, parameter).ok_or_else(|| {
                    PyValueError::new_err(format!("Unknown modulation base {name}.{parameter}"))
                })?;
                if values.shape() != [frames] {
                    return Err(PyValueError::new_err(format!(
                        "Invalid modulation base {name}.{parameter}"
                    )));
                }
                base_arrays[index] = Some(values.as_array());
            }
        }
        let mut sources = vec![None; source_arrays.len()];
        let mut bases = vec![None; base_arrays.len()];
        let mut route_arrays = Vec::new();
        if let Some(scales) = route_scales.as_ref().filter(|scales| !scales.is_empty()) {
            route_arrays.resize(definition.routes().len(), None);
            for (index, route) in definition.routes().iter().enumerate() {
                let name = route.name().as_str();
                let Some(values) = scales.get(name) else {
                    continue;
                };
                if values.shape() != [frames] {
                    return Err(PyValueError::new_err(format!(
                        "Invalid modulation route scale {name}"
                    )));
                }
                route_arrays[index] = Some(values.as_array());
            }
            if route_arrays.iter().flatten().count() != scales.len() {
                return Err(PyValueError::new_err(
                    "Route scale references an unknown route",
                ));
            }
        }
        let mut scales = vec![None; route_arrays.len()];
        let mut values = vec![0.0; bases.len()];
        let mut partials = vec![0.0; self.0.scratch_len()];
        let mut output: Vec<_> = (0..bases.len())
            .map(|_| Vec::with_capacity(frames))
            .collect();
        for frame in 0..frames {
            for (index, signal) in source_arrays.iter().enumerate() {
                if let Some(signal) = signal {
                    let value = signal[[frame, 0]];
                    let weight = signal[[frame, 1]];
                    let name = definition.sources()[index].name().as_str();
                    if !value.is_finite() || !weight.is_finite() {
                        return Err(PyValueError::new_err(format!(
                            "Invalid modulation signal {name}"
                        )));
                    }
                    sources[index] = Some(SourceValue::new(value, weight).map_err(|_| {
                        PyValueError::new_err(format!("Invalid modulation weight {name}"))
                    })?);
                }
            }
            for (base, signal) in bases.iter_mut().zip(&base_arrays) {
                *base = signal.as_ref().map(|signal| signal[frame]);
            }
            for (scale, signal) in scales.iter_mut().zip(&route_arrays) {
                *scale = signal.as_ref().map(|signal| signal[frame]);
            }
            self.0
                .evaluate_frame_scaled(&sources, &scales, &bases, &mut values, &mut partials)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            for (series, value) in output.iter_mut().zip(&values) {
                series.push(*value);
            }
        }
        let result = PyDict::new(py);
        for (parameter, values) in definition.parameters().iter().zip(output) {
            let target = parameter.target();
            result.set_item(
                (target.name().as_str(), target.parameter().as_str()),
                values.into_pyarray(py),
            )?;
        }
        Ok(result)
    }
}
