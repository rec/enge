//! Portable noise sources with shared filters and envelopes.
use crate::{envelope_amplitudes, envelope_spans, filters};
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use ufor::error::Error;
use ufor::noise::{brown_sample, pink_sample, white_sample};
use ufor::samples::source::NoiseDistribution;
use ufor::synth::NoiseKind;

type RenderedNoise<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray3<f64>>, f64);

fn sampler_sample(distribution: NoiseDistribution, peak: f64, key: u64, index: u64) -> f64 {
    let value = match distribution {
        NoiseDistribution::Uniform => white_sample(key, index),
        NoiseDistribution::SumOfFourUniforms => {
            let first = index.wrapping_mul(4);
            (0..4)
                .map(|draw| white_sample(key, first.wrapping_add(draw)))
                .sum::<f64>()
                * 0.25
        }
    };
    value * peak
}

pub(crate) fn sampler_frame(
    distribution: NoiseDistribution,
    peak: f64,
    key: u64,
    index: u64,
    output: &mut [f64],
) {
    let first = index.wrapping_mul(output.len() as u64);
    for (channel, sample) in output.iter_mut().enumerate() {
        *sample = sampler_sample(distribution, peak, key, first.wrapping_add(channel as u64));
    }
}

#[pyfunction]
pub(crate) fn sampler_noise_samples<'py>(
    py: Python<'py>,
    distribution: &str,
    peak: f64,
    key: u64,
    start: u64,
    count: usize,
    stereo: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let distribution = serde_json::from_value(serde_json::Value::String(distribution.into()))
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    if !(peak > 0.0 && peak <= 1.0) || start.checked_add(count.saturating_sub(1) as u64).is_none() {
        return Err(PyValueError::new_err("Invalid sampler noise range"));
    }
    let samples = py.detach(|| {
        let channels = 1 + usize::from(stereo);
        let mut samples = Array2::zeros((count, channels));
        for (frame, mut row) in samples.rows_mut().into_iter().enumerate() {
            sampler_frame(
                distribution,
                peak,
                key,
                start + frame as u64,
                row.as_slice_mut().expect("contiguous noise samples"),
            );
        }
        samples
    });
    Ok(samples.into_pyarray(py))
}

pub(crate) fn parse_kind(value: &str) -> PyResult<NoiseKind> {
    serde_json::from_value(serde_json::Value::String(value.to_owned()))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

pub(crate) fn sample(
    kind: NoiseKind,
    key: u64,
    index: u64,
    rate: f64,
    previous: &mut f64,
) -> Result<f64, Error> {
    Ok(match kind {
        NoiseKind::White => white_sample(key, index),
        NoiseKind::Pink => pink_sample(key, index),
        NoiseKind::Brown => {
            *previous = brown_sample(key, index, *previous, rate)?;
            *previous
        }
    })
}

#[pyfunction]
#[pyo3(signature = (key, start, rate, gains, envelope, routes, filter_inputs, filter_after_amplitude=false, *, noise="white", previous=0.0))]
#[allow(clippy::too_many_arguments)]
pub fn render_noise<'py>(
    py: Python<'py>,
    key: u64,
    start: u128,
    rate: f64,
    gains: PyReadonlyArray1<'py, f64>,
    envelope: PyReadonlyArray2<'py, f64>,
    routes: PyReadonlyArray1<'py, f64>,
    filter_inputs: filters::Inputs<'py>,
    filter_after_amplitude: bool,
    noise: &str,
    mut previous: f64,
) -> PyResult<RenderedNoise<'py>> {
    let kind = parse_kind(noise)?;
    let valid_previous = if kind == NoiseKind::Brown && start != 0 {
        (-1.0..=1.0).contains(&previous)
    } else {
        previous == 0.0
    };
    if !valid_previous {
        return Err(PyValueError::new_err("Invalid noise accumulator"));
    }
    let count = gains.len();
    let limit = 1_u128 << 64;
    if start > limit
        || count as u128 > limit - start
        || routes.is_empty()
        || gains.as_array().iter().any(|v| !v.is_finite() || *v < 0.0)
        || routes.as_array().iter().any(|v| !v.is_finite())
    {
        return Err(PyValueError::new_err(
            "Invalid noise buffers or exhausted counter",
        ));
    }
    let gains: Vec<f64> = gains.as_array().iter().copied().collect();
    let routes: Vec<f64> = routes.as_array().iter().copied().collect();
    let spans = envelope_spans(envelope, count)?;
    let mut bank = filters::FilterBank::new(Some(filter_inputs), rate, count, 1)?;
    let (audio, memory, previous) = py.detach(move || -> PyResult<_> {
        let amplitudes = envelope_amplitudes(&spans, count);
        let mut audio = Array2::zeros((count, routes.len()));
        for i in 0..count {
            let index = (start + i as u128) as u64;
            let mut source = [sample(kind, key, index, rate, &mut previous)
                .map_err(|error| PyValueError::new_err(error.to_string()))?];
            let gain = amplitudes[i] * gains[i];
            if filter_after_amplitude {
                source[0] *= gain;
            }
            bank.process(i, &mut source)?;
            for (j, route) in routes.iter().enumerate() {
                audio[[i, j]] = (if filter_after_amplitude {
                    source[0]
                } else {
                    source[0] * gain
                }) * route;
            }
        }
        if audio.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("Non-finite noise output"));
        }
        Ok((audio, bank.states, previous))
    })?;
    Ok((audio.into_pyarray(py), memory.into_pyarray(py), previous))
}
