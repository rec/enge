use crate::performance::{prepare_dx7_algorithm, prepare_tx81z_algorithm};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type RenderedOperators<'py> = (Bound<'py, PyArray2<f64>>, [i64; 2]);
type RenderedDx7<'py> = (Bound<'py, PyArray2<f64>>, [i64; 6], [i64; 2]);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_dx7_operators<'py>(
    py: Python<'py>,
    algorithm: u8,
    steps: PyReadonlyArray2<'py, i64>,
    attenuation: PyReadonlyArray2<'py, i64>,
    log_sine: PyReadonlyArray1<'py, u16>,
    power: PyReadonlyArray1<'py, u16>,
    mut phases: [i64; 6],
    mut history: [i64; 2],
    feedback: u8,
) -> PyResult<RenderedDx7<'py>> {
    let frames = steps.shape()[0];
    if steps.shape() != [frames, 6]
        || attenuation.shape() != steps.shape()
        || log_sine.shape() != [1024]
        || power.shape() != [1024]
        || feedback > 7
    {
        return Err(PyValueError::new_err("Invalid DX7 operator block"));
    }
    let (order, sources, carriers, (feedback_source, feedback_destination)) =
        prepare_dx7_algorithm(algorithm)?;
    // The provisional Mk I model uses quarter-strength feedback on these routes.
    let feedback_shift = 9 - feedback
        + if matches!(algorithm, 4 | 6 | 32) {
            2
        } else {
            0
        };
    let steps = steps.as_array();
    let attenuation = attenuation.as_array();
    let log_sine = log_sine.as_array();
    let power = power.as_array();
    let mut output = numpy::ndarray::Array2::zeros((frames, 1));
    for (frame, (steps, attenuation)) in
        steps.rows().into_iter().zip(attenuation.rows()).enumerate()
    {
        let mut values = [0_i64; 6];
        for operator in order {
            let mut modulation = sources[operator].iter().map(|&i| values[i]).sum::<i64>();
            if operator == feedback_destination && feedback != 0 {
                modulation += history[0].wrapping_add(history[1]) >> feedback_shift;
            }
            if attenuation[operator] > 16284 {
                continue;
            }
            let position = (phases[operator].wrapping_add(modulation) >> 12) & 4095;
            let index = (position & 1023) as usize;
            let index = if position & 1024 == 0 {
                index
            } else {
                1023 - index
            };
            let level = i64::from(log_sine[index]) + attenuation[operator].max(0);
            let magnitude = (4096 + i64::from(power[1023 - (level & 1023) as usize]))
                .checked_shr((level >> 10) as u32)
                .unwrap_or(0);
            values[operator] = 8192
                * if position & 2048 == 0 {
                    magnitude
                } else {
                    -magnitude - 1
                };
        }
        output[[frame, 0]] = carriers.iter().map(|&i| values[i]).sum::<i64>() as f64 / 16777216.0;
        history = [history[1], values[feedback_source]];
        for (phase, step) in phases.iter_mut().zip(steps) {
            *phase = phase.wrapping_add(*step) & ((1 << 24) - 1);
        }
    }
    Ok((output.into_pyarray(py), phases, history))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_tx81z_operators<'py>(
    py: Python<'py>,
    algorithm: u8,
    phases: PyReadonlyArray2<'py, i64>,
    attenuation: PyReadonlyArray2<'py, i64>,
    waveforms: PyReadonlyArray2<'py, u16>,
    power: PyReadonlyArray1<'py, u16>,
    mut history: [i64; 2],
    feedback: u8,
) -> PyResult<RenderedOperators<'py>> {
    let frames = phases.shape()[0];
    if phases.shape() != [frames, 4]
        || attenuation.shape() != phases.shape()
        || waveforms.shape() != [4, 1024]
        || power.shape() != [256]
        || feedback > 7
    {
        return Err(PyValueError::new_err("Invalid TX81Z operator block"));
    }
    let (order, sources, carriers, feedback_operator) = prepare_tx81z_algorithm(algorithm)?;
    let phases = phases.as_array();
    let attenuation = attenuation.as_array();
    let waveforms = waveforms.as_array();
    let power = power.as_array();
    let mut output = numpy::ndarray::Array2::zeros((frames, 1));
    for (frame, (phases, attenuation)) in phases
        .rows()
        .into_iter()
        .zip(attenuation.rows())
        .enumerate()
    {
        let mut values = [0_i64; 4];
        for operator in order {
            let mut modulation = sources[operator].iter().map(|&i| values[i]).sum::<i64>() >> 1;
            if operator == feedback_operator && feedback != 0 {
                modulation += history[0].wrapping_add(history[1]) >> (10 - feedback);
            }
            let phase = ((phases[operator] >> 10).wrapping_add(modulation) & 1023) as usize;
            let entry = waveforms[[operator, phase]];
            let level = i64::from(entry & 32767) + 4 * attenuation[operator].clamp(0, 4096);
            let value = i64::from(power[(level & 255) as usize])
                .checked_shr((level >> 8) as u32)
                .unwrap_or(0);
            values[operator] = if entry & 32768 == 0 { value } else { -value };
        }
        output[[frame, 0]] = carriers.iter().map(|&i| values[i]).sum::<i64>() as f64 / 8192.0;
        history = [history[1], values[feedback_operator]];
    }
    Ok((output.into_pyarray(py), history))
}
