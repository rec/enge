use crate::performance::prepare_tx81z_algorithm;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type RenderedOperators<'py> = (Bound<'py, PyArray2<f64>>, [i64; 2]);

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
