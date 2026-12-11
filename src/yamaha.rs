use crate::performance::{prepare_dx7_algorithm, prepare_tx81z_algorithm};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type RenderedOperators<'py> = (Bound<'py, PyArray2<f64>>, [i64; 2]);
type RenderedDx7<'py> = (Bound<'py, PyArray2<f64>>, [i64; 6], [i64; 2]);
type EnvelopeParameters = ([u8; 4], u16, u8);
type EnvelopeState = (u16, u8);
type RenderedEnvelopes<'py> = (Bound<'py, PyArray2<i64>>, [EnvelopeState; 4]);

#[pyfunction]
pub(crate) fn clock_tx81z_envelope(
    parameters: EnvelopeParameters,
    mut state: EnvelopeState,
    counter: u32,
) -> PyResult<EnvelopeState> {
    validate_envelope(parameters, state)?;
    clock_envelope(parameters, &mut state, counter);
    Ok(state)
}

#[pyfunction]
pub(crate) fn render_tx81z_envelopes<'py>(
    py: Python<'py>,
    parameters: [EnvelopeParameters; 4],
    mut states: [EnvelopeState; 4],
    mut counter: u32,
    boundaries: PyReadonlyArray1<'py, u64>,
) -> PyResult<RenderedEnvelopes<'py>> {
    for (config, state) in parameters.into_iter().zip(states) {
        validate_envelope(config, state)?;
    }
    let boundaries = boundaries.as_array();
    let mut output = numpy::ndarray::Array2::zeros((boundaries.len() + 1, 4));
    for (value, (attenuation, _)) in output.row_mut(0).iter_mut().zip(states) {
        *value = i64::from(attenuation);
    }
    let mut previous = 0;
    for (mut row, &boundary) in output.rows_mut().into_iter().skip(1).zip(boundaries) {
        if boundary < previous {
            return Err(PyValueError::new_err(
                "TX81Z envelope boundaries must be ordered",
            ));
        }
        for _ in previous..boundary {
            counter = counter.wrapping_add(1);
            for (config, state) in parameters.into_iter().zip(&mut states) {
                clock_envelope(config, state, counter);
            }
        }
        for (value, (attenuation, _)) in row.iter_mut().zip(states) {
            *value = i64::from(attenuation);
        }
        previous = boundary;
    }
    Ok((output.into_pyarray(py), states))
}

fn validate_envelope(
    (rates, sustain, reverb_rate): EnvelopeParameters,
    (attenuation, stage): EnvelopeState,
) -> PyResult<()> {
    if rates.iter().any(|&rate| rate > 63)
        || sustain > 1023
        || reverb_rate > 63
        || attenuation > 1023
        || stage > 4
    {
        return Err(PyValueError::new_err("Invalid TX81Z envelope"));
    }
    Ok(())
}

fn clock_envelope(
    (rates, sustain, reverb_rate): EnvelopeParameters,
    (attenuation, stage): &mut EnvelopeState,
    counter: u32,
) {
    if *stage == 0 && *attenuation == 0 {
        *stage = 1;
    }
    if *stage == 1 && *attenuation >= sustain {
        *stage = 2;
    }
    let rate = if *stage == 4 {
        reverb_rate
    } else {
        rates[usize::from(*stage)]
    };
    let shift = rate >> 2;
    let scaled = counter << shift;
    if scaled & 2047 != 0 {
        return;
    }
    let index = (scaled >> shift.max(11)) & 7;
    let increment = ((TX81Z_ENVELOPE_INCREMENTS[usize::from(rate)] >> (4 * index)) & 15) as u16;
    if *stage == 0 {
        if rate < 62 {
            let level = i32::from(*attenuation);
            *attenuation = (level + ((!level * i32::from(increment)) >> 4)) as u16;
        }
    } else {
        *attenuation = (*attenuation + increment).min(1023);
        if *stage == 3 && reverb_rate != 0 && *attenuation >= 192 {
            *stage = 4;
        }
    }
}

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

// OPZ attenuation increments reported by ymfm, ymfm_fm.ipp.
// Each hexadecimal nibble gives one step in the eight-counter sequence.
const TX81Z_ENVELOPE_INCREMENTS: [u32; 64] = [
    0x0000_0000,
    0x0000_0000,
    0x1010_1010,
    0x1010_1010,
    0x1010_1010,
    0x1010_1010,
    0x1110_1110,
    0x1110_1110,
    0x1010_1010,
    0x1011_1010,
    0x1110_1110,
    0x1111_1110,
    0x1010_1010,
    0x1011_1010,
    0x1110_1110,
    0x1111_1110,
    0x1010_1010,
    0x1011_1010,
    0x1110_1110,
    0x1111_1110,
    0x1010_1010,
    0x1011_1010,
    0x1110_1110,
    0x1111_1110,
    0x1010_1010,
    0x1011_1010,
    0x1110_1110,
    0x1111_1110,
    0x1010_1010,
    0x1011_1010,
    0x1110_1110,
    0x1111_1110,
    0x1010_1010,
    0x1011_1010,
    0x1110_1110,
    0x1111_1110,
    0x1010_1010,
    0x1011_1010,
    0x1110_1110,
    0x1111_1110,
    0x1010_1010,
    0x1011_1010,
    0x1110_1110,
    0x1111_1110,
    0x1010_1010,
    0x1011_1010,
    0x1110_1110,
    0x1111_1110,
    0x1111_1111,
    0x2111_2111,
    0x2121_2121,
    0x2221_2221,
    0x2222_2222,
    0x4222_4222,
    0x4242_4242,
    0x4442_4442,
    0x4444_4444,
    0x8444_8444,
    0x8484_8484,
    0x8884_8884,
    0x8888_8888,
    0x8888_8888,
    0x8888_8888,
    0x8888_8888,
];
