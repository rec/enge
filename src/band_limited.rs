//! Shared harmonic tables for pitched generated sampler sources.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;
use ufor::oscillator::advance_phase;
use ufor::samples::source::BandLimitedWaveform;

const TABLE_POINTS: usize = 2048;
const PHASE_MASK: usize = TABLE_POINTS - 1;
const TABLE_COUNT: usize = 9;
const MAX_HARMONICS: usize = 1 << (TABLE_COUNT - 1);
type RenderedBlock<'py> = (Bound<'py, PyArray1<f64>>, (f64, f64));

pub(crate) struct Bank {
    pub waveform: BandLimitedWaveform,
    tables: [Vec<f64>; TABLE_COUNT],
}

impl Bank {
    pub(crate) fn prepare(waveform: BandLimitedWaveform) -> &'static Self {
        static TRIANGLE: OnceLock<Bank> = OnceLock::new();
        static SQUARE: OnceLock<Bank> = OnceLock::new();
        static SAW: OnceLock<Bank> = OnceLock::new();
        let bank = match waveform {
            BandLimitedWaveform::Triangle => &TRIANGLE,
            BandLimitedWaveform::Square => &SQUARE,
            BandLimitedWaveform::Saw => &SAW,
        };
        bank.get_or_init(|| Self::build(waveform))
    }

    fn build(waveform: BandLimitedWaveform) -> Self {
        let mut table = vec![0.0; TABLE_POINTS];
        let mut tables = std::array::from_fn(|_| Vec::new());
        for harmonic in 1..=MAX_HARMONICS {
            let n = harmonic as f64;
            let gain = match waveform {
                BandLimitedWaveform::Triangle if harmonic % 2 == 1 => {
                    let sign = if harmonic % 4 == 1 { 1.0 } else { -1.0 };
                    sign * 8.0 / (PI * PI * n * n)
                }
                BandLimitedWaveform::Square if harmonic % 2 == 1 => 4.0 / (PI * n),
                BandLimitedWaveform::Saw => {
                    let sign = if harmonic % 2 == 1 { 1.0 } else { -1.0 };
                    sign * 2.0 / (PI * n)
                }
                _ => 0.0,
            };
            if gain != 0.0 {
                for (i, value) in table.iter_mut().enumerate() {
                    *value += gain * (TAU * n * i as f64 / TABLE_POINTS as f64).sin();
                }
            }
            if harmonic.is_power_of_two() {
                tables[harmonic.ilog2() as usize] = table.clone();
            }
        }
        Self { waveform, tables }
    }

    pub(crate) fn sample(&self, phase: &mut (f64, f64), frequency: f64, rate: f64) -> f64 {
        let position = (phase.0 / rate) * TABLE_POINTS as f64;
        *phase = advance_phase(phase.0, phase.1, frequency, rate);
        let allowance = (0.5 * rate) / frequency.abs();
        if allowance <= 1.0 {
            return 0.0;
        }
        let index = (allowance.min(MAX_HARMONICS as f64) as usize).ilog2() as usize;
        let partials = (1 << index) as f64;
        let weight = ((allowance / partials - 1.0) * 4.0).min(1.0);
        let richer = interpolate(&self.tables[index], position);
        if weight == 1.0 {
            return richer;
        }
        let leaner = if index > 0 {
            interpolate(&self.tables[index - 1], position)
        } else {
            0.0
        };
        leaner + weight * (richer - leaner)
    }
}

fn interpolate(table: &[f64], position: f64) -> f64 {
    let i = position as usize;
    let t = position - i as f64;
    let before = table[i.wrapping_sub(1) & PHASE_MASK];
    let current = table[i & PHASE_MASK];
    let after = table[(i + 1) & PHASE_MASK];
    let next = table[(i + 2) & PHASE_MASK];
    let a = 0.5 * (3.0 * (current - after) + next - before);
    let b = before - 2.5 * current + 2.0 * after - 0.5 * next;
    let c = 0.5 * (after - before);
    ((a * t + b) * t + c) * t + current
}

#[pyfunction]
#[pyo3(signature = (waveform, phase, frequencies, sample_rate, *, signed=false))]
pub(crate) fn band_limited_samples<'py>(
    py: Python<'py>,
    waveform: &str,
    mut phase: (f64, f64),
    frequencies: PyReadonlyArray1<'_, f64>,
    sample_rate: i64,
    signed: bool,
) -> PyResult<RenderedBlock<'py>> {
    let waveform = match waveform {
        "triangle" => BandLimitedWaveform::Triangle,
        "square" => BandLimitedWaveform::Square,
        "saw" => BandLimitedWaveform::Saw,
        _ => {
            return Err(PyValueError::new_err(
                "Invalid band-limited sample waveform",
            ));
        }
    };
    let rate = sample_rate as f64;
    if rate <= 0.0 || !(0.0..=rate).contains(&phase.0) || !phase.1.is_finite() {
        return Err(PyValueError::new_err("Invalid band-limited sample phase"));
    }
    let bank = Bank::prepare(waveform);
    let values = frequencies
        .as_array()
        .iter()
        .map(|&frequency| {
            if !frequency.is_finite() || (!signed && frequency <= 0.0) {
                return Err(PyValueError::new_err(if signed {
                    "Generated FM carrier frequencies must be finite"
                } else {
                    "Generated band-limited frequencies must be positive and finite"
                }));
            }
            Ok(bank.sample(&mut phase, frequency, rate))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok((values.into_pyarray(py), phase))
}
