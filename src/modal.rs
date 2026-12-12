//! Independent, damped complex resonators. State is channel-major.
use crate::error::{NativeError, NativeResult};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::f64::consts::TAU;
use ufor::effects::modal::ModalBank;

#[derive(Clone)]
pub(crate) struct Bank {
    modes: Vec<[f64; 3]>,
    rate: f64,
    threshold: f64,
    floor: f64,
    controls: Option<(f64, f64)>,
    rotations: Vec<[f64; 3]>,
    pub(crate) states: Array2<f64>,
}

impl Bank {
    pub(crate) fn prepare(document: &str, channels: usize, rate: f64) -> PyResult<Self> {
        let bank: ModalBank =
            serde_json::from_str(document).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self::new(
            bank.modes()
                .iter()
                .map(|m| [m.frequency_hz, m.gain, m.decay_seconds])
                .collect(),
            channels,
            rate,
            bank.tail_threshold(),
            bank.state_floor(),
        )?)
    }

    pub(crate) fn new(
        modes: Vec<[f64; 3]>,
        channels: usize,
        rate: f64,
        threshold: f64,
        floor: f64,
    ) -> NativeResult<Self> {
        if !(1..=64).contains(&modes.len())
            || modes
                .iter()
                .any(|m| m[0] <= 0.0 || m[2] <= 0.0 || !m.iter().all(|v| v.is_finite()))
            || !(floor > 0.0 && floor < threshold && threshold.is_finite())
        {
            return Err(NativeError::Message("Invalid modal bank"));
        }
        Ok(Self {
            rotations: vec![[0.0; 3]; modes.len()],
            states: Array2::zeros((modes.len() * channels, 2)),
            modes,
            rate,
            threshold,
            floor,
            controls: None,
        })
    }

    pub(crate) fn same_definition(&self, other: &Self) -> bool {
        self.rate == other.rate
            && self.modes == other.modes
            && self.threshold == other.threshold
            && self.floor == other.floor
            && self.states.dim() == other.states.dim()
    }

    pub(crate) fn process(
        &mut self,
        audio: &mut [f64],
        controls: [f64; 3],
        ended: bool,
    ) -> NativeResult<bool> {
        let [cents, damping, mix] = controls;
        if !(0.0..=1.0).contains(&mix) || audio.len() * self.modes.len() != self.states.nrows() {
            return Err(NativeError::Message("Invalid modal mix or channels"));
        }
        if self.controls != Some((cents, damping)) {
            if !(-12700.0..=12700.0).contains(&cents) || !(0.0..=1.0).contains(&damping) {
                return Err(NativeError::Message("Invalid modal bank controls"));
            }
            let ratio = (cents / 1200.0).exp2();
            let loss = -1000.0_f64.ln() * 100.0_f64.powf(damping) / self.rate;
            for (rotation, mode) in self.rotations.iter_mut().zip(&self.modes) {
                let hz = mode[0] * ratio;
                let radius = (loss / mode[2]).exp();
                if radius >= 1.0 {
                    return Err(NativeError::Message("Unrepresentable modal decay"));
                }
                *rotation = if hz >= self.rate * 0.5 {
                    [0.0; 3]
                } else {
                    let (sin, cos) = (TAU * (hz / self.rate)).sin_cos();
                    [radius * cos, radius * sin, mode[1]]
                };
            }
            self.controls = Some((cents, damping));
        }
        let mut drained = ended;
        for (channel, sample) in audio.iter_mut().enumerate() {
            let mut wet = 0.0;
            for (i, &[cos, sin, gain]) in self.rotations.iter().enumerate() {
                let index = channel * self.modes.len() + i;
                let real = self.states[[index, 0]];
                let imag = self.states[[index, 1]];
                let mut x = cos * real - sin * imag + gain * *sample;
                let mut y = sin * real + cos * imag;
                let magnitude = x.hypot(y);
                if magnitude < self.floor {
                    x = 0.0;
                    y = 0.0;
                }
                drained &= magnitude < self.threshold;
                self.states[[index, 0]] = x;
                self.states[[index, 1]] = y;
                wet += x;
            }
            if !wet.is_finite() {
                return Err(NativeError::Message("Non-finite modal output"));
            }
            *sample = (1.0 - mix) * *sample + mix * wet;
        }
        Ok(drained)
    }
}

type RenderedModal<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, bool);

#[pyfunction]
pub(crate) fn render_modal<'py>(
    py: Python<'py>,
    document: &str,
    rate: f64,
    state: PyReadonlyArray2<'_, f64>,
    excitation: PyReadonlyArray2<'_, f64>,
    controls: PyReadonlyArray2<'_, f64>,
    active: usize,
) -> PyResult<RenderedModal<'py>> {
    let mut output = excitation.as_array().as_standard_layout().into_owned();
    let controls = controls.as_array().to_owned();
    if output.ncols() == 0
        || active > output.nrows()
        || controls.dim() != (output.nrows(), 3)
        || !rate.is_finite()
        || rate <= 0.0
    {
        return Err(PyValueError::new_err("Invalid modal buffers"));
    }
    let mut bank = Bank::prepare(document, output.ncols(), rate)?;
    if bank.states.dim() != state.as_array().dim()
        || !state.as_array().iter().all(|v| v.is_finite())
    {
        return Err(PyValueError::new_err("Invalid modal state"));
    }
    bank.states.assign(&state.as_array());
    let drained = py.detach(|| -> NativeResult<bool> {
        let mut drained = false;
        for (frame, mut row) in output.outer_iter_mut().enumerate() {
            if !drained {
                drained = bank.process(
                    row.as_slice_mut().expect("contiguous owned audio"),
                    [0, 1, 2].map(|i| controls[[frame, i]]),
                    frame >= active,
                )?;
            }
            if drained {
                row.fill(0.0);
            }
        }
        Ok(drained)
    })?;
    Ok((
        output.into_pyarray(py),
        bank.states.into_pyarray(py),
        drained,
    ))
}
