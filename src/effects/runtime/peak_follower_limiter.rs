use crate::error::{NativeError, NativeResult};
use numpy::ndarray::Array2;
use pyo3::{PyResult, exceptions::PyValueError};

use super::rectifier::{TAIL_THRESHOLD, downsample, upsample};

#[derive(Clone)]
pub(super) struct PeakFollowerLimiter {
    pub(super) states: Array2<f64>,
    poles: [f32; 3],
}

impl PeakFollowerLimiter {
    pub(super) fn new(channels: usize, poles: [f64; 3]) -> PyResult<Self> {
        if poles.iter().any(|pole| !(0.0..=1.0).contains(pole)) {
            return Err(PyValueError::new_err(
                "Invalid peak follower limiter coefficients",
            ));
        }
        Ok(Self {
            states: Array2::zeros((channels, 30)),
            poles: poles.map(|pole| pole as f32),
        })
    }

    pub(super) fn same_definition(&self, other: &Self) -> bool {
        self.poles == other.poles && self.states.raw_dim() == other.states.raw_dim()
    }

    pub(super) fn process(&mut self, wet: &mut [f64], ended: bool) -> NativeResult<bool> {
        for (sample, mut row) in wet.iter_mut().zip(self.states.rows_mut()) {
            let memory = row.as_slice_mut().expect("contiguous limiter state");
            let oversamples = [memory[24], memory[25]];
            [memory[24], memory[25]] = upsample(*sample, &mut memory[..12]);
            let mut peak = memory[27] as f32;
            let mut envelope = memory[28] as f32;
            let mut gain = memory[29] as f32;
            let [even, odd] = oversamples.map(|value| {
                let value = value as f32;
                let magnitude = value.abs();
                peak = magnitude.max(smooth(peak, magnitude, self.poles[0]));
                envelope = smooth(envelope, peak, self.poles[1]);
                gain = smooth(gain, 1.0 / envelope.max(1.0), self.poles[2]);
                f64::from(value * gain)
            });
            let decimated = downsample(even, odd, &mut memory[12..24]);
            if !decimated.is_finite() {
                return Err(NativeError::Message(
                    "Non-finite peak follower limiter output",
                ));
            }
            *sample = memory[26];
            memory[26] = decimated;
            memory[27..].copy_from_slice(&[f64::from(peak), f64::from(envelope), f64::from(gain)]);
        }
        Ok(ended
            && wet.iter().all(|v| v.abs() < TAIL_THRESHOLD)
            && self
                .states
                .rows()
                .into_iter()
                .all(|row| row.iter().take(27).all(|v| v.abs() < TAIL_THRESHOLD)))
    }
}

pub(super) fn smooth(previous: f32, target: f32, pole: f32) -> f32 {
    target.mul_add(1.0 - pole, previous * pole)
}
