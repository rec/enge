use crate::error::{NativeError, NativeResult};
use numpy::ndarray::Array2;
use pyo3::{PyResult, exceptions::PyValueError};

use super::peak_follower_limiter::smooth;
use super::rectifier::{TAIL_THRESHOLD, downsample, upsample};

#[derive(Clone)]
pub(super) struct OversampledGate {
    pub(super) states: Array2<f64>,
    threshold: f32,
    poles: [f32; 3],
    hold: i32,
    held_right: Option<f32>,
}

impl OversampledGate {
    pub(super) fn new(
        channels: usize,
        threshold: f64,
        poles: [f64; 3],
        hold: f64,
        link: f64,
    ) -> PyResult<Self> {
        if !(0.0 < threshold && threshold <= 1.0)
            || poles.iter().any(|pole| !(0.0..=1.0).contains(pole))
            || !(0.0..=f64::from(i32::MAX)).contains(&hold)
            || hold.fract() != 0.0
            || !matches!(link, 0.0 | 1.0)
            || (link == 1.0 && channels != 2)
        {
            return Err(PyValueError::new_err("Invalid oversampled gate settings"));
        }
        Ok(Self {
            states: Array2::zeros((channels, 31)),
            threshold: threshold as f32,
            poles: poles.map(|pole| pole as f32),
            hold: hold as i32,
            held_right: (link == 1.0).then_some(0.0),
        })
    }

    pub(super) fn same_definition(&self, other: &Self) -> bool {
        self.threshold == other.threshold
            && self.poles == other.poles
            && self.hold == other.hold
            && self.states.raw_dim() == other.states.raw_dim()
            && self.held_right.is_some() == other.held_right.is_some()
    }

    pub(super) fn process(
        &mut self,
        wet: &mut [f64],
        ended: bool,
        callback_start: bool,
    ) -> NativeResult<bool> {
        let [attack, release, detector] = self.poles;
        if callback_start {
            if let Some(held) = &mut self.held_right {
                *held = (self.states[[1, 25]] as f32).abs();
            }
        }
        let mut gains = [0.0; 2];
        for (channel, (sample, mut row)) in wet.iter_mut().zip(self.states.rows_mut()).enumerate() {
            let memory = row
                .as_slice_mut()
                .expect("contiguous oversampled gate state");
            let oversamples = [memory[24], memory[25]];
            [memory[24], memory[25]] = upsample(*sample, &mut memory[..12]);
            let mut envelope = memory[27] as f32;
            let mut gain = memory[28] as f32;
            let mut opened = memory[29] != 0.0;
            let mut remaining = memory[30] as i32;
            let gated = std::array::from_fn(|index| {
                let value = oversamples[index] as f32;
                if self.held_right.is_some() && channel == 1 {
                    return f64::from(value * gains[index]);
                }
                envelope = smooth(
                    envelope,
                    value.abs() + self.held_right.unwrap_or(0.0),
                    detector,
                );
                let above_threshold = envelope > self.threshold;
                let edge_hold = if opened && !above_threshold {
                    self.hold
                } else {
                    0
                };
                remaining = edge_hold.max(remaining - 1);
                opened = above_threshold;
                let target = f32::from(u8::from(opened || remaining > 0));
                gain = smooth(gain, target, if gain > target { release } else { attack });
                gains[index] = gain;
                f64::from(value * gain)
            });
            let [even, odd] = gated;
            let decimated = downsample(even, odd, &mut memory[12..24]);
            if !decimated.is_finite() {
                return Err(NativeError::Message("Non-finite oversampled gate output"));
            }
            *sample = memory[26];
            memory[26] = decimated;
            memory[27..].copy_from_slice(&[
                f64::from(envelope),
                f64::from(gain),
                f64::from(u8::from(opened)),
                f64::from(remaining),
            ]);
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
