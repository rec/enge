//! LoFi quantization and clocked holds with two independent downsamplers.

use super::rectifier::downsample;
use crate::error::{NativeError, NativeResult};
use numpy::ndarray::Array2;

const TAIL_THRESHOLD: f64 = 1e-12;

#[derive(Clone)]
pub(super) struct Lofi {
    pub(super) states: Array2<f64>,
    steps: f32,
    inverse: f32,
    advance: f32,
}

impl Lofi {
    pub(super) fn new(
        channels: usize,
        bit_reduction: f64,
        decimation: f64,
        rate: f64,
    ) -> NativeResult<Self> {
        if !(0.0..=100.0).contains(&bit_reduction) || !(0.0..=100.0).contains(&decimation) {
            return Err(NativeError::Message("Invalid LoFi depths"));
        }
        let bit_reduction = bit_reduction as f32;
        let decimation = decimation as f32;
        let steps = if bit_reduction == 0.0 {
            0.0
        } else {
            (1.0 + (100.0 - bit_reduction)) * 0.75
        };
        let mut advance = 0.0;
        if decimation != 0.0 {
            let scale = 0.000_131_329_8_f32;
            let duration = 1.289_079_f32.powf(0.138_414_1_f32 * decimation) * scale - scale;
            advance = (1.0 / rate as f32) / duration;
            if !(0.0 < advance && advance < i32::MAX as f32) {
                return Err(NativeError::Message(
                    "LoFi decimation clock increment is out of range",
                ));
            }
        }
        Ok(Self {
            states: Array2::zeros((channels, 29)),
            steps,
            inverse: if steps == 0.0 { 0.0 } else { steps.recip() },
            advance,
        })
    }

    pub(super) fn same_capacity(&self, other: &Self) -> bool {
        self.states.raw_dim() == other.states.raw_dim()
            && self.steps == other.steps
            && self.advance == other.advance
    }

    pub(super) fn process(&mut self, wet: &mut [f64], ended: bool) -> NativeResult<bool> {
        if self.steps == 0.0 && self.advance == 0.0 {
            return Ok(ended);
        }
        for (sample, mut row) in wet.iter_mut().zip(self.states.rows_mut()) {
            let state = row.as_slice_mut().expect("contiguous LoFi state");
            let mut value = *sample as f32;
            if self.steps != 0.0 {
                let rounded = (0.5 + (value * self.steps).abs()).trunc();
                value = hold(rounded.copysign(value) * self.inverse, &mut state[..14]) as f32;
            }
            if self.advance != 0.0 {
                let phase = state[28] as f32 + self.advance;
                let held = if phase > 1.0 { value } else { state[26] as f32 };
                state[28] = f64::from(phase.fract());
                value = hold(held, &mut state[14..28]) as f32;
            }
            if !value.is_finite() {
                return Err(NativeError::Message("Non-finite LoFi output"));
            }
            *sample = f64::from(value);
        }
        Ok(ended
            && wet.iter().all(|v| v.abs() < TAIL_THRESHOLD)
            && self
                .states
                .rows()
                .into_iter()
                .all(|row| row.iter().take(28).all(|v| v.abs() < TAIL_THRESHOLD)))
    }
}

fn hold(sample: f32, state: &mut [f64]) -> f64 {
    let midpoint = f64::from((sample + state[12] as f32) * 0.5);
    let next = downsample(midpoint, f64::from(sample), &mut state[..12]);
    let output = state[13];
    state[12] = f64::from(sample);
    state[13] = next;
    output
}
