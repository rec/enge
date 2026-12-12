use crate::error::{NativeError, NativeResult};
use numpy::ndarray::Array2;
use pyo3::{PyResult, exceptions::PyValueError};

use super::rectifier::{TAIL_THRESHOLD, downsample, upsample};

#[derive(Clone)]
pub(super) struct OversampledCompressor {
    pub(super) states: Array2<f64>,
    settings: [f32; 6],
    held_right: Option<f32>,
}

impl OversampledCompressor {
    pub(super) fn new(channels: usize, settings: [f64; 6], link: f64) -> PyResult<Self> {
        let [threshold, gain, reduction, attack, release, gain_pole] = settings;
        let valid = (-100.0..=0.0).contains(&threshold)
            && 0.0 < gain
            && gain <= 100_000.0
            && (-1.0..=0.0).contains(&reduction)
            && (link == 0.0 || (link == 1.0 && channels == 2))
            && [attack, release, gain_pole]
                .iter()
                .all(|pole| (0.0..=1.0).contains(pole));
        if !valid {
            return Err(PyValueError::new_err(
                "Invalid oversampled compressor settings",
            ));
        }
        Ok(Self {
            states: Array2::zeros((channels, 29)),
            settings: settings.map(|setting| setting as f32),
            held_right: (link == 1.0).then_some(0.0),
        })
    }

    pub(super) fn same_definition(&self, other: &Self) -> bool {
        self.settings == other.settings
            && self.states.raw_dim() == other.states.raw_dim()
            && self.held_right.is_some() == other.held_right.is_some()
    }

    pub(super) fn process(
        &mut self,
        wet: &mut [f64],
        ended: bool,
        callback_start: bool,
    ) -> NativeResult<bool> {
        let [threshold, input_gain, reduction, attack, release, gain_pole] = self.settings;
        if callback_start {
            if let Some(held) = &mut self.held_right {
                *held = (self.states[[1, 25]] as f32 * input_gain).abs();
            }
        }
        let mut gains = [0.0; 2];
        for (channel, (sample, mut row)) in wet.iter_mut().zip(self.states.rows_mut()).enumerate() {
            let memory = row
                .as_slice_mut()
                .expect("contiguous oversampled compressor state");
            let oversamples = [memory[24], memory[25]];
            [memory[24], memory[25]] = upsample(*sample, &mut memory[..12]);
            let mut envelope = memory[27] as f32;
            let mut gain_db = memory[28] as f32;
            let compressed = std::array::from_fn(|index| {
                let value = oversamples[index];
                let driven = value as f32 * input_gain;
                if self.held_right.is_some() && channel == 1 {
                    return f64::from(driven * gains[index]);
                }
                let magnitude = driven.abs() + self.held_right.unwrap_or(0.0);
                let pole = if envelope > magnitude {
                    release
                } else {
                    attack
                };
                envelope = pole.mul_add(envelope - magnitude, magnitude);
                let excess = 20.0_f32.mul_add(envelope.log10(), -threshold).max(0.0);
                gain_db = reduction.mul_add(excess, gain_db * gain_pole);
                gains[index] = 10.0_f32.powf(gain_db * 0.05);
                f64::from(driven * gains[index])
            });
            let [even, odd] = compressed;
            let decimated = downsample(even, odd, &mut memory[12..24]);
            if !decimated.is_finite() {
                return Err(NativeError::Message(
                    "Non-finite oversampled compressor output",
                ));
            }
            *sample = memory[26];
            memory[26] = decimated;
            memory[27..].copy_from_slice(&[f64::from(envelope), f64::from(gain_db)]);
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
