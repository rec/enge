//! Independent, damped complex resonators. State is channel-major.
use crate::error::{NativeError, NativeResult};
use numpy::ndarray::Array2;
use std::f64::consts::TAU;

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
        cents: f64,
        damping: f64,
        ended: bool,
    ) -> NativeResult<bool> {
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
            *sample = wet;
        }
        Ok(drained)
    }
}
