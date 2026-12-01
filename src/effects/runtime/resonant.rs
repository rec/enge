//! Fixed-tuning input-excited resonance with passive scalar feedback.

use super::highpass::Highpass;
use crate::error::{NativeError, NativeResult};
use numpy::ndarray::Array2;
use ufor::effects::resonant_delay;

#[derive(Clone)]
pub(super) struct ResonantDelay {
    pub(super) history: Array2<f64>,
    pub(super) write: usize,
    pub(super) tuning: Highpass,
    pub(super) damping: Highpass,
    pub(super) non_silent: usize,
    frequency: f64,
    cutoff: f64,
    coefficient: f64,
    state_floor: f64,
}

impl ResonantDelay {
    pub(super) fn new(
        frequency: f64,
        cutoff: f64,
        rate: f64,
        channels: usize,
        state_floor: f64,
    ) -> NativeResult<Self> {
        let (frames, coefficient) = resonant_delay::tuning(frequency, cutoff, rate)
            .map_err(|_| NativeError::Message("Invalid or unrepresentable resonant tuning"))?;
        let frames = isize::try_from(frames)
            .map_err(|_| NativeError::Message("Unrepresentable resonant delay capacity"))?
            as usize;
        Ok(Self {
            history: Array2::zeros((frames, channels)),
            write: 0,
            tuning: Highpass::new(channels, state_floor),
            damping: Highpass::new(channels, state_floor),
            non_silent: 0,
            frequency,
            cutoff,
            coefficient,
            state_floor,
        })
    }

    pub(super) fn same_capacity(&self, other: &Self) -> bool {
        self.history.raw_dim() == other.history.raw_dim()
            && self.frequency == other.frequency
            && self.cutoff == other.cutoff
            && self.coefficient == other.coefficient
            && self.state_floor == other.state_floor
    }

    pub(super) fn drained(&self, threshold: f64) -> bool {
        self.non_silent == 0
            && self
                .tuning
                .memory
                .iter()
                .chain(&self.damping.memory)
                .all(|v| v.abs() < threshold)
    }

    pub(super) fn process(
        &mut self,
        dry: &[f64],
        wet: &mut [f64],
        filtered: &mut [f64],
        decay: f64,
        rate: f64,
        threshold: f64,
    ) -> NativeResult<()> {
        let gain = loss(self.frequency, decay)?;
        for (channel, value) in wet.iter_mut().enumerate() {
            *value = self.history[[self.write, channel]];
        }
        self.tuning.process_allpass(wet, self.coefficient)?;
        filtered.copy_from_slice(wet);
        self.damping.process(filtered, self.cutoff, rate)?;
        for channel in 0..wet.len() {
            let stored = dry[channel] + gain * (wet[channel] - filtered[channel]);
            if !stored.is_finite() {
                return Err(NativeError::Message("Non-finite resonant feedback"));
            }
            let stored = if stored.abs() < self.state_floor {
                0.0
            } else {
                stored
            };
            self.non_silent -= usize::from(self.history[[self.write, channel]].abs() >= threshold);
            self.non_silent += usize::from(stored.abs() >= threshold);
            self.history[[self.write, channel]] = stored;
        }
        self.write = (self.write + 1) % self.history.nrows();
        Ok(())
    }
}

pub(super) fn loss(frequency: f64, decay: f64) -> NativeResult<f64> {
    resonant_delay::loss(frequency, decay).map_err(|_| {
        NativeError::Message(if decay.is_finite() && decay > 0.0 {
            "Unrepresentable resonant decay"
        } else {
            "Resonant decay must be finite and positive"
        })
    })
}
