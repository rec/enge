//! Two-times oversampled signed/full-wave blend with all-pass resampling.

use crate::error::{NativeError, NativeResult};
use numpy::ndarray::Array2;

const STATE_FLOOR: f64 = 1e-30;
pub(super) const TAIL_THRESHOLD: f64 = 1e-12;
pub(super) const EVEN: [f64; 6] = [
    0.036_681_502_163_648_02,
    0.274_631_759_379_454_1,
    0.561_098_697_879_194_8,
    0.769_741_833_863_226_6,
    0.892_260_818_003_878_9,
    0.962_094_548_378_084,
];
pub(super) const ODD: [f64; 6] = [
    0.136_547_624_631_957_72,
    0.423_138_617_436_566_67,
    0.677_540_049_974_161_6,
    0.839_889_624_849_638,
    0.931_541_959_963_183_9,
    0.987_816_370_732_897_1,
];

#[derive(Clone)]
pub(super) struct Rectifier {
    pub(super) states: Array2<f64>,
    amount: f64,
}

impl Rectifier {
    pub(super) fn new(channels: usize, amount: f64) -> Self {
        Self {
            states: Array2::zeros((channels, 26)),
            amount,
        }
    }

    pub(super) fn same_capacity(&self, other: &Self) -> bool {
        self.states.raw_dim() == other.states.raw_dim() && self.amount == other.amount
    }

    pub(super) fn process(&mut self, wet: &mut [f64], ended: bool) -> NativeResult<bool> {
        for (sample, mut row) in wet.iter_mut().zip(self.states.rows_mut()) {
            let memory = row.as_slice_mut().expect("contiguous rectifier state");
            let [even, odd] = upsample(*sample, &mut memory[..12]);
            let blend = |value: f64| (1.0 - self.amount) * value + self.amount * value.abs();
            let decimated = downsample(blend(even), blend(odd), &mut memory[12..24]);
            if !decimated.is_finite() {
                return Err(NativeError::Message("Non-finite rectifier output"));
            }
            *sample = memory[24];
            memory[24] = memory[25];
            memory[25] = decimated;
        }
        Ok(ended
            && wet
                .iter()
                .chain(self.states.iter())
                .all(|v| v.abs() < TAIL_THRESHOLD))
    }
}

pub(super) fn upsample(sample: f64, memory: &mut [f64]) -> [f64; 2] {
    let (first, second) = memory.split_at_mut(6);
    [cascade(sample, first, &EVEN), cascade(sample, second, &ODD)]
}

pub(super) fn downsample(even: f64, odd: f64, memory: &mut [f64]) -> f64 {
    let (first, second) = memory.split_at_mut(6);
    0.5 * (cascade(even, first, &ODD) + cascade(odd, second, &EVEN))
}

fn cascade(mut sample: f64, memory: &mut [f64], coefficients: &[f64]) -> f64 {
    for (state, coefficient) in memory.iter_mut().zip(coefficients) {
        let output = coefficient * sample + *state;
        let updated = sample - coefficient * output;
        *state = if updated.abs() < STATE_FLOOR {
            0.0
        } else {
            updated
        };
        sample = output;
    }
    sample
}
