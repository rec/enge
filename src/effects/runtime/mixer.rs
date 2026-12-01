//! Prepared multi-input mixing and continuously retimed selector fades.

use crate::error::{NativeError, NativeResult};
use numpy::ndarray::{ArrayView1, ArrayView2};
use std::num::NonZeroUsize;
use ufor::effects::mix::{MixError, SelectorFade, weighted_sum};

#[derive(Clone)]
pub(super) struct Mixer {
    pub(super) fades: Vec<SelectorFade>,
    pub(super) fade_frames: NonZeroUsize,
    gains: Vec<f64>,
    partials: Vec<f64>,
}

impl Mixer {
    pub(super) fn new(parameters: ArrayView1<'_, f64>, ports: usize) -> NativeResult<Self> {
        let fade_frames = NonZeroUsize::new(parameters[0] as usize)
            .ok_or(NativeError::Message("Invalid mixer profile"))?;
        if parameters[0] >= usize::MAX as f64
            || fade_frames.get() as f64 != parameters[0]
            || parameters.len() < 3 + 3 * ports
        {
            return Err(NativeError::Message("Invalid mixer profile"));
        }
        selectors(parameters, ports)?;
        let selected = (0..ports).any(|p| parameters[5 + 3 * p] == 1.0);
        Ok(Self {
            fades: (0..ports)
                .map(|p| {
                    SelectorFade::steady(
                        parameters[4 + 3 * p] == 0.0 && (!selected || parameters[5 + 3 * p] == 1.0),
                    )
                })
                .collect(),
            fade_frames,
            gains: vec![0.0; ports],
            partials: vec![0.0; ports],
        })
    }

    pub(super) fn same_capacity(&self, other: &Self) -> bool {
        self.fades.len() == other.fades.len() && self.fade_frames == other.fade_frames
    }

    pub(super) fn process(
        &mut self,
        input: ArrayView2<'_, f64>,
        parameters: ArrayView1<'_, f64>,
        output: &mut [f64],
    ) -> NativeResult<()> {
        let ports = self.fades.len();
        selectors(parameters, ports)?;
        let selected = (0..ports).any(|p| parameters[5 + 3 * p] == 1.0);
        for (port, fade) in self.fades.iter_mut().enumerate() {
            fade.retarget(
                parameters[4 + 3 * port] == 0.0 && (!selected || parameters[5 + 3 * port] == 1.0),
                self.fade_frames,
            );
            self.gains[port] = 10_f64.powf(parameters[3 + 3 * port] / 20.0) * fade.value;
            if !self.gains[port].is_finite() {
                return Err(NativeError::Message("Non-finite mixer gain"));
            }
        }
        for (channel, target) in output.iter_mut().enumerate() {
            *target = weighted_sum(
                (0..ports).map(|port| (input[[port, channel]], self.gains[port])),
                &mut self.partials,
            )
            .map_err(|error| {
                NativeError::Message(match error {
                    MixError::Product => "Non-finite mixer product",
                    MixError::Sum(_) => "Non-finite mixer sum",
                })
            })?;
        }
        for fade in &mut self.fades {
            fade.advance();
        }
        Ok(())
    }
}

fn selectors(parameters: ArrayView1<'_, f64>, ports: usize) -> NativeResult<()> {
    if (0..ports).any(|p| {
        !matches!(parameters[4 + 3 * p], 0.0 | 1.0) || !matches!(parameters[5 + 3 * p], 0.0 | 1.0)
    }) {
        return Err(NativeError::Message("Mixer selectors must be zero or one"));
    }
    Ok(())
}
