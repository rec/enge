//! Prepared causal overlap-add framing shared by the spectral effects.

use crate::error::{NativeError, NativeResult};
use crate::fft::RealFft;
use numpy::ndarray::Array2;
use realfft::RealFftPlanner;
use std::f64::consts::PI;
use ufor::effects::SPECTRAL_FREEZE_WINDOW_FRAMES;

const FRAMES: usize = SPECTRAL_FREEZE_WINDOW_FRAMES;

#[derive(Clone)]
pub(super) struct SpectralTransform {
    pub(super) history: Array2<f64>,
    pub(super) overlap: Array2<f64>,
    pub(super) end_frame: Option<usize>,
    pub(super) tail_until: usize,
    pub(super) fft: RealFft,
    pub(super) window: Vec<f64>,
}

impl SpectralTransform {
    pub(super) fn new(planner: &mut RealFftPlanner<f64>, channels: usize) -> NativeResult<Self> {
        Ok(Self {
            history: Array2::zeros((FRAMES, channels)),
            overlap: Array2::zeros((FRAMES, channels)),
            end_frame: None,
            tail_until: 0,
            fft: RealFft::new(planner, FRAMES)?,
            window: (0..FRAMES)
                .map(|index| (PI * index as f64 / FRAMES as f64).sin())
                .collect(),
        })
    }

    pub(super) fn push_frame(
        &mut self,
        dry: &mut [f64],
        wet: &mut [f64],
        frame: usize,
        ended: bool,
    ) -> NativeResult<usize> {
        let index = frame % FRAMES;
        for (channel, (dry, wet)) in dry.iter_mut().zip(wet).enumerate() {
            *dry = self.history[[index, channel]];
            self.history[[index, channel]] = *wet;
            *wet = self.overlap[[index, channel]];
            self.overlap[[index, channel]] = 0.0;
        }
        if ended && self.end_frame.is_none() {
            self.end_frame = Some(frame);
        }
        frame
            .checked_add(1)
            .ok_or(NativeError::Message("Spectral frame overflow"))
    }

    pub(super) fn overlaps_input(&self, next_frame: usize, window: usize) -> bool {
        self.end_frame
            .is_none_or(|end| end > next_frame.saturating_sub(window))
    }

    pub(super) fn analyze(
        &mut self,
        channel: usize,
        next_frame: usize,
        history: Option<&Array2<f64>>,
    ) -> NativeResult<()> {
        let history = history.unwrap_or(&self.history);
        let first = next_frame % FRAMES;
        for (offset, sample) in self.fft.real.iter_mut().enumerate() {
            *sample = history[[(first + offset) % FRAMES, channel]] * self.window[offset];
        }
        self.fft.forward()
    }

    pub(super) fn overlap_add(&mut self, channel: usize, next_frame: usize) -> NativeResult<()> {
        let first = next_frame % FRAMES;
        self.fft.inverse()?;
        for (offset, sample) in self.fft.real.iter().enumerate() {
            self.overlap[[(first + offset) % FRAMES, channel]] +=
                sample * (self.window[offset] / 2.0);
        }
        self.tail_until = next_frame
            .checked_add(FRAMES)
            .ok_or(NativeError::Message("Spectral tail overflow"))?;
        Ok(())
    }
}
