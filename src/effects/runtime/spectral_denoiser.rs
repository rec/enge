//! Prepared spectral subtraction with a constant noise magnitude.

use super::spectral_transform::SpectralTransform;
use crate::error::NativeResult;
use realfft::RealFftPlanner;
use ufor::effects::{SPECTRAL_FREEZE_HOP_FRAMES, SPECTRAL_FREEZE_WINDOW_FRAMES};

const FRAMES: usize = SPECTRAL_FREEZE_WINDOW_FRAMES;
const HOP: usize = SPECTRAL_FREEZE_HOP_FRAMES;

#[derive(Clone)]
pub(super) struct SpectralDenoiser {
    pub(super) transform: SpectralTransform,
    pub(super) noise_magnitude: f64,
    pub(super) minimum_gain: f64,
}

impl SpectralDenoiser {
    pub(super) fn new(
        planner: &mut RealFftPlanner<f64>,
        channels: usize,
        noise_level: f64,
        minimum_gain: f64,
    ) -> NativeResult<Self> {
        let transform = SpectralTransform::new(planner, channels)?;
        let noise_magnitude = noise_level * transform.window.iter().sum::<f64>();
        Ok(Self {
            transform,
            noise_magnitude,
            minimum_gain,
        })
    }

    pub(super) fn process(
        &mut self,
        dry: &mut [f64],
        wet: &mut [f64],
        frame: usize,
        ended: bool,
    ) -> NativeResult<bool> {
        let next_frame = self.transform.push_frame(dry, wet, frame, ended)?;
        let has_input = self.transform.overlaps_input(next_frame, FRAMES);
        if next_frame % HOP == 0 && has_input {
            for channel in 0..wet.len() {
                self.transform.analyze(channel, next_frame, None)?;
                if self.noise_magnitude != 0.0 && self.minimum_gain != 1.0 {
                    for bin in &mut self.transform.fft.spectrum {
                        let magnitude = bin.norm().max(self.noise_magnitude);
                        let gain = (1.0 - self.noise_magnitude / magnitude).max(self.minimum_gain);
                        *bin *= gain;
                    }
                }
                self.transform.overlap_add(channel, next_frame)?;
            }
        }
        Ok(!has_input && frame >= self.transform.tail_until)
    }
}
