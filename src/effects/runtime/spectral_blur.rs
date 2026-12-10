//! Prepared magnitude smoothing across a finite number of hops and bins.

use super::spectral_transform::SpectralTransform;
use crate::error::NativeResult;
use numpy::ndarray::Array3;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use std::f64::consts::TAU;
use ufor::effects::{
    SPECTRAL_BLUR_PHASE_FLOOR_RATIO, SPECTRAL_FREEZE_HOP_FRAMES, SPECTRAL_FREEZE_WINDOW_FRAMES,
};

const FRAMES: usize = SPECTRAL_FREEZE_WINDOW_FRAMES;
const HOP: usize = SPECTRAL_FREEZE_HOP_FRAMES;
const BINS: usize = FRAMES / 2 + 1;

#[derive(Clone)]
pub(super) struct SpectralBlur {
    pub(super) transform: SpectralTransform,
    pub(super) magnitudes: Array3<f64>,
    pub(super) radius: usize,
    smoothed: Vec<f64>,
}

impl SpectralBlur {
    pub(super) fn new(
        planner: &mut RealFftPlanner<f64>,
        channels: usize,
        time_hops: usize,
        radius: usize,
    ) -> NativeResult<Self> {
        Ok(Self {
            transform: SpectralTransform::new(planner, channels)?,
            magnitudes: Array3::zeros((time_hops, BINS, channels)),
            radius,
            smoothed: vec![0.0; BINS],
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
        let time_hops = self.magnitudes.shape()[0];
        let has_history = self
            .transform
            .overlaps_input(next_frame, FRAMES + (time_hops - 1) * HOP);
        if has_history && next_frame % HOP == 0 {
            self.synthesize(next_frame, time_hops)?;
        }
        Ok(ended && !has_history && frame >= self.transform.tail_until)
    }

    fn synthesize(&mut self, next_frame: usize, time_hops: usize) -> NativeResult<()> {
        let has_input = self.transform.overlaps_input(next_frame, FRAMES);
        let hop_index = (next_frame / HOP - 1) % time_hops;
        let window_start = next_frame % FRAMES;
        for channel in 0..self.transform.history.ncols() {
            if has_input {
                self.transform.analyze(channel, next_frame, None)?;
            } else {
                self.transform.fft.spectrum.fill(Complex::new(0.0, 0.0));
            }
            let mut peak: f64 = 0.0;
            for (bin, sample) in self.transform.fft.spectrum.iter().enumerate() {
                let observed = sample.norm();
                self.magnitudes[[hop_index, bin, channel]] = observed;
                peak = peak.max(observed);
                self.smoothed[bin] = (0..time_hops)
                    .map(|hop| self.magnitudes[[hop, bin, channel]])
                    .sum::<f64>()
                    / time_hops as f64;
            }
            if time_hops > 1 || self.radius != 0 {
                let floor = peak * SPECTRAL_BLUR_PHASE_FLOOR_RATIO;
                for (bin, sample) in self.transform.fft.spectrum.iter_mut().enumerate() {
                    let first = bin.saturating_sub(self.radius);
                    let last = (bin + self.radius + 1).min(BINS);
                    let magnitude =
                        self.smoothed[first..last].iter().sum::<f64>() / (last - first) as f64;
                    let phase = if self.magnitudes[[hop_index, bin, channel]] > floor {
                        sample.arg()
                    } else {
                        TAU * ((bin * window_start) % FRAMES) as f64 / FRAMES as f64
                    };
                    *sample = Complex::from_polar(magnitude, phase);
                    if bin == 0 || bin == BINS - 1 {
                        sample.im = 0.0;
                    }
                }
            }
            self.transform.overlap_add(channel, next_frame)?;
        }
        Ok(())
    }
}
