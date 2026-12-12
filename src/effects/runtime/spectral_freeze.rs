//! Prepared overlap-add state for fixed-hop spectral capture and release.

use super::spectral_transform::SpectralTransform;
use crate::error::NativeResult;
use numpy::ndarray::Array2;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use std::f64::consts::TAU;
use ufor::effects::{SPECTRAL_FREEZE_HOP_FRAMES, SPECTRAL_FREEZE_WINDOW_FRAMES};

const FRAMES: usize = SPECTRAL_FREEZE_WINDOW_FRAMES;
const HOP: usize = SPECTRAL_FREEZE_HOP_FRAMES;
const BINS: usize = FRAMES / 2 + 1;

#[derive(Clone)]
pub(super) struct SpectralFreeze {
    pub(super) transform: SpectralTransform,
    pub(super) previous_phase: Array2<f64>,
    pub(super) previous_magnitude: Array2<f64>,
    pub(super) held_phase: Array2<f64>,
    pub(super) held_magnitude: Array2<f64>,
    pub(super) phase_step: Array2<f64>,
    pub(super) frozen: bool,
    ratio: f64,
}

impl SpectralFreeze {
    pub(super) fn new(
        planner: &mut RealFftPlanner<f64>,
        channels: usize,
        ratio: f64,
    ) -> NativeResult<Self> {
        Ok(Self {
            transform: SpectralTransform::new(planner, channels)?,
            previous_phase: Array2::zeros((BINS, channels)),
            previous_magnitude: Array2::zeros((BINS, channels)),
            held_phase: Array2::zeros((BINS, channels)),
            held_magnitude: Array2::zeros((BINS, channels)),
            phase_step: Array2::zeros((BINS, channels)),
            frozen: false,
            ratio,
        })
    }

    pub(super) fn process(
        &mut self,
        dry: &mut [f64],
        wet: &mut [f64],
        frame: usize,
        freeze: bool,
        ended: bool,
    ) -> NativeResult<bool> {
        let next_frame = self.transform.push_frame(dry, wet, frame, ended)?;
        let has_input = self.transform.overlaps_input(next_frame, FRAMES);
        if next_frame % HOP == 0 {
            self.synthesize(next_frame, has_input, freeze)?;
        }
        Ok(ended && !has_input && !self.frozen && frame >= self.transform.tail_until)
    }

    fn synthesize(&mut self, next_frame: usize, has_input: bool, freeze: bool) -> NativeResult<()> {
        let previous_frozen = self.frozen;
        self.frozen = freeze && (has_input || previous_frozen);
        if !has_input && !self.frozen {
            return Ok(());
        }
        for channel in 0..self.transform.history.ncols() {
            if has_input {
                self.transform.analyze(channel, next_frame, None)?;
                for (bin, sample) in self.transform.fft.spectrum.iter().enumerate() {
                    let index = [bin, channel];
                    let phase = sample.arg();
                    let magnitude = sample.norm();
                    if self.frozen && !previous_frozen {
                        let expected = TAU * HOP as f64 * bin as f64 / FRAMES as f64;
                        let step = if self.previous_magnitude[index] > 0.0 {
                            phase - self.previous_phase[index]
                        } else {
                            expected
                        };
                        let turns = ((expected - step) / TAU).round_ties_even();
                        let shifted = (step + turns * TAU) * self.ratio;
                        self.phase_step[index] = if self.ratio == 1.0 { step } else { shifted };
                        self.held_phase[index] = if self.ratio == 2.0 && bin != 0 {
                            2.0 * phase
                        } else {
                            phase
                        };
                        self.held_magnitude[index] =
                            if self.ratio != 1.0 && shifted.abs() > TAU * HOP as f64 / 2.0 {
                                0.0
                            } else {
                                magnitude
                            };
                    }
                    self.previous_phase[index] = phase;
                    self.previous_magnitude[index] = magnitude;
                }
            }
            if self.frozen && (previous_frozen || self.ratio != 1.0) {
                self.transform.fft.spectrum.fill(Complex::new(0.0, 0.0));
                for bin in 0..BINS {
                    let index = [bin, channel];
                    let mut phase = self.held_phase[index];
                    if previous_frozen {
                        phase = (phase + self.phase_step[index]).rem_euclid(TAU);
                        self.held_phase[index] = phase;
                    }
                    let target = (bin as f64 * self.ratio).round_ties_even() as usize;
                    if let Some(value) = self.transform.fft.spectrum.get_mut(target) {
                        // Preserve phase at the window center when changing bins.
                        if self.ratio != 2.0 && target % 2 != bin % 2 {
                            phase += TAU / 2.0;
                        }
                        *value += Complex::from_polar(self.held_magnitude[index], phase);
                        if target == 0 || target == BINS - 1 {
                            value.im = 0.0;
                        }
                    }
                }
            }
            self.transform.overlap_add(channel, next_frame)?;
        }
        Ok(())
    }
}
