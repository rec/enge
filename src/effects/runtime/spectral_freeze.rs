//! Prepared overlap-add state for fixed-hop spectral capture and release.

use crate::error::{NativeError, NativeResult};
use crate::fft::RealFft;
use numpy::ndarray::Array2;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use std::f64::consts::{PI, TAU};
use ufor::effects::{SPECTRAL_FREEZE_HOP_FRAMES, SPECTRAL_FREEZE_WINDOW_FRAMES};

const FRAMES: usize = SPECTRAL_FREEZE_WINDOW_FRAMES;
const HOP: usize = SPECTRAL_FREEZE_HOP_FRAMES;
const BINS: usize = FRAMES / 2 + 1;

#[derive(Clone)]
pub(super) struct SpectralFreeze {
    pub(super) history: Array2<f64>,
    pub(super) overlap: Array2<f64>,
    pub(super) previous_phase: Array2<f64>,
    pub(super) previous_magnitude: Array2<f64>,
    pub(super) held_phase: Array2<f64>,
    pub(super) held_magnitude: Array2<f64>,
    pub(super) phase_step: Array2<f64>,
    pub(super) frozen: bool,
    pub(super) end_frame: Option<usize>,
    pub(super) tail_until: usize,
    window: Vec<f64>,
    fft: RealFft,
}

impl SpectralFreeze {
    pub(super) fn new(planner: &mut RealFftPlanner<f64>, channels: usize) -> NativeResult<Self> {
        Ok(Self {
            history: Array2::zeros((FRAMES, channels)),
            overlap: Array2::zeros((FRAMES, channels)),
            previous_phase: Array2::zeros((BINS, channels)),
            previous_magnitude: Array2::zeros((BINS, channels)),
            held_phase: Array2::zeros((BINS, channels)),
            held_magnitude: Array2::zeros((BINS, channels)),
            phase_step: Array2::zeros((BINS, channels)),
            frozen: false,
            end_frame: None,
            tail_until: 0,
            window: (0..FRAMES)
                .map(|index| (PI * index as f64 / FRAMES as f64).sin())
                .collect(),
            fft: RealFft::new(planner, FRAMES)?,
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
        let next_frame = frame
            .checked_add(1)
            .ok_or(NativeError::Message("Spectral freeze frame overflow"))?;
        let has_input = self
            .end_frame
            .is_none_or(|end| end > next_frame.saturating_sub(FRAMES));
        if next_frame % HOP == 0 {
            self.synthesize(next_frame, has_input, freeze)?;
        }
        Ok(ended && !has_input && !self.frozen && frame >= self.tail_until)
    }

    fn synthesize(&mut self, next_frame: usize, has_input: bool, freeze: bool) -> NativeResult<()> {
        let first = next_frame % FRAMES;
        let previous_frozen = self.frozen;
        self.frozen = freeze && (has_input || previous_frozen);
        if !has_input && !self.frozen {
            return Ok(());
        }
        for channel in 0..self.history.ncols() {
            if has_input {
                for (offset, sample) in self.fft.real.iter_mut().enumerate() {
                    *sample =
                        self.history[[(first + offset) % FRAMES, channel]] * self.window[offset];
                }
                self.fft.forward()?;
                for (bin, sample) in self.fft.spectrum.iter().enumerate() {
                    let index = [bin, channel];
                    let phase = sample.arg();
                    let magnitude = sample.norm();
                    if self.frozen && !previous_frozen {
                        self.phase_step[index] = if self.previous_magnitude[index] > 0.0 {
                            phase - self.previous_phase[index]
                        } else {
                            TAU * HOP as f64 * bin as f64 / FRAMES as f64
                        };
                        self.held_phase[index] = phase;
                        self.held_magnitude[index] = magnitude;
                    }
                    self.previous_phase[index] = phase;
                    self.previous_magnitude[index] = magnitude;
                }
            }
            if previous_frozen && self.frozen {
                for (bin, bin_value) in self.fft.spectrum.iter_mut().enumerate() {
                    let index = [bin, channel];
                    let phase = (self.held_phase[index] + self.phase_step[index]).rem_euclid(TAU);
                    self.held_phase[index] = phase;
                    *bin_value = Complex::from_polar(self.held_magnitude[index], phase);
                    if bin == 0 || bin == BINS - 1 {
                        bin_value.im = 0.0;
                    }
                }
            }
            self.fft.inverse()?;
            for (offset, sample) in self.fft.real.iter().enumerate() {
                self.overlap[[(first + offset) % FRAMES, channel]] +=
                    sample * (self.window[offset] / 2.0);
            }
        }
        self.tail_until = next_frame
            .checked_add(FRAMES)
            .ok_or(NativeError::Message("Spectral freeze tail overflow"))?;
        Ok(())
    }
}
