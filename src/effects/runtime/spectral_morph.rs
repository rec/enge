//! Prepared two-input spectral magnitude interpolation.

use super::spectral_transform::SpectralTransform;
use crate::error::{NativeError, NativeResult};
use numpy::ndarray::{Array2, ArrayView1};
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use ufor::effects::{
    SPECTRAL_FREEZE_HOP_FRAMES, SPECTRAL_FREEZE_WINDOW_FRAMES, SPECTRAL_MORPH_PHASE_FLOOR,
};

const FRAMES: usize = SPECTRAL_FREEZE_WINDOW_FRAMES;
const HOP: usize = SPECTRAL_FREEZE_HOP_FRAMES;

#[derive(Clone)]
pub(super) struct SpectralMorph {
    pub(super) transform: SpectralTransform,
    pub(super) modulator: Array2<f64>,
    pub(super) modulator_end_frame: Option<usize>,
    carrier_bins: Vec<Complex<f64>>,
}

impl SpectralMorph {
    pub(super) fn new(planner: &mut RealFftPlanner<f64>, channels: usize) -> NativeResult<Self> {
        Ok(Self {
            transform: SpectralTransform::new(planner, channels)?,
            modulator: Array2::zeros((FRAMES, channels)),
            modulator_end_frame: None,
            carrier_bins: vec![Complex::new(0.0, 0.0); FRAMES / 2 + 1],
        })
    }

    pub(super) fn process(
        &mut self,
        dry: &mut [f64],
        wet: &mut [f64],
        modulator: ArrayView1<'_, f64>,
        frame: usize,
        morph: f64,
        ended: [bool; 2],
    ) -> NativeResult<bool> {
        if !(0.0..=1.0).contains(&morph) {
            return Err(NativeError::Message("Invalid spectral morph ratio"));
        }
        let next_frame = self.transform.push_frame(dry, wet, frame, ended[0])?;
        self.modulator.row_mut(frame % FRAMES).assign(&modulator);
        if ended[1] && self.modulator_end_frame.is_none() {
            self.modulator_end_frame = Some(frame);
        }
        let has_input = self.transform.overlaps_input(next_frame, FRAMES)
            || self
                .modulator_end_frame
                .is_none_or(|end| end > next_frame.saturating_sub(FRAMES));
        if next_frame % HOP == 0 && has_input {
            for channel in 0..self.modulator.ncols() {
                self.transform.analyze(channel, next_frame, None)?;
                if morph != 0.0 {
                    self.morph_bins(channel, next_frame, morph)?;
                }
                self.transform.overlap_add(channel, next_frame)?;
            }
        }
        Ok(!has_input && frame >= self.transform.tail_until)
    }

    fn morph_bins(&mut self, channel: usize, next_frame: usize, morph: f64) -> NativeResult<()> {
        self.carrier_bins
            .copy_from_slice(&self.transform.fft.spectrum);
        self.transform
            .analyze(channel, next_frame, Some(&self.modulator))?;
        for (&carrier, modulator) in self
            .carrier_bins
            .iter()
            .zip(&mut self.transform.fft.spectrum)
        {
            let a = carrier.norm();
            let b = modulator.norm();
            *modulator = if b == 0.0 {
                (1.0 - morph) * carrier
            } else {
                let phase = if a > SPECTRAL_MORPH_PHASE_FLOOR {
                    carrier / a
                } else {
                    *modulator / b
                };
                ((1.0 - morph) * a + morph * b) * phase
            };
        }
        Ok(())
    }
}
