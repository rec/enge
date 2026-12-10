//! Prepared complex-bin delays with bounded feedback and a finite tail.

use super::spectral_transform::SpectralTransform;
use crate::error::{NativeError, NativeResult};
use numpy::ndarray::Array3;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use ufor::effects::{
    SPECTRAL_DELAY_MAGNITUDE_FLOOR, SPECTRAL_FREEZE_HOP_FRAMES, SPECTRAL_FREEZE_WINDOW_FRAMES,
};

const FRAMES: usize = SPECTRAL_FREEZE_WINDOW_FRAMES;
const HOP: usize = SPECTRAL_FREEZE_HOP_FRAMES;
const BINS: usize = FRAMES / 2 + 1;
const SILENCE: Complex<f64> = Complex::new(0.0, 0.0);

#[derive(Clone)]
pub(super) struct SpectralDelay {
    pub(super) transform: SpectralTransform,
    pub(super) bands: Vec<DelayBand>,
    pub(super) active_bins: usize,
}

#[derive(Clone)]
pub(super) struct DelayBand {
    pub(super) upper_bin: usize,
    pub(super) feedback: f64,
    pub(super) history: Array3<Complex<f64>>,
}

impl SpectralDelay {
    pub(super) fn new(
        planner: &mut RealFftPlanner<f64>,
        channels: usize,
        definitions: &[(usize, usize, f64)],
    ) -> NativeResult<Self> {
        let invalid = NativeError::Message("Invalid spectral delay configuration");
        let mut start = 0;
        let mut bands = Vec::with_capacity(definitions.len());
        for &(upper_bin, hops, feedback) in definitions {
            if upper_bin <= start
                || upper_bin > BINS
                || hops > 64
                || !(0.0..=0.95).contains(&feedback)
                || (hops == 0 && feedback != 0.0)
            {
                return Err(invalid);
            }
            bands.push(DelayBand {
                upper_bin,
                feedback,
                history: Array3::zeros((hops, upper_bin - start, channels)),
            });
            start = upper_bin;
        }
        if start != BINS {
            return Err(invalid);
        }
        Ok(Self {
            transform: SpectralTransform::new(planner, channels)?,
            bands,
            active_bins: 0,
        })
    }

    pub(super) fn same_definition(&self, other: &Self) -> bool {
        self.bands.len() == other.bands.len()
            && self.bands.iter().zip(&other.bands).all(|(a, b)| {
                a.upper_bin == b.upper_bin
                    && a.feedback == b.feedback
                    && a.history.raw_dim() == b.history.raw_dim()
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
        if next_frame % HOP == 0 && (has_input || self.active_bins != 0) {
            for channel in 0..self.transform.history.ncols() {
                if has_input {
                    self.transform.analyze(channel, next_frame, None)?;
                } else {
                    self.transform.fft.spectrum.fill(SILENCE);
                }
                self.delay_bins(next_frame / HOP - 1, channel)?;
                self.transform.overlap_add(channel, next_frame)?;
            }
        }
        Ok(ended && !has_input && self.active_bins == 0 && frame >= self.transform.tail_until)
    }

    fn delay_bins(&mut self, hop: usize, channel: usize) -> NativeResult<()> {
        let mut start = 0;
        for band in &mut self.bands {
            let count = band.history.shape()[0];
            if count != 0 {
                let slot = hop % count;
                let spectrum = &mut self.transform.fft.spectrum[start..band.upper_bin];
                for (offset, sample) in spectrum.iter_mut().enumerate() {
                    let entry = &mut band.history[[slot, offset, channel]];
                    let previous = *entry;
                    let value = *sample + band.feedback * previous;
                    if !value.re.is_finite() || !value.im.is_finite() {
                        return Err(NativeError::Message("Non-finite spectral delay feedback"));
                    }
                    *entry = if value.norm() < SPECTRAL_DELAY_MAGNITUDE_FLOOR {
                        SILENCE
                    } else {
                        value
                    };
                    self.active_bins -= usize::from(previous != SILENCE);
                    self.active_bins += usize::from(*entry != SILENCE);
                    *sample = previous;
                }
            }
            start = band.upper_bin;
        }
        Ok(())
    }
}
