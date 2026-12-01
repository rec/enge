//! Fixed antisymmetric Hilbert FIR with a shared continuous oscillator phase.

use crate::error::{NativeError, NativeResult};
use numpy::ndarray::Array2;
use ufor::effects::frequency_shifter::{
    HISTORY_FRAMES, HilbertFir, LATENCY, ShiftFrame, TAIL_FRAMES,
};

#[derive(Clone)]
pub(super) struct FrequencyShifter {
    pub(super) history: Array2<f64>,
    pub(super) write: usize,
    pub(super) phase: f64,
    pub(super) remaining: usize,
    hilbert: HilbertFir,
}

impl FrequencyShifter {
    pub(super) fn new(channels: usize) -> Self {
        Self {
            history: Array2::zeros((HISTORY_FRAMES, channels)),
            write: 0,
            phase: 0.0,
            remaining: TAIL_FRAMES,
            hilbert: HilbertFir::default(),
        }
    }

    pub(super) fn same_capacity(&self, other: &Self) -> bool {
        self.history.raw_dim() == other.history.raw_dim()
    }

    pub(super) fn process(
        &mut self,
        dry: &mut [f64],
        wet: &mut [f64],
        shift: f64,
        rate: f64,
        ended: bool,
    ) -> NativeResult<bool> {
        if wet.iter().any(|v| !v.is_finite()) {
            return Err(NativeError::Message(
                "Invalid frequency shifter input or shift",
            ));
        }
        let frame = ShiftFrame::new(self.phase, shift, rate)
            .map_err(|_| NativeError::Message("Invalid frequency shifter input or shift"))?;
        for (channel, output) in wet.iter_mut().enumerate() {
            self.history[[self.write, channel]] = *output;
            let real_index = (self.write + HISTORY_FRAMES - LATENCY) % HISTORY_FRAMES;
            dry[channel] = self.history[[real_index, channel]];
            let quadrature = self.hilbert.quadrature(|lag| {
                self.history[[
                    (self.write + HISTORY_FRAMES - lag) % HISTORY_FRAMES,
                    channel,
                ]]
            });
            *output = frame.translate(dry[channel], quadrature);
            if !output.is_finite() {
                return Err(NativeError::Message("Non-finite frequency shifter output"));
            }
        }
        self.write = (self.write + 1) % HISTORY_FRAMES;
        self.phase = frame.next_phase;
        let drained = ended && self.remaining == 0;
        self.remaining = if ended {
            self.remaining.saturating_sub(1)
        } else {
            TAIL_FRAMES
        };
        Ok(drained)
    }
}
