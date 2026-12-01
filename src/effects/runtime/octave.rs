//! Per-channel Schmitt divider, with the shared peak-envelope law.

use crate::error::{NativeError, NativeResult};
use ufor::effects::peak::{Follower, OctaveState};

#[derive(Clone)]
pub(super) struct Octave {
    follower: Follower,
    pub(super) states: Vec<OctaveState>,
}

impl Octave {
    pub(super) fn new(channels: usize) -> Self {
        Self {
            follower: Follower::default(),
            states: vec![OctaveState::default(); channels],
        }
    }

    pub(super) fn process(
        &mut self,
        audio: &mut [f64],
        parameters: [f64; 3],
        rate: f64,
        floor: f64,
        tail: f64,
        ended: bool,
    ) -> NativeResult<bool> {
        if audio.iter().any(|v| !v.is_finite()) {
            return Err(NativeError::Message("Non-finite octave divider input"));
        }
        for (state, value) in self.states.iter_mut().zip(audio.iter_mut()) {
            *value = state
                .advance(&mut self.follower, *value, parameters, rate, floor)
                .map_err(|_| NativeError::Message("Invalid octave divider controls"))?;
        }
        let drained = ended && self.states.iter().all(|state| state.level < tail);
        if drained {
            self.states.fill(OctaveState::default());
            audio.fill(0.0);
        }
        Ok(drained)
    }
}
