//! Linked two-follower contrast, with fixed detector times and bounded gain.

use crate::error::{NativeError, NativeResult};
use ufor::effects::peak::TransientState;

#[derive(Clone, Default)]
pub(super) struct Transient {
    pub(super) detector: TransientState,
}

impl Transient {
    pub(super) fn process(
        &mut self,
        audio: &mut [f64],
        attack_db: f64,
        sustain_db: f64,
        rate: f64,
        ended: bool,
    ) -> NativeResult<()> {
        if [attack_db, sustain_db]
            .iter()
            .any(|v| !v.is_finite() || !(-24.0..=24.0).contains(v))
        {
            return Err(NativeError::Message(
                "Transient shaper gains must be in [-24, 24] dB",
            ));
        }
        if audio.iter().any(|v| !v.is_finite()) {
            return Err(NativeError::Message("Non-finite transient shaper input"));
        }
        if ended {
            self.detector.fast = 0.0;
            self.detector.slow = 0.0;
            audio.fill(0.0);
            return Ok(());
        }
        let peak = audio.iter().map(|value| value.abs()).fold(0.0, f64::max);
        let gain = self
            .detector
            .advance(peak, attack_db, sustain_db, rate)
            .map_err(|_| NativeError::Message("Invalid transient shaper controls or detector"))?;
        for value in audio.iter_mut() {
            *value *= gain;
        }
        if audio.iter().any(|v| !v.is_finite()) {
            return Err(NativeError::Message("Non-finite transient shaper output"));
        }
        Ok(())
    }
}
