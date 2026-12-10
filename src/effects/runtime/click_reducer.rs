//! One-frame isolated-click repair with raw sample history.

#[derive(Clone)]
pub(super) struct ClickReducer {
    pub(super) previous: Vec<f64>,
    pub(super) center: Vec<f64>,
    pub(super) available: usize,
    pub(super) threshold: f64,
}

impl ClickReducer {
    pub(super) fn new(channels: usize, threshold: f64) -> Self {
        Self {
            previous: vec![0.0; channels],
            center: vec![0.0; channels],
            available: 0,
            threshold,
        }
    }

    pub(super) fn process(&mut self, dry: &mut [f64], wet: &mut [f64], ended: bool) -> bool {
        for (channel, (dry, wet)) in dry.iter_mut().zip(wet).enumerate() {
            let previous = self.previous[channel];
            let center = self.center[channel];
            let source = *wet;
            let above = center - previous > self.threshold && center - source > self.threshold;
            let below = previous - center > self.threshold && source - center > self.threshold;
            let agree = (previous - source).abs() <= self.threshold / 4.0;
            *dry = center;
            *wet = if self.available == 2 && !ended && (above || below) && agree {
                previous / 2.0 + source / 2.0
            } else {
                center
            };
            self.previous[channel] = center;
            self.center[channel] = source;
        }
        let drained = ended && self.available == 0;
        self.available = if ended {
            0
        } else {
            (self.available + 1).min(2)
        };
        drained
    }
}
