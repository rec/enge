//! Bounded monophonic estimation for prepared effect controls.

use crate::error::{NativeError, NativeResult};

pub(super) const WINDOW: usize = 512;
const HOP: usize = 64;

#[derive(Clone)]
struct Settings {
    group: usize,
    rate: f64,
    minimum_hz: f64,
    maximum_hz: f64,
    minimum_confidence: f64,
    minimum_lag: usize,
    maximum_lag: usize,
}

#[derive(Clone)]
pub(super) struct PitchTracker {
    pub(super) history: Vec<f64>,
    pub(super) write: usize,
    pub(super) samples_in_group: usize,
    pub(super) group_value: f64,
    pub(super) valid_groups: usize,
    pub(super) level: f64,
    settings: Settings,
    ordered: Vec<f64>,
    distances: Vec<f64>,
}

impl PitchTracker {
    pub(super) fn new(
        sample_rate: f64,
        minimum_hz: f64,
        maximum_hz: f64,
        minimum_confidence: f64,
    ) -> NativeResult<Self> {
        let group = (sample_rate / 12000.0).ceil() as usize;
        let rate = sample_rate / group as f64;
        if !(minimum_hz > 0.0
            && maximum_hz.is_finite()
            && maximum_hz > minimum_hz
            && (0.0..=1.0).contains(&minimum_confidence))
        {
            return Err(NativeError::Message("Invalid pitch tracker profile"));
        }
        let minimum_lag = (rate / maximum_hz).floor() as usize;
        let maximum_lag = (rate / minimum_hz).ceil() as usize;
        if minimum_lag < 3 || maximum_lag <= minimum_lag || maximum_lag >= WINDOW / 2 {
            return Err(NativeError::Message(
                "Pitch range exceeds the prepared analysis window",
            ));
        }
        Ok(Self {
            history: vec![0.0; WINDOW],
            write: 0,
            samples_in_group: 0,
            group_value: 0.0,
            valid_groups: 0,
            level: 0.0,
            settings: Settings {
                group,
                rate,
                minimum_hz,
                maximum_hz,
                minimum_confidence,
                minimum_lag,
                maximum_lag,
            },
            ordered: vec![0.0; WINDOW],
            distances: vec![0.0; maximum_lag + 2],
        })
    }

    pub(super) fn partial_group_is_valid(&self, count: usize) -> bool {
        count < self.settings.group
    }

    pub(super) fn process(&mut self, source: f64, ended: bool) -> f64 {
        if ended {
            self.level = 0.0;
            return 0.0;
        }
        self.group_value += source / self.settings.group as f64;
        self.samples_in_group += 1;
        if self.samples_in_group == self.settings.group {
            self.history[self.write] = self.group_value;
            self.write = (self.write + 1) % WINDOW;
            self.samples_in_group = 0;
            self.group_value = 0.0;
            self.valid_groups = (self.valid_groups + 1).min(WINDOW);
            if self.valid_groups == WINDOW && self.write % HOP == 0 {
                self.level = self.estimate();
            }
        }
        self.level
    }

    fn estimate(&mut self) -> f64 {
        let peak = self.history.iter().map(|v| v.abs()).fold(0.0, f64::max);
        if peak < 1e-9 {
            return 0.0;
        }
        let samples = self.history[self.write..]
            .iter()
            .chain(&self.history[..self.write]);
        for (destination, sample) in self.ordered.iter_mut().zip(samples) {
            *destination = *sample / peak;
        }
        let maximum = self.settings.maximum_lag + 1;
        let frame_count = WINDOW - maximum;
        let origin = &self.ordered[..frame_count];
        let mut cumulative = 0.0;
        self.distances[0] = 1.0;
        for lag in 1..=maximum {
            let distance: f64 = origin
                .iter()
                .zip(&self.ordered[lag..lag + frame_count])
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            cumulative += distance;
            self.distances[lag] = if cumulative > 0.0 {
                distance * lag as f64 / cumulative
            } else {
                1.0
            };
        }
        for lag in self.settings.minimum_lag..=self.settings.maximum_lag {
            let [before, value, after]: [f64; 3] = self.distances[lag - 1..lag + 2]
                .try_into()
                .expect("prepared period range");
            if 1.0 - value >= self.settings.minimum_confidence && before > value && value <= after {
                let offset = 0.5 * (before - after) / (before - 2.0 * value + after);
                let hz = self.settings.rate / (lag as f64 + offset);
                return ((hz - self.settings.minimum_hz)
                    / (self.settings.maximum_hz - self.settings.minimum_hz))
                    .clamp(0.0, 1.0);
            }
        }
        0.0
    }
}
