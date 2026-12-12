//! Fractional round-trip delay and nonlinear string and wind boundaries.
use std::f64::consts::TAU;
use ufor::{
    effects::resonant_delay,
    modular::{Operation, WaveguideModel},
    noise::white_sample,
};

#[derive(Clone)]
pub(crate) struct State {
    model: WaveguideModel,
    rate: f64,
    ring: Vec<f64>,
    cursor: usize,
    tuning: f64,
    dispersion: f64,
    contact: [f64; 2],
    speed: f64,
    age: u64,
}

impl State {
    pub(crate) fn new(op: &Operation, rate: f64) -> Self {
        let Operation::Waveguide { model, .. } = op else {
            unreachable!()
        };
        Self {
            model: *model,
            rate,
            // Leave room for reed embouchure bends and neighbouring taps.
            ring: vec![0.0; (rate / 19.0).ceil() as usize + 4],
            cursor: 0,
            tuning: 0.0,
            dispersion: 0.0,
            contact: [0.0; 2],
            speed: 0.0,
            age: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.ring.fill(0.0);
        self.cursor = 0;
        self.tuning = 0.0;
        self.dispersion = 0.0;
        self.contact = [0.0; 2];
        self.speed = 0.0;
        self.age = 0;
    }

    pub(crate) fn step(&mut self, inputs: &[f64], key: u64) -> f64 {
        use WaveguideModel::*;
        let &[mut hz, drive, pressure, position, damping, stiffness, decay] = inputs else {
            unreachable!()
        };
        if !(20.0..=self.rate / 8.0).contains(&hz)
            || !(-1.0..=1.0).contains(&drive)
            || !(0.0..=1.0).contains(&pressure)
            || !(0.0..=1.0).contains(&position)
            || !(0.0..=1.0).contains(&damping)
            || !(0.0..=1.0).contains(&stiffness)
            || !(0.01..=60.0).contains(&decay)
        {
            return f64::NAN;
        }
        if self.model == Reed {
            hz *= 1.0 + 0.04 * (pressure - 0.5);
        }
        let period = self.rate / hz;
        let omega = TAU / period;
        // Remove the dispersive phase lag at the fundamental before tuning.
        let tangent = (omega / 2.0).tan();
        let spread = 1.0 + 3.0 * stiffness;
        let residual = TAU - 2.0 * (spread * tangent).atan();
        let frames = (residual / omega - 0.5).floor();
        let ratio = ((residual - frames * omega) / 2.0).tan() / tangent;
        let size = self.ring.len();
        let center = (self.cursor + size - frames as usize) % size;
        let mut wave = (1.0 - 0.5 * damping) * self.ring[center]
            + 0.25
                * damping
                * (self.ring[(center + 1) % size] + self.ring[(center + size - 1) % size]);
        for (lag, state) in [(ratio, &mut self.tuning), (spread, &mut self.dispersion)] {
            let a = (1.0 - lag) / (1.0 + lag);
            let b = ((1.0 - a) * (1.0 + a)).sqrt();
            (wave, *state) = (a * wave + b * *state, b * wave - a * *state);
        }
        wave *= resonant_delay::loss(hz, decay).unwrap_or(f64::NAN);
        wave = if self.model == Pluck {
            wave + drive
        } else {
            self.interact(wave, omega, drive, pressure, position, key)
        }
        .clamp(-1.0, 1.0);
        let cursor = self.cursor;
        self.ring[cursor] = wave;
        self.cursor = (cursor + 1) % size;
        if matches!(self.model, Pluck | Bow) {
            let delay = position * period;
            let frac = delay.fract();
            let other = (cursor + size - delay as usize) % size;
            let reflected =
                (1.0 - frac) * self.ring[other] + frac * self.ring[(other + size - 1) % size];
            0.5 * (wave - reflected)
        } else {
            wave
        }
    }

    fn interact(
        &mut self,
        wave: f64,
        omega: f64,
        drive: f64,
        pressure: f64,
        position: f64,
        key: u64,
    ) -> f64 {
        use WaveguideModel::*;
        let drive = if self.model == Bow && pressure == 0.0 {
            0.0
        } else {
            drive
        };
        let speed = drive.abs();
        let harmonic = match self.model {
            Flute if speed > 0.65 + 0.2 * position => 2.0,
            Brass => 1.0 + f64::from(pressure >= 0.4) + f64::from(pressure >= 0.75),
            _ => 1.0,
        };
        let phase = omega * harmonic;
        let radius = (-0.15 * omega).exp();
        let a = radius * phase.cos();
        let b = radius * phase.sin();
        let [x, y] = self.contact;
        self.contact = [a * x - b * y + (1.0 - radius) * wave, b * x + a * y];
        let x = self.contact[0];
        let attack = drive - self.speed;
        self.speed = drive;
        self.age += 1;
        if speed == 0.0 {
            return if self.model == Bow { wave } else { 0.6 * wave };
        }
        let boundary = match self.model {
            Pluck => unreachable!(),
            Bow => {
                let slip = 4.0 * (drive - x);
                let contact =
                    slip / (1.0 + slip * slip) - 4.0 * drive / (1.0 + 16.0 * drive * drive);
                pressure * (4.0 * speed).min(1.0) * (14.0 * contact + attack)
            }
            Reed => {
                let opening = (1.0 - (1.0 + position) * x).max(0.0);
                speed * ((5.0 + 2.0 * pressure) * x * opening + attack)
            }
            Flute => {
                let turbulence = white_sample(key, self.age);
                let jet = (5.0 + 3.0 * pressure) * x;
                speed * (jet / (1.0 + jet * jet) + 0.04 * turbulence)
            }
            Brass => {
                let opening = (0.5 + (1.0 + position) * x).max(0.0);
                speed * (12.0 * x * opening + attack)
            }
        };
        wave + 0.4 * (boundary.tanh() - wave)
    }
}
