//! Per-note spectral overlap-add and a separately clocked vibrating ring.
use crate::fft::RealFft;
use realfft::{RealFftPlanner, num_complex::Complex};
use std::f64::consts::{PI, SQRT_2, TAU};
use ufor::{
    effects::{SPECTRAL_FREEZE_HOP_FRAMES as HOP, SPECTRAL_FREEZE_WINDOW_FRAMES as SIZE},
    modular::Operation,
};

const BINS: usize = SIZE / 2 + 1;

#[derive(Clone)]
pub(crate) struct State {
    rate: f64,
    model: Model,
}

#[derive(Clone)]
enum Model {
    Spectral(Box<Spectrum>),
    Scanned(Ring),
}

impl State {
    pub(crate) fn new(op: &Operation, rate: f64) -> Self {
        let model = match op {
            Operation::Spectral { .. } => Model::Spectral(Box::new(Spectrum {
                fft: RealFft::new(&mut RealFftPlanner::new(), SIZE)
                    .expect("fixed transform length"),
                window: (0..SIZE)
                    .map(|i| (PI * i as f64 / SIZE as f64).sin() / 2.0)
                    .collect(),
                overlap: vec![0.0; SIZE],
                phases: vec![0.0; BINS],
                cursor: 0,
                started: false,
            })),
            Operation::Scanned { shape, path, .. } => Model::Scanned(Ring {
                initial: shape.clone(),
                path: path.clone().unwrap_or_else(|| (0..shape.len()).collect()),
                past: shape.clone(),
                current: shape.clone(),
                momentum: vec![0.0; shape.len()],
                phase: 0.0,
                clock: 0.0,
                drive: 0.0,
            }),
            _ => unreachable!("spectral or scanned operation"),
        };
        Self { rate, model }
    }

    pub(crate) fn reset(&mut self) {
        match &mut self.model {
            Model::Spectral(s) => {
                s.overlap.fill(0.0);
                s.cursor = 0;
                s.started = false;
            }
            Model::Scanned(r) => {
                r.past.copy_from_slice(&r.initial);
                r.current.copy_from_slice(&r.initial);
                r.momentum.fill(0.0);
                r.phase = 0.0;
                r.clock = 0.0;
                r.drive = 0.0;
            }
        }
    }

    pub(crate) fn step(&mut self, op: &Operation, inputs: &[f64]) -> f64 {
        match &mut self.model {
            Model::Spectral(s) => s.step(op, self.rate, inputs),
            Model::Scanned(r) => r.step(self.rate, inputs),
        }
    }
}

#[derive(Clone)]
struct Spectrum {
    fft: RealFft,
    window: Vec<f64>,
    overlap: Vec<f64>,
    phases: Vec<f64>,
    cursor: usize,
    started: bool,
}

impl Spectrum {
    fn step(&mut self, op: &Operation, rate: f64, inputs: &[f64]) -> f64 {
        let [hz, position, morph, tilt, speed] = inputs[..5] else {
            unreachable!()
        };
        if !(hz > 0.0
            && hz < rate / 2.0
            && (0.0..=1.0).contains(&position)
            && (0.0..=1.0).contains(&morph)
            && (-1.0..=1.0).contains(&tilt)
            && (0.0..=2.0).contains(&speed))
        {
            return f64::NAN;
        }
        if self.cursor == 0 {
            let Operation::Spectral {
                frames,
                morph_frames,
                source_rate,
                reference_hz,
                ..
            } = op
            else {
                unreachable!()
            };
            let ratio = hz / reference_hz;
            let scale = ratio * *source_rate as f64 / rate;
            if !(scale * BINS as f64).is_finite() {
                return f64::NAN;
            }
            let first = frame_at(frames, position);
            let second = morph_frames.as_ref().map(|b| frame_at(b, position));
            let value = |i| {
                let a = first(i);
                match &second {
                    Some(other) => a + morph * (other(i) - a),
                    None => a,
                }
            };
            self.fft.spectrum.fill(Complex::default());
            for (i, phase) in self.phases.iter_mut().enumerate() {
                if !self.started {
                    *phase = value(3 * i + 2);
                }
                let frequency = value(3 * i + 1) * ratio * speed;
                let target = (i as f64 * scale).round_ties_even() as usize;
                if target < BINS && frequency < rate / 2.0 {
                    let gain =
                        value(3 * i) * (1.0 + tilt * (2.0 * i as f64 / (BINS - 1) as f64 - 1.0));
                    let sign = if (target + i) % 2 == 0 { 1.0 } else { -1.0 };
                    self.fft.spectrum[target] += Complex::from_polar(gain * sign, *phase);
                }
                *phase = (*phase + frequency * (TAU * HOP as f64 / rate)).rem_euclid(TAU);
                if !phase.is_finite() {
                    return f64::NAN;
                }
            }
            self.fft.spectrum[0].im = 0.0;
            self.fft.spectrum[BINS - 1].im = 0.0;
            if self.fft.inverse().is_err() {
                return f64::NAN;
            }
            self.overlap.copy_within(HOP.., 0);
            self.overlap[SIZE - HOP..].fill(0.0);
            for (i, x) in self.overlap.iter_mut().enumerate() {
                *x += self.fft.real[i] * self.window[i];
                if !x.is_finite() {
                    return f64::NAN;
                }
            }
            self.started = true;
        }
        let sample = self.overlap[self.cursor];
        self.cursor = (self.cursor + 1) % HOP;
        sample
    }
}

fn frame_at(bank: &[Vec<f64>], position: f64) -> impl Fn(usize) -> f64 {
    let index = position * (bank.len() - 1) as f64;
    let left = &bank[index.floor() as usize];
    let right = &bank[index.ceil() as usize];
    move |i| left[i] + index.fract() * (right[i] - left[i])
}

#[derive(Clone)]
struct Ring {
    initial: Vec<f64>,
    path: Vec<usize>,
    past: Vec<f64>,
    current: Vec<f64>,
    momentum: Vec<f64>,
    phase: f64,
    clock: f64,
    drive: f64,
}

impl Ring {
    fn step(&mut self, rate: f64, inputs: &[f64]) -> f64 {
        let [hz, mass, tension, damping, drive] = inputs[..5] else {
            unreachable!()
        };
        if !((0.0..rate / 2.0).contains(&hz)
            && (0.25..=4.0).contains(&mass)
            && (0.0..=1.0).contains(&tension)
            && (0.0..=1.0).contains(&damping)
            && drive.is_finite())
        {
            return f64::NAN;
        }
        let n = self.path.len();
        let cursor = self.phase / rate * n as f64;
        let index = cursor as usize;
        let read = |i| self.past[i] + self.clock / rate * (self.current[i] - self.past[i]);
        let left = read(self.path[index % n]);
        let right = read(self.path[(index + 1) % n]);
        let sample = left + cursor.fract() * (right - left);
        self.phase = (self.phase + hz) % rate;
        self.clock += rate.min(200.0);
        self.drive += drive;
        if !self.drive.is_finite() {
            return f64::NAN;
        }
        if self.clock >= rate {
            self.clock -= rate;
            self.past.copy_from_slice(&self.current);
            let angle = (tension / mass).sqrt() * 0.25;
            let (s, c) = angle.sin_cos();
            let count = self.current.len();
            for i in 0..count {
                self.current[i] += self.drive * (f64::from(i == 0) - 1.0 / count as f64);
                self.momentum[i] *= 1.0 - damping;
            }
            self.drive = 0.0;
            // Orthogonal half steps conserve energy even under modulation.
            for i in (0..count).chain((0..count).rev()) {
                let j = (i + 1) % count;
                let difference = (self.current[i] - self.current[j]) / SQRT_2;
                let delta = ((c - 1.0) * difference + s * self.momentum[i]) / SQRT_2;
                self.momentum[i] = c * self.momentum[i] - s * difference;
                self.current[i] += delta;
                self.current[j] -= delta;
                if !self.current[i].is_finite() || !self.current[j].is_finite() {
                    return f64::NAN;
                }
            }
        }
        sample
    }
}
