//! Prepared modular sound sources. Only note state changes inside the callback.
use crate::{band_limited::Wavetable, filters::Coefficients, granular, spectral_voice, waveguide};
use pyo3::{PyResult, exceptions::PyValueError};
use std::f64::consts::TAU;
use ufor::{
    modular::Operation,
    noise::{Source, white_sample},
    oscillator::advance_phase,
    synth::NoiseKind,
};

#[derive(Clone)]
pub(crate) enum Sound {
    Wave(waveguide::State),
    Spectrum(spectral_voice::State),
    Phase((f64, f64)),
    Breakpoints(Vec<f64>, Source),
    Resonator([f64; 2]),
    Formant([f64; 2], Coefficients),
    Table(Wavetable, (f64, f64)),
    Grains(granular::Slot),
}

impl Sound {
    pub(crate) fn prepare(
        op: &Operation,
        rate: f64,
        table: Option<&Wavetable>,
    ) -> PyResult<(Self, &'static [&'static str])> {
        use Operation::*;
        match op {
            Waveguide { .. } => Ok((
                Self::Wave(waveguide::State::new(op, rate)),
                &[
                    "frequency_hz",
                    "drive",
                    "pressure",
                    "position",
                    "damping",
                    "stiffness",
                    "decay_seconds",
                ],
            )),
            Spectral { .. } => Ok((
                Self::Spectrum(spectral_voice::State::new(op, rate)),
                &["frequency_hz", "position", "morph", "tilt", "phase_speed"],
            )),
            Scanned { .. } => Ok((
                Self::Spectrum(spectral_voice::State::new(op, rate)),
                &["frequency_hz", "mass", "tension", "damping", "input"],
            )),
            PhaseDistortion { .. } => Ok((
                Self::Phase((0., 0.)),
                &["frequency_hz", "breakpoint", "depth", "resonance"],
            )),
            Harmonic { .. } => Ok((
                Self::Phase((0., 0.)),
                &["frequency_hz", "ratio", "detune_cents", "drift_cents"],
            )),
            Stochastic {
                points, gaussian, ..
            } => {
                let kind = if *gaussian {
                    NoiseKind::Gaussian
                } else {
                    NoiseKind::White
                };
                let source =
                    Source::new(kind, rate).map_err(|e| PyValueError::new_err(e.to_string()))?;
                let mut sound = Self::Breakpoints(vec![0.; 3 + 2 * points], source);
                sound.reset();
                Ok((sound, &["frequency_hz", "amplitude_drift", "time_drift"]))
            }
            ModalResonator { .. } => Ok((
                Self::Resonator([0.; 2]),
                &["input", "frequency_hz", "decay_seconds"],
            )),
            Formant { .. } => Ok((
                Self::Formant([0.; 2], Coefficients::default()),
                &["input", "frequency_hz", "bandwidth_hz"],
            )),
            Wavetable { .. } => Ok((
                Self::Table(
                    table
                        .ok_or_else(|| PyValueError::new_err("Missing prepared wavetable"))?
                        .clone(),
                    (0., 0.),
                ),
                &["frequency_hz", "position"],
            )),
            Granular { samples, .. } => Ok((
                Self::Grains(granular::Slot::prepare(samples, 1., 0, 2001, 1)?),
                &[
                    "frequency_hz",
                    "position",
                    "freeze",
                    "duration_seconds",
                    "density_hz",
                ],
            )),
            _ => Err(PyValueError::new_err("Unsupported modular sound source")),
        }
    }

    pub(crate) fn reset(&mut self) {
        match self {
            Self::Wave(s) => s.reset(),
            Self::Spectrum(s) => s.reset(),
            Self::Phase(s) | Self::Table(_, s) => *s = (0., 0.),
            Self::Resonator(s) | Self::Formant(s, _) => *s = [0.; 2],
            Self::Grains(s) => s.reset(0),
            Self::Breakpoints(s, _) => {
                let n = (s.len() - 3) / 2;
                s.fill(1.);
                s[..2].fill(0.);
                for i in 0..n {
                    s[3 + i] = 1. - 4. * (i as f64 / n as f64 - 0.5).abs();
                }
            }
        }
    }

    pub(crate) fn step(&mut self, op: &Operation, rate: f64, v: &[f64], key: u64, age: u64) -> f64 {
        match self {
            Self::Wave(s) => s.step(v, key),
            Self::Spectrum(s) => s.step(op, v),
            Self::Resonator(s) => {
                let (input, hz, decay) = (v[0], v[1], v[2]);
                if hz <= 0. || decay <= 0. {
                    return f64::NAN;
                }
                if hz >= rate / 2. {
                    *s = [0.; 2];
                    return 0.;
                }
                let radius = (-1000_f64.ln() / rate / decay).exp();
                if radius >= 1. {
                    return f64::NAN;
                }
                let (sin, cos) = (TAU * (hz / rate)).sin_cos();
                let (a, b) = (radius * cos, radius * sin);
                let [x, y] = *s;
                *s = [a * x - b * y + input, b * x + a * y];
                s[0]
            }
            Self::Formant(s, cache) => {
                let Ok(c) = cache.get(v[1], v[1] / v[2], rate) else {
                    return f64::NAN;
                };
                let next = c.step(v[0], *s);
                *s = next.state;
                next.band
            }
            _ if v[0] <= 0. || v[0] >= rate / 2. => f64::NAN,
            Self::Grains(slot) => {
                let Operation::Granular { reference_hz, .. } = op else {
                    unreachable!()
                };
                slot.begin_frame(&[true], &[false]);
                slot.sample(0, rate, v[0] / reference_hz, [v[1], v[2], v[3], v[4]])
                    .unwrap_or(f64::NAN)
            }
            Self::Table(table, state) => {
                if !(0.0..=1.).contains(&v[1]) {
                    return f64::NAN;
                }
                table.sample(state, v[0], rate, v[1])
            }
            Self::Breakpoints(s, source) => breakpoints(op, s, source, rate, v, key, age),
            Self::Phase(state) => {
                let phase = state.0 / rate;
                let mut hz = v[0];
                let value = if let Operation::Harmonic { phase: offset, .. } = op {
                    let (ratio, mut cents, drift) = (v[1], v[2], v[3]);
                    if ratio <= 0. || cents.abs() > 12700. || !(0.0..=12700.).contains(&drift) {
                        return f64::NAN;
                    }
                    if drift != 0. {
                        let i = age / rate as u64;
                        let t = (age % rate as u64) as f64 / rate;
                        cents += drift
                            * (white_sample(key, i) * (1. - t) + white_sample(key, i + 1) * t);
                    }
                    hz *= ratio * (cents / 1200.).exp2();
                    if !hz.is_finite() {
                        return f64::NAN;
                    }
                    (TAU * (phase + offset)).sin() * (10. - 20. * hz / rate).clamp(0., 1.)
                } else {
                    let (point, depth, res) = (v[1], v[2], v[3]);
                    if point <= 0.
                        || point >= 1.
                        || !(0.0..=1.).contains(&depth)
                        || !(1.0..=16.).contains(&res)
                    {
                        return f64::NAN;
                    }
                    let warped = if phase < point {
                        0.5 * phase / point
                    } else {
                        0.5 + 0.5 * (phase - point) / (1. - point)
                    };
                    let angle = TAU * (phase + depth * (warped - phase));
                    let whole = res.floor();
                    let blend = res - whole;
                    (angle * whole).sin() * (1. - blend) + (angle * (whole + 1.)).sin() * blend
                };
                *state = advance_phase(state.0, state.1, hz, rate);
                value
            }
        }
    }
}

fn breakpoints(
    op: &Operation,
    s: &mut [f64],
    source: &Source,
    rate: f64,
    v: &[f64],
    key: u64,
    age: u64,
) -> f64 {
    let Operation::Stochastic {
        free, points: n, ..
    } = *op
    else {
        unreachable!()
    };
    let (hz, amp, timing) = (v[0], v[1], v[2]);
    if !(0.0..=1.).contains(&amp) || !(0.0..=1.).contains(&timing) {
        return f64::NAN;
    }
    let mut x = s[0] / rate * n as f64 * s[2];
    let mut i = 0;
    while i < n - 1 && x >= s[3 + n + i] {
        x -= s[3 + n + i];
        i += 1;
    }
    let value = s[3 + i] + (s[3 + (i + 1) % n] - s[3 + i]) * x / s[3 + n + i];
    let increment = hz / if free { s[2] } else { 1. } - s[1];
    let total = s[0] + increment;
    s[1] = (total - s[0]) - increment;
    s[0] = total % rate;
    if total >= rate {
        for j in 1..2 * n {
            let seed = key ^ ((j as u64) << 32);
            let draw = source
                .sample(seed, age, &mut [0.; 12], None)
                .unwrap_or(f64::NAN);
            s[3 + j] = if j < n {
                (s[3 + j] + amp * draw).clamp(-1., 1.)
            } else {
                (s[3 + j] + timing * draw).clamp(0.5, 2.)
            };
        }
        s[2] = s[3 + n..].iter().sum::<f64>() / n as f64;
    }
    value
}
