//! Wrapping mono sample grains. Only the launch cursor stops on freeze.

use crate::error::{NativeError, NativeResult};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;
use ufor::effects::granular;

#[derive(Clone)]
pub(crate) struct Slot {
    audio: Arc<[f64]>,
    speed: f64,
    capacity: usize,
    voices: Vec<Voice>,
    free: usize,
    pub(crate) start: usize,
    pub(crate) order: Vec<usize>,
}

impl Slot {
    pub(crate) fn prepare(
        audio: &[f64],
        speed: f64,
        start: usize,
        capacity: usize,
        voices: usize,
    ) -> PyResult<Self> {
        if !(1..=4096).contains(&capacity)
            || audio.is_empty()
            || speed <= 0.0
            || !audio.iter().all(|v| v.is_finite())
        {
            return Err(PyValueError::new_err("Invalid granular recording or limit"));
        }
        Ok(Self {
            audio: audio.into(),
            speed,
            start,
            capacity,
            voices: (0..voices)
                .map(|_| Voice {
                    cursor: 0.0,
                    phase: 1.0,
                    grains: Vec::with_capacity(capacity),
                })
                .collect(),
            free: capacity,
            order: (0..voices).collect(),
        })
    }

    pub(crate) fn same_definition(&self, other: &Self) -> bool {
        self.audio == other.audio
            && self.speed == other.speed
            && self.start == other.start
            && self.capacity == other.capacity
            && self.voices.len() == other.voices.len()
    }

    pub(crate) fn reset(&mut self, voice: usize) {
        let state = &mut self.voices[voice];
        state.cursor = 0.0;
        state.phase = 1.0;
        state.grains.clear();
        let i = self
            .order
            .iter()
            .position(|v| *v == voice)
            .expect("prepared voice");
        self.order[i..].rotate_left(1);
    }

    pub(crate) fn begin_frame(&mut self, active: &[bool], ringing: &[bool]) {
        self.free = self.capacity;
        for (i, voice) in self.voices.iter().enumerate() {
            if active[i] && !ringing[i] {
                self.free -= voice.grains.len();
            }
        }
    }

    pub(crate) fn sample(
        &mut self,
        voice: usize,
        rate: f64,
        pitch: f64,
        parameters: [f64; 4],
    ) -> NativeResult<f64> {
        let state = &mut self.voices[voice];
        let limit = self.free + state.grains.len();
        let value = state.sample(&self.audio, rate, self.speed, pitch, parameters, limit)?;
        // A grain finishing on this frame still occupies its slot until the next.
        if state.grains.last().is_some_and(|g| g.age == 1) {
            self.free -= 1;
        }
        Ok(value)
    }
}

type GrainState = (f64, usize, usize, f64);
type VoiceState = (f64, f64, Vec<GrainState>);

#[derive(Clone, Copy)]
struct Grain {
    position: f64,
    age: usize,
    length: usize,
    gain: f64,
}

pub(crate) struct Voice {
    cursor: f64,
    phase: f64,
    grains: Vec<Grain>,
}

// Keep the full reservation through snapshot restore, even for idle voices.
impl Clone for Voice {
    fn clone(&self) -> Self {
        let mut grains = Vec::with_capacity(self.grains.capacity());
        grains.extend_from_slice(&self.grains);
        Self {
            cursor: self.cursor,
            phase: self.phase,
            grains,
        }
    }
}

impl Voice {
    fn restore(state: VoiceState, frames: usize, capacity: usize) -> PyResult<Self> {
        let (cursor, phase, active) = state;
        if !(0.0..frames as f64).contains(&cursor)
            || !(0.0..=1.0).contains(&phase)
            || capacity > 4096
            || active.len() > capacity
            || active.iter().any(|&(p, age, len, gain)| {
                !(0.0..frames as f64).contains(&p)
                    || age >= len
                    || len < 2
                    || !(0.0..=1.0).contains(&gain)
            })
        {
            return Err(PyValueError::new_err("Invalid granular voice state"));
        }
        let mut grains = Vec::with_capacity(capacity);
        grains.extend(
            active
                .into_iter()
                .map(|(position, age, length, gain)| Grain {
                    position,
                    age,
                    length,
                    gain,
                }),
        );
        Ok(Self {
            cursor,
            phase,
            grains,
        })
    }

    pub(crate) fn sample(
        &mut self,
        audio: &[f64],
        rate: f64,
        speed: f64,
        pitch: f64,
        parameters: [f64; 4],
        capacity: usize,
    ) -> NativeResult<f64> {
        let [position, freeze, duration, density] = parameters;
        let step = pitch * speed;
        if !(0.0..=1.0).contains(&position)
            || !(0.0..=1.0).contains(&freeze)
            || !(0.001..=2.0).contains(&duration)
            || !(0.1..=1000.0).contains(&density)
            || density > rate
            || step <= 0.0
            || !step.is_finite()
        {
            return Err(NativeError::Message("Invalid granular playback parameters"));
        }
        let span = audio.len() as f64;
        let (launch, phase) = if self.phase == 1.0 {
            (true, 0.0)
        } else {
            granular::advance(self.phase, density, rate)
        };
        self.phase = phase;
        if launch && self.grains.len() < capacity {
            self.grains.push(Grain {
                position: (self.cursor + position * span) % span,
                age: 0,
                length: (duration * rate).round_ties_even().max(2.0) as usize,
                gain: granular::overlap_gain(density, duration),
            });
        }
        if freeze < 0.5 {
            self.cursor = (self.cursor + speed) % span;
        }
        let mut result = 0.0;
        self.grains.retain_mut(|grain| {
            let i = grain.position as usize;
            let a = audio[i];
            let b = audio[(i + 1) % audio.len()];
            let value = a + (grain.position - i as f64) * (b - a);
            result += value * granular::window(grain.age, grain.length) * grain.gain;
            grain.position = (grain.position + step) % span;
            grain.age += 1;
            grain.age < grain.length
        });
        Ok(result)
    }
}

#[pyfunction]
pub(crate) fn render_granular<'py>(
    py: Python<'py>,
    audio: PyReadonlyArray1<'_, f64>,
    rates: (u32, u32),
    state: VoiceState,
    controls: PyReadonlyArray2<'_, f64>,
    capacity: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, VoiceState)> {
    let audio = audio.as_slice()?;
    let controls = controls.as_array();
    let (native, rate) = rates;
    if native == 0 || rate == 0 || controls.ncols() != 5 {
        return Err(PyValueError::new_err("Invalid granular rates or controls"));
    }
    let mut voice = Voice::restore(state, audio.len(), capacity)?;
    let speed = native as f64 / rate as f64;
    let mut output = Vec::with_capacity(controls.nrows());
    for row in controls.rows() {
        output.push(voice.sample(
            audio,
            rate as f64,
            speed,
            row[0],
            [row[1], row[2], row[3], row[4]],
            capacity,
        )?);
    }
    let active = voice
        .grains
        .into_iter()
        .map(|g| (g.position, g.age, g.length, g.gain))
        .collect();
    Ok((output.into_pyarray(py), (voice.cursor, voice.phase, active)))
}
