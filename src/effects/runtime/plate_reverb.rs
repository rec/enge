//! Stereo plate tank based on the Dattorro diffuser and cross-fed delay topology.

use crate::error::{NativeError, NativeResult};
use pyo3::{PyResult, exceptions::PyValueError, pyclass, pymethods};
use std::sync::OnceLock;

const TAIL_THRESHOLD: f32 = 1e-12;
const RETENTION: f32 = 0.999;
const MAX_DELAY: usize = 65536;
const TABLE_SIZE: usize = 65536;

type PlateMemory = (usize, Vec<f32>, Vec<Vec<f32>>);

#[derive(Clone, PartialEq)]
struct Settings {
    rate: f32,
    steps: [f32; 13],
}

#[pyclass(module = "enge._native")]
#[derive(Clone)]
pub(crate) struct PlateReverb {
    settings: Settings,
    sides: [Side; 2],
    taps: [[usize; 7]; 2],
    cursor: usize,
    controls: [f32; 13],
    phase: f32,
    sine: &'static [f32],
}

#[pymethods]
impl PlateReverb {
    #[new]
    pub(crate) fn new(rate: f64, values: [f64; 10]) -> PyResult<Self> {
        let [
            predelay,
            input,
            dry,
            wet,
            tone,
            damping,
            density,
            decay,
            frequency,
            depth,
        ] = values;
        if !(100.0..=(i32::MAX as f64)).contains(&rate)
            || !(0.0..=10.0).contains(&predelay)
            || [input, dry, wet].iter().any(|v| !(0.0..=1.0).contains(v))
            || !(1.0..=20000.0).contains(&tone)
            || !(10.0..=20000.0).contains(&damping)
            || [density, decay].iter().any(|v| !(0.0..1.0).contains(v))
            || !(0.01..=4.0).contains(&frequency)
            || !(0.0..=0.01).contains(&depth)
        {
            return Err(PyValueError::new_err("Invalid plate reverb settings"));
        }
        let rate = rate as f32;
        let pole = |frequency: f64| (-std::f32::consts::TAU * frequency as f32 / rate).exp();
        let steps = [
            1e-5 * (dry * 100.0) as f32,
            1e-5 * (wet * 100.0) as f32,
            1e-5 * (input * 100.0) as f32,
            1e-6 * (predelay * 1000.0) as f32,
            0.001 * pole(tone),
            0.001 * pole(100.0),
            1e-5 * 75.0,
            1e-5 * 62.5,
            1e-5 * (density * 100.0) as f32,
            1e-5 * (decay * 100.0) as f32,
            0.001 * frequency as f32,
            1e-6 * (depth * 1000.0) as f32,
            0.001 * pole(damping),
        ];
        let predelay_frames =
            ((rate * steps[3] / (1.0 - RETENTION)).ceil() as usize + 1).min(MAX_DELAY);
        let taps = TAP_REFERENCE.map(|side| side.map(|count| frames(count / REFERENCE_RATE, rate)));
        let sides =
            std::array::from_fn(|index| Side::new(index, predelay_frames, depth, rate, &taps));
        let sine = SINE.get_or_init(|| {
            (0..TABLE_SIZE)
                .map(|index| (index as f32 * (std::f32::consts::TAU / TABLE_SIZE as f32)).sin())
                .collect()
        });
        Ok(Self {
            settings: Settings { rate, steps },
            sides,
            taps,
            cursor: 0,
            controls: [0.0; 13],
            phase: 0.0,
            sine,
        })
    }

    fn advance(&mut self, input: [f64; 2], ended: bool) -> PyResult<([f64; 2], bool)> {
        let mut output = input;
        let drained = self.process(&mut output, ended)?;
        Ok((output, drained))
    }

    pub(crate) fn export_state(&self) -> PlateMemory {
        let mut scalars = self.controls.to_vec();
        scalars.push(self.phase);
        let mut rings = Vec::new();
        for side in &self.sides {
            scalars.extend(side.filter);
            scalars.extend(side.head.state());
            rings.extend(side.delays.iter().map(|delay| delay.samples.clone()));
        }
        (self.cursor, scalars, rings)
    }

    pub(crate) fn import_state(&mut self, memory: PlateMemory) -> PyResult<()> {
        let (cursor, scalars, rings) = memory;
        if scalars.len() != 30
            || scalars.iter().any(|v| !v.is_finite())
            || !(0.0..1.0).contains(&scalars[13])
            || rings.len() != 20
            || self
                .sides
                .iter()
                .flat_map(|s| &s.delays)
                .zip(&rings)
                .any(|(delay, samples)| {
                    samples.len() != delay.samples.len() || samples.iter().any(|v| !v.is_finite())
                })
        {
            return Err(PyValueError::new_err("Invalid plate reverb snapshot"));
        }
        let heads = [
            Head::restore(&scalars[17..22])?,
            Head::restore(&scalars[25..30])?,
        ];
        self.cursor = cursor;
        self.controls.copy_from_slice(&scalars[..13]);
        self.phase = scalars[13];
        for (index, side) in self.sides.iter_mut().enumerate() {
            let first = 14 + index * 8;
            side.filter.copy_from_slice(&scalars[first..first + 3]);
            side.head = heads[index];
        }
        for (delay, samples) in self
            .sides
            .iter_mut()
            .flat_map(|side| &mut side.delays)
            .zip(rings)
        {
            delay.active = samples.iter().filter(|v| v.abs() >= TAIL_THRESHOLD).count();
            delay.samples = samples;
        }
        Ok(())
    }
}

impl PlateReverb {
    pub(super) fn same_definition(&self, other: &Self) -> bool {
        self.settings == other.settings
    }

    pub(super) fn process(&mut self, audio: &mut [f64], ended: bool) -> NativeResult<bool> {
        for (control, increment) in self.controls.iter_mut().zip(self.settings.steps) {
            *control = RETENTION.mul_add(*control, increment);
        }
        let [
            dry,
            wet,
            input,
            predelay,
            low,
            high,
            first,
            second,
            density,
            decay,
            rate,
            depth,
            damping,
        ] = self.controls;
        let phase = self.phase + rate / self.settings.rate;
        self.phase = phase.fract();
        let index = |phase: f32| ((phase * TABLE_SIZE as f32) as usize).min(TABLE_SIZE - 1);
        let position = (self.phase + 0.25).fract();
        let [left, right] = &mut self.sides;
        let tick = self.cursor;
        let left_feedback = right.delays[TAIL].read(tick, left.feedback_delay);
        let right_feedback = left.delays[TAIL].read(tick, right.feedback_delay);
        let settings = TankSettings {
            tick,
            predelay: ((predelay * self.settings.rate) as usize).min(MAX_DELAY),
            low,
            high,
            first,
            second,
            density,
            decay,
            damping,
            fade_step: ((0.01 * self.settings.rate) as usize as f32).recip(),
        };
        left.process(
            audio[0] as f32 * input,
            left_feedback,
            self.sine[index(self.phase)] * depth,
            self.settings.rate,
            &settings,
        );
        right.process(
            audio[1] as f32 * input,
            right_feedback,
            self.sine[index(position)] * depth,
            self.settings.rate,
            &settings,
        );
        let [l, r] = self.taps;
        let returns = [
            tank_return(right, left, l, tick),
            tank_return(left, right, r, tick),
        ];
        for (sample, returned) in audio.iter_mut().zip(returns) {
            *sample = f64::from((wet * returned).mul_add(0.6, *sample as f32 * dry));
            if !sample.is_finite() {
                return Err(NativeError::Message("Non-finite plate reverb output"));
            }
        }
        self.cursor = tick.wrapping_add(1);
        Ok(ended
            && self.sides.iter().all(|side| {
                side.delays.iter().all(|d| d.active == 0)
                    && side.filter.iter().all(|v| v.abs() < TAIL_THRESHOLD)
                    && side.head.previous.abs() < TAIL_THRESHOLD
            }))
    }
}

#[derive(Clone)]
struct Side {
    delays: [Delay; 10],
    diffusion: [usize; 4],
    modulation_delay: f32,
    damping_delay: usize,
    tail_diffusion: usize,
    feedback_delay: usize,
    filter: [f32; 3],
    head: Head,
}

struct TankSettings {
    tick: usize,
    predelay: usize,
    low: f32,
    high: f32,
    first: f32,
    second: f32,
    density: f32,
    decay: f32,
    damping: f32,
    fade_step: f32,
}

impl Side {
    fn new(index: usize, predelay: usize, depth: f64, rate: f32, taps: &[[usize; 7]; 2]) -> Self {
        let diffusion = DIFFUSION_SECONDS[index].map(|s| frames(s, rate).max(1));
        let modulation_delay = MODULATION_SECONDS[index];
        let damping_delay = frames(DAMPING_SECONDS[index], rate);
        let tail_diffusion = frames(TAIL_DIFFUSION_SECONDS[index], rate).max(1);
        let feedback_delay = frames(FEEDBACK_SECONDS[index], rate) + 1;
        let tank_taps = taps[1 - index];
        let cross_taps = taps[index];
        let maximums = [
            predelay,
            diffusion[0],
            diffusion[1],
            diffusion[2],
            diffusion[3],
            frames(modulation_delay + depth as f32 + 0.0001, rate),
            damping_delay
                .max(tank_taps[0])
                .max(tank_taps[1])
                .max(cross_taps[4]),
            tank_taps[2].max(cross_taps[5]),
            tail_diffusion,
            (frames(FEEDBACK_SECONDS[1 - index], rate) + 1)
                .max(tank_taps[3])
                .max(cross_taps[6]),
        ];
        Self {
            delays: maximums.map(Delay::new),
            diffusion,
            modulation_delay,
            damping_delay,
            tail_diffusion,
            feedback_delay,
            filter: [0.0; 3],
            head: Head::default(),
        }
    }

    fn process(
        &mut self,
        input: f32,
        feedback: f32,
        modulation: f32,
        rate: f32,
        settings: &TankSettings,
    ) {
        let tick = settings.tick;
        self.delays[0].write(tick, input);
        let delayed = self.delays[0].read(tick, settings.predelay);
        let [low, high, damping] = &mut self.filter;
        *low = settings.low.mul_add(*low, delayed);
        let next_high = settings.high.mul_add(*high, *low * (1.0 - settings.low));
        let high_gain = 0.5 * (1.0 + settings.high);
        let mut signal = high_gain.mul_add(next_high, -high_gain * *high);
        *high = next_high;
        let gains = [
            settings.first,
            settings.first,
            settings.second,
            settings.second,
        ];
        for (i, (&delay, &gain)) in self.diffusion.iter().zip(&gains).enumerate() {
            signal = self.delays[i + 1].allpass(tick, delay, signal, gain);
        }
        let density = settings.density;
        let decay = settings.decay;
        let added = density.mul_add(self.head.previous, decay.mul_add(feedback, signal));
        self.delays[MODULATED].write(tick, added);
        let first = (-density).mul_add(added, self.head.previous);
        let target = frames(self.modulation_delay + modulation, rate).saturating_sub(1);
        self.head
            .advance(&self.delays[MODULATED], tick, target, settings.fade_step);
        self.delays[FIRST].write(tick, first);
        let damping_pole = settings.damping;
        *damping =
            damping_pole.mul_add(*damping, self.delays[FIRST].read(tick, self.damping_delay));
        let second = *damping * (1.0 - damping_pole);
        self.delays[SECOND].write(tick, second);
        let third = self.delays[DIFFUSED].allpass(
            tick,
            self.tail_diffusion,
            decay * second,
            -(decay + 0.15).clamp(0.25, 0.5),
        );
        self.delays[TAIL].write(tick, third);
    }
}

#[derive(Clone, Copy, Default)]
struct Head {
    blend: f32,
    direction: f32,
    first: usize,
    second: usize,
    previous: f32,
}

impl Head {
    fn advance(&mut self, delay: &Delay, tick: usize, target: usize, step: f32) {
        let blend = self.blend;
        if self.direction == 0.0 {
            if blend == 0.0 && target != self.first {
                self.direction = step;
            } else if blend == 1.0 && target != self.second {
                self.direction = -step;
            }
        } else if blend == 0.0 || blend == 1.0 {
            self.direction = 0.0;
        }
        if blend >= 1.0 && target != self.second {
            self.first = target;
        }
        if blend <= 0.0 && target != self.first {
            self.second = target;
        }
        self.blend = (blend + self.direction).clamp(0.0, 1.0);
        let first = delay.read(tick, self.first);
        let second = delay.read(tick, self.second);
        self.previous = self.blend.mul_add(second - first, first);
    }

    fn state(self) -> [f32; 5] {
        [
            self.blend,
            self.direction,
            self.first as f32,
            self.second as f32,
            self.previous,
        ]
    }

    fn restore(values: &[f32]) -> PyResult<Self> {
        let [blend, direction, first, second, previous] =
            <[f32; 5]>::try_from(values).expect("five head state values");
        if !(0.0..=1.0).contains(&blend)
            || direction.abs() > 1.0
            || [first, second]
                .iter()
                .any(|v| !(0.0..=MAX_DELAY as f32).contains(v) || v.fract() != 0.0)
        {
            return Err(PyValueError::new_err("Invalid plate reverb delay head"));
        }
        Ok(Self {
            blend,
            direction,
            first: first as usize,
            second: second as usize,
            previous,
        })
    }
}

#[derive(Clone)]
struct Delay {
    samples: Vec<f32>,
    active: usize,
}

impl Delay {
    fn new(maximum: usize) -> Self {
        Self {
            samples: vec![0.0; (maximum + 1).next_power_of_two()],
            active: 0,
        }
    }

    fn read(&self, tick: usize, delay: usize) -> f32 {
        let mask = self.samples.len() - 1;
        self.samples[tick.wrapping_sub(delay.min(mask)) & mask]
    }

    fn write(&mut self, tick: usize, value: f32) {
        let index = tick & (self.samples.len() - 1);
        self.active -= usize::from(self.samples[index].abs() >= TAIL_THRESHOLD);
        self.samples[index] = value;
        self.active += usize::from(value.abs() >= TAIL_THRESHOLD);
    }

    fn allpass(&mut self, tick: usize, delay: usize, input: f32, gain: f32) -> f32 {
        let past = self.read(tick, delay);
        let value = (-gain).mul_add(past, input);
        self.write(tick, value);
        gain.mul_add(value, past)
    }
}

fn frames(seconds: f32, rate: f32) -> usize {
    ((seconds * rate) as usize).min(MAX_DELAY)
}

fn tank_return(side: &Side, cross: &Side, taps: [usize; 7], tick: usize) -> f32 {
    let [a, b, c, d, e, f, g] = taps;
    (side.delays[FIRST].read(tick, a)
        + side.delays[FIRST].read(tick, b)
        + side.delays[TAIL].read(tick, d))
        - (side.delays[SECOND].read(tick, c)
            + cross.delays[FIRST].read(tick, e)
            + cross.delays[SECOND].read(tick, f)
            + cross.delays[TAIL].read(tick, g))
}

const MODULATED: usize = 5;
const FIRST: usize = 6;
const SECOND: usize = 7;
const DIFFUSED: usize = 8;
const TAIL: usize = 9;
const REFERENCE_RATE: f32 = 29761.0;
const DIFFUSION_SECONDS: [[f32; 4]; 2] = [
    [0.004_914_485_4, 0.003_487_45, 0.012_352_743, 0.009_586_708],
    [
        0.004_628_204_7,
        0.003_703_168_6,
        0.013_116_831,
        0.009_028_259,
    ],
];
const MODULATION_SECONDS: [f32; 2] = [0.025_603_978, 0.030_509_727];
const DAMPING_SECONDS: [f32; 2] = [0.149_625_35, 0.141_695_51];
const TAIL_DIFFUSION_SECONDS: [f32; 2] = [0.060_481_84, 0.089_244_31];
const FEEDBACK_SECONDS: [f32; 2] = [0.124_995_8, 0.106_280_03];
const TAP_REFERENCE: [[f32; 7]; 2] = [
    [266.0, 2974.0, 1913.0, 1996.0, 1990.0, 187.0, 1066.0],
    [353.0, 3627.0, 1228.0, 2673.0, 2111.0, 335.0, 121.0],
];
static SINE: OnceLock<Vec<f32>> = OnceLock::new();
