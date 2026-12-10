//! Eight-times all-pass oversampling around a cascade of hysteretic shapers.

use super::rectifier::{EVEN, ODD, TAIL_THRESHOLD};
use crate::error::{NativeError, NativeResult};
use numpy::ndarray::Array2;
use pyo3::{PyResult, exceptions::PyValueError, pyclass, pymethods};
use std::sync::OnceLock;

const RESAMPLER_WIDTH: usize = 27;
const STAGE_WIDTH: usize = 5;

#[derive(Clone)]
pub(super) struct HysteresisDistortion {
    kernel: HysteresisKernel,
    pub(super) states: Array2<f64>,
}

impl HysteresisDistortion {
    pub(super) fn new(channels: usize, values: [f64; 4], rate: f64) -> PyResult<Self> {
        let [stages, input_gain, depth, tone] = values;
        if !(1.0..=4.0).contains(&stages) || stages.fract() != 0.0 {
            return Err(PyValueError::new_err("Invalid hysteresis stage count"));
        }
        let kernel = HysteresisKernel::new(rate, input_gain, depth, tone, stages as usize)?;
        Ok(Self {
            states: Array2::zeros((channels, kernel.state_width())),
            kernel,
        })
    }

    pub(super) fn same_definition(&self, other: &Self) -> bool {
        self.kernel == other.kernel && self.states.raw_dim() == other.states.raw_dim()
    }

    pub(super) fn process(&mut self, audio: &mut [f64], ended: bool) -> NativeResult<bool> {
        let mut drained = ended;
        for (sample, mut memory) in audio.iter_mut().zip(self.states.rows_mut()) {
            let memory = memory.as_slice_mut().expect("contiguous hysteresis state");
            let (output, channel_drained) = self.kernel.step(*sample, memory, ended)?;
            *sample = output;
            drained &= channel_drained;
        }
        Ok(drained)
    }
}

#[pyclass(frozen, module = "enge._native")]
#[derive(Clone, PartialEq)]
pub(crate) struct HysteresisKernel {
    table: &'static [f32; 256],
    input_gain: f32,
    tone_pole: f32,
    table_slope: f32,
    smooth: f32,
    dc_scale: f32,
    dc_feedback: f32,
    stages: usize,
}

#[pymethods]
impl HysteresisKernel {
    #[new]
    fn new(rate: f64, input_gain: f64, depth: f64, tone: f64, stages: usize) -> PyResult<Self> {
        if !rate.is_finite()
            || rate <= 0.0
            || !(1..=4).contains(&stages)
            || [input_gain, depth, tone]
                .into_iter()
                .any(|v| !(0.0..=1.0).contains(&v))
        {
            return Err(PyValueError::new_err(
                "Invalid hysteresis distortion settings",
            ));
        }
        let tone_octaves = 0.09_f32.mul_add((tone * 100.0) as f32, -4.0);
        let period = rate.recip() as f32;
        let tone_pole = ((-440.0 * std::f32::consts::TAU * period) * tone_octaves.exp2()).exp();
        let oversampled_rate = (8.0 * rate) as f32;
        let dc = 125.663_704 / oversampled_rate;
        let smooth = (-100.0 / oversampled_rate).exp();
        let table = SIGMOID.get_or_init(|| {
            std::array::from_fn(|i| {
                let exp = (0.078125 * i as f32 - 10.0).exp();
                exp / (exp + 1.0)
            })
        });
        Ok(Self {
            table,
            input_gain: input_gain as f32,
            tone_pole,
            table_slope: 2.55_f32.mul_add((depth * 100.0) as f32, 25.5),
            smooth,
            dc_scale: (1.0 + dc).recip(),
            dc_feedback: 1.0 - dc,
            stages,
        })
    }

    #[getter]
    fn state_width(&self) -> usize {
        1 + 2 * RESAMPLER_WIDTH + self.stages * STAGE_WIDTH
    }

    fn process(
        &self,
        source: Vec<f64>,
        mut memory: Vec<Vec<f64>>,
        ended: bool,
    ) -> PyResult<(Vec<f64>, Vec<Vec<f64>>, bool)> {
        if source.len() != memory.len() || memory.iter().any(|row| row.len() != self.state_width())
        {
            return Err(PyValueError::new_err("Invalid hysteresis distortion state"));
        }
        let mut drained = ended;
        let mut output = source;
        for (value, row) in output.iter_mut().zip(&mut memory) {
            let (sample, channel_drained) = self.step(*value, row, ended)?;
            *value = sample;
            drained &= channel_drained;
        }
        Ok((output, memory, drained))
    }
}

impl HysteresisKernel {
    fn step(&self, input: f64, memory: &mut [f64], ended: bool) -> NativeResult<(f64, bool)> {
        let (tone_state, rest) = memory.split_first_mut().expect("tone filter state");
        let (up, rest) = rest.split_at_mut(RESAMPLER_WIDTH);
        let (down, stages) = rest.split_at_mut(RESAMPLER_WIDTH);
        let driven = input as f32 * self.input_gain;
        let tone = self.tone_pole.mul_add(*tone_state as f32 - driven, driven);
        *tone_state = f64::from(tone);
        let [up2, up4, up8] = resampler_bands(up);
        let at_two = pipeline([tone; 2], up2);
        let at_four = at_two.map(|v| allpass([v; 2], up4, &TWO_TO_FOUR));
        let at_eight = at_four.map(|pair| pair.map(|v| allpass([v; 2], up8, &FOUR_TO_EIGHT)));
        let [down2, down4, down8] = resampler_bands(down);
        let at_four = at_eight.map(|pairs| {
            pairs.map(|v| {
                let [even, odd] = v.map(|value| self.shape(value, stages));
                average(allpass([odd, even], down8, &FOUR_TO_EIGHT))
            })
        });
        let at_two = at_four.map(|[even, odd]| average(allpass([odd, even], down4, &TWO_TO_FOUR)));
        let [even, odd] = at_two;
        let output = f64::from(average(pipeline([odd, even], down2)));
        if !output.is_finite() {
            return Err(NativeError::Message(
                "Non-finite hysteresis distortion output",
            ));
        }
        let drained = ended
            && output.abs() < TAIL_THRESHOLD
            && tone_state.abs() < TAIL_THRESHOLD
            && up
                .iter()
                .chain(down.iter())
                .all(|v| v.abs() < TAIL_THRESHOLD)
            && stages
                .chunks_exact(STAGE_WIDTH)
                .all(|s| s[0].abs() < TAIL_THRESHOLD && s[4].abs() < TAIL_THRESHOLD);
        Ok((output, drained))
    }

    fn shape(&self, mut sample: f32, memory: &mut [f64]) -> f32 {
        for stage in memory.chunks_exact_mut(STAGE_WIDTH) {
            let previous = stage[0] as f32;
            let high = if sample < -0.25 && sample < previous {
                1.0
            } else if sample > 0.25 && sample > previous {
                0.0
            } else {
                stage[1] as f32
            };
            let blend = (1.0 - self.smooth).mul_add(high, self.smooth * stage[2] as f32);
            let index = self.table_slope.mul_add(sample, 127.5).clamp(0.0, 255.0);
            let lower = index as usize;
            let first = self.table[lower];
            let second = self.table[(lower + 1).min(255)];
            let shaped = (index - lower as f32).mul_add(second - first, first - blend);
            let dc = self.dc_scale
                * self
                    .dc_feedback
                    .mul_add(stage[4] as f32, 2.0 * (shaped - stage[3] as f32));
            stage.copy_from_slice(&[sample, high, blend, shaped, dc].map(f64::from));
            sample = dc;
        }
        sample
    }
}

fn resampler_bands(memory: &mut [f64]) -> [&mut [f64]; 3] {
    let (base, higher) = memory.split_at_mut(16);
    let (mid, high) = higher.split_at_mut(6);
    [base, mid, high]
}

fn pipeline(input: [f32; 2], memory: &mut [f64]) -> [f32; 2] {
    let (history, delay) = memory.split_at_mut(14);
    let result = [delay[0] as f32, delay[1] as f32];
    delay.copy_from_slice(&allpass(input, history, &BASE_BAND).map(f64::from));
    result
}

fn allpass(mut signal: [f32; 2], memory: &mut [f64], coefficients: &[f32]) -> [f32; 2] {
    let (previous, stages) = memory.split_at_mut(2);
    let mut previous_input = [previous[0] as f32, previous[1] as f32];
    previous.copy_from_slice(&signal.map(f64::from));
    for (index, (&coefficient, previous_output)) in coefficients.iter().zip(stages).enumerate() {
        let lane = index % 2;
        let last = *previous_output as f32;
        signal[lane] = (signal[lane] - last).mul_add(coefficient, previous_input[lane]);
        previous_input[lane] = last;
        *previous_output = f64::from(signal[lane]);
    }
    signal
}

fn average([first, second]: [f32; 2]) -> f32 {
    0.5 * (first + second)
}

const BASE_BAND: [f32; 12] = {
    let mut interleaved = [0.0; 12];
    let mut i = 0;
    while i < 6 {
        interleaved[2 * i] = EVEN[i] as f32;
        interleaved[2 * i + 1] = ODD[i] as f32;
        i += 1;
    }
    interleaved
};
const TWO_TO_FOUR: [f32; 4] = [0.041_893_993, 0.168_903_48, 0.390_560_78, 0.743_895_77];
const FOUR_TO_EIGHT: [f32; 3] = [0.055_748_682, 0.243_051_2, 0.646_699_13];
static SIGMOID: OnceLock<[f32; 256]> = OnceLock::new();
