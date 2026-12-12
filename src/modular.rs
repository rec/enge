//! One indexed, sample-synchronous program for voice and stream patches.
use crate::band_limited::Wavetable;
use crate::filters::Coefficients;
use crate::synthesis::Sound;
use engelfo::{signal::Operator, time::Time};
use numpy::{PyReadonlyArray2, PyReadwriteArray2};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::{collections::BTreeMap, f64::consts::FRAC_1_SQRT_2, sync::Arc};
use ufor::{
    envelfo::Waveform,
    modular::{Input, Operation, Patch},
    noise::white_sample,
    oscillator::{advance_phase, sample_at_phase},
    synth_pitch,
};

struct Program {
    patch: Patch,
    rate: f64,
    interval: Time,
    steps: Vec<(usize, Step)>,
    delays: Vec<(usize, Input)>,
    outputs: Vec<usize>,
    inputs: Vec<usize>,
}

enum Step {
    Sound(usize, Box<[Input]>),
    External,
    NoteOn,
    Noise,
    Oscillator(Waveform, Input),
    Affine(Input, f64, f64),
    Lowpass(Input, Input),
    Pitch(Input, Input),
    Sum(Input, Input),
    Product(Input, Input),
    Transform(Operator, Input),
    Latch(Input, Input),
    And(Input, Input),
    Or(Input, Input),
    Not(Input),
    Pulse(Input, i64),
    Clock(i64, i64),
}

impl Program {
    fn prepare(
        patch: Patch,
        rate: i64,
        tables: BTreeMap<usize, PyRef<'_, Wavetable>>,
    ) -> PyResult<(Self, Vec<Sound>)> {
        let schedule = patch
            .prepare(Some(rate))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut inputs = Vec::new();
        let mut sounds = Vec::new();
        let mut steps = Vec::with_capacity(schedule.order.len());
        for i in schedule.order {
            let j = &schedule.inputs[i];
            use Operation::*;
            let step = match &patch.modules[i].operation {
                NotePitch {}
                | NoteGate {}
                | Control { .. }
                | Generator { .. }
                | AudioInput { .. } => {
                    inputs.push(i);
                    Step::External
                }
                NoteOn {} => Step::NoteOn,
                Noise {} => Step::Noise,
                Saw { .. } => Step::Oscillator(Waveform::Triangle, j["frequency_hz"]),
                Sine { .. } => Step::Oscillator(Waveform::Sine, j["frequency_hz"]),
                Affine { scale, offset, .. } => Step::Affine(j["input"], *scale, *offset),
                Lowpass { .. } => Step::Lowpass(j["input"], j["cutoff_hz"]),
                Pitch { .. } => Step::Pitch(j["base_hz"], j["cents"]),
                Sum { .. } => Step::Sum(j["a"], j["b"]),
                Product { .. } => Step::Product(j["input"], j["gain"]),
                Threshold { lower, upper, .. } => Step::Transform(
                    Operator::Threshold {
                        input: "input".into(),
                        lower: *lower,
                        upper: *upper,
                    },
                    j["input"],
                ),
                Quantize { step, origin, .. } => Step::Transform(
                    Operator::Quantize {
                        input: "input".into(),
                        step: *step,
                        origin: *origin,
                    },
                    j["input"],
                ),
                Slew { rise, fall, .. } => Step::Transform(
                    Operator::Slew {
                        input: "input".into(),
                        rise: *rise,
                        fall: *fall,
                        initial: None,
                    },
                    j["input"],
                ),
                Latch { .. } => Step::Latch(j["input"], j["gate"]),
                And { .. } => Step::And(j["a"], j["b"]),
                Or { .. } => Step::Or(j["a"], j["b"]),
                Not { .. } => Step::Not(j["gate"]),
                Pulse { frames, .. } => Step::Pulse(j["gate"], *frames),
                Clock {
                    period_frames,
                    subdivisions,
                } => Step::Clock(*period_frames, *subdivisions),
                Delay { .. } => unreachable!("delays have a separate schedule"),
                op => {
                    let (sound, names) =
                        Sound::prepare(op, rate as f64, tables.get(&i).map(|w| &**w))?;
                    let index = sounds.len();
                    sounds.push(sound);
                    Step::Sound(index, names.iter().map(|name| j[*name]).collect())
                }
            };
            steps.push((i, step));
        }
        inputs.sort_unstable();
        let delays = schedule
            .delays
            .iter()
            .map(|&i| (i, schedule.inputs[i]["input"]))
            .collect();
        let outputs = schedule.outputs.into_values().collect();
        Ok((
            Self {
                patch,
                rate: rate as f64,
                steps,
                inputs,
                outputs,
                delays,
                interval: Time::new(1, rate).map_err(|e| PyValueError::new_err(e.to_string()))?,
            },
            sounds,
        ))
    }
}

#[derive(Clone, Default)]
struct Memory {
    pair: [f64; 2],
    gate: bool,
    pending: i64,
    coefficients: Coefficients,
}

impl Memory {
    fn rising(&mut self, gate: f64) -> bool {
        let previous = self.gate;
        self.gate = gate == 1.0;
        self.gate && !previous
    }
}

#[derive(Clone, Copy)]
pub(crate) enum VoiceInput {
    Pitch,
    Gate,
    Parameter(usize),
}

#[pyclass]
#[derive(Clone)]
pub(crate) struct ModularPatch {
    program: Arc<Program>,
    memory: Vec<Memory>,
    sounds: Vec<Sound>,
    values: Vec<f64>,
    // enveLFO accepts a map of named signals. Reuse one input for unary operators.
    signal: BTreeMap<String, f64>,
    age: u64,
    key: u64,
    fault: Option<usize>,
}

impl ModularPatch {
    pub(crate) fn voice_inputs(&self, parameter_count: usize) -> PyResult<Vec<VoiceInput>> {
        let mut next = 2;
        self.program
            .inputs
            .iter()
            .map(|&i| match self.program.patch.modules[i].operation {
                Operation::NotePitch {} => Ok(VoiceInput::Pitch),
                Operation::NoteGate {} => Ok(VoiceInput::Gate),
                Operation::Control { .. } | Operation::Generator { .. }
                    if next < parameter_count =>
                {
                    next += 1;
                    Ok(VoiceInput::Parameter(next - 1))
                }
                _ => Err(PyValueError::new_err("Invalid modular voice input")),
            })
            .collect()
    }

    pub(crate) fn reset(&mut self, key: u64) {
        self.age = 0;
        self.key = key;
        self.fault = None;
        self.memory.fill(Memory::default());
        for sound in &mut self.sounds {
            sound.reset();
        }
        self.values.fill(0.0);
    }

    pub(crate) fn same_definition(&self, other: &Self) -> bool {
        self.program.rate == other.program.rate && self.program.patch == other.program.patch
    }

    pub(crate) fn step(&mut self, inputs: &[f64]) -> f64 {
        if self.fault.is_some() {
            return 0.0;
        }
        self.begin_frame();
        let p = &self.program;
        for (&i, &value) in p.inputs.iter().zip(inputs) {
            self.values[i] = value;
        }
        for &(i, ref step) in &p.steps {
            let read = |jack: Input| match jack {
                Input::Module(index) => self.values[index],
                Input::Constant(value) => value,
            };
            let m = &mut self.memory[i];
            let value = match *step {
                Step::Sound(index, ref jacks) => {
                    let mut inputs = [0.; 7];
                    for (dst, &src) in inputs.iter_mut().zip(jacks.iter()) {
                        *dst = read(src);
                    }
                    self.sounds[index].step(
                        &p.patch.modules[i].operation,
                        p.rate,
                        &inputs[..jacks.len()],
                        self.key ^ i as u64,
                        self.age,
                    )
                }
                Step::External => self.values[i],
                Step::NoteOn => f64::from(self.age == 0),
                Step::Noise => white_sample(self.key ^ i as u64, self.age),
                Step::Oscillator(waveform, hz) => {
                    let hz = read(hz);
                    if (0.0..p.rate * 0.5).contains(&hz) {
                        let [phase, error] = m.pair;
                        let sample = sample_at_phase(waveform, phase / p.rate, 1.0);
                        m.pair = advance_phase(phase, error, hz, p.rate).into();
                        sample
                    } else {
                        f64::NAN
                    }
                }
                Step::Affine(x, scale, offset) => offset + scale * read(x),
                Step::Lowpass(x, cutoff) => {
                    if let Ok(c) = m.coefficients.get(read(cutoff), FRAC_1_SQRT_2, p.rate) {
                        let next = c.step(read(x), m.pair);
                        m.pair = next.state;
                        if m.pair.iter().all(|v| v.is_finite()) {
                            next.low
                        } else {
                            f64::NAN
                        }
                    } else {
                        f64::NAN
                    }
                }
                Step::Pitch(base, cents) => {
                    synth_pitch::frequency(read(base), read(cents)).unwrap_or(f64::NAN)
                }
                Step::Sum(a, b) => read(a) + read(b),
                Step::Product(a, b) => read(a) * read(b),
                Step::Transform(ref op, x) => {
                    *self.signal.get_mut("input").unwrap() = read(x);
                    op.observe(
                        &self.signal,
                        (self.age != 0).then_some(self.values[i]),
                        p.interval,
                    )
                    .map_or(f64::NAN, |v| v.0)
                }
                Step::Latch(x, gate) => {
                    let capture = self.age == 0 || m.pending != 0;
                    m.pending = i64::from(m.rising(read(gate)));
                    if capture { read(x) } else { self.values[i] }
                }
                Step::And(a, b) => read(a).min(read(b)),
                Step::Or(a, b) => read(a).max(read(b)),
                Step::Not(gate) => 1.0 - read(gate),
                Step::Pulse(gate, frames) => {
                    if m.rising(read(gate)) {
                        m.pending = frames;
                    }
                    let high = m.pending > 0;
                    m.pending -= i64::from(high);
                    f64::from(high)
                }
                Step::Clock(period, divisions) => {
                    let phase =
                        (-(self.age as i128) * divisions as i128).rem_euclid(period as i128);
                    f64::from(phase < divisions as i128)
                }
            };
            if !value.is_finite() {
                self.fault = Some(i);
                return 0.0;
            }
            self.values[i] = value;
        }
        // All reads, including other delays and public taps, see the old samples.
        let mono = self.values[p.outputs[0]];
        for &(i, input) in &p.delays {
            self.memory[i].pair[0] = match input {
                Input::Module(j) => self.values[j],
                Input::Constant(x) => x,
            };
        }
        self.age += 1;
        mono
    }

    fn begin_frame(&mut self) {
        for &(i, _) in &self.program.delays {
            self.values[i] = self.memory[i].pair[0];
        }
    }
}

#[pymethods]
impl ModularPatch {
    #[new]
    pub(crate) fn new(
        document: &str,
        rate: i64,
        key: u64,
        tables: BTreeMap<usize, PyRef<'_, Wavetable>>,
    ) -> PyResult<Self> {
        let patch: Patch =
            serde_json::from_str(document).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let (program, sounds) = Program::prepare(patch, rate, tables)?;
        let program = Arc::new(program);
        let n = program.patch.modules.len();
        Ok(Self {
            program,
            sounds,
            memory: vec![Memory::default(); n],
            values: vec![0.0; n],
            signal: BTreeMap::from([("input".into(), 0.0)]),
            age: 0,
            key,
            fault: None,
        })
    }

    pub(crate) fn fault(&self) -> Option<&str> {
        self.fault
            .map(|i| self.program.patch.modules[i].name.as_str())
    }

    fn fault_frame(&self) -> Option<u64> {
        self.fault.map(|_| self.age)
    }

    fn snapshot(&self) -> Self {
        self.clone()
    }

    fn start_voice(&self, key: u64) -> Self {
        let mut voice = self.clone();
        voice.reset(key);
        voice
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    fn advance_into(
        &mut self,
        py: Python<'_>,
        inputs: &Bound<'_, PyAny>,
        outputs: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        #[cfg(feature = "allocation-audit")]
        let call = crate::heap_audit::Scope::native_call();
        let result = (|| {
            let inputs = inputs.extract::<PyReadonlyArray2<'_, f64>>()?;
            let mut outputs = outputs.extract::<PyReadwriteArray2<'_, f64>>()?;
            let inputs = inputs.as_array();
            let mut outputs = outputs.as_array_mut();
            if inputs.ncols() != self.program.inputs.len()
                || !inputs.is_standard_layout()
                || outputs.dim() != (inputs.nrows(), self.program.outputs.len())
            {
                return Err(PyValueError::new_err(
                    "Invalid modular block shape or layout",
                ));
            }
            py.detach(|| {
                #[cfg(feature = "allocation-audit")]
                let audit = crate::heap_audit::Scope::new();
                for (frame, mut output) in outputs.rows_mut().into_iter().enumerate() {
                    self.step(inputs.row(frame).as_slice().unwrap());
                    for (v, &i) in output.iter_mut().zip(&self.program.outputs) {
                        *v = if self.fault.is_some() {
                            0.0
                        } else {
                            self.values[i]
                        };
                    }
                }
                #[cfg(feature = "allocation-audit")]
                audit.finish(true);
            });
            Ok(())
        })();
        #[cfg(feature = "allocation-audit")]
        call.finish(result.is_ok());
        result
    }
}
