//! Voice-owned amplitude policy over the standalone Envelope core.

use crate::control::PreparedTempoMap;
use crate::error::{NativeError, NativeResult};
use crate::runtime::controls::{CallbackFrame, ControlBank};
use engelfo::Status;
use engelfo::envelope::{
    Envelope, EnvelopeCommand, EnvelopeCommandStorage, EnvelopeState, Phase, Retrigger,
};
use engelfo::lfo::{Command, Value};
use engelfo::stage_capture::callback::{CallbackEnvelope, CallbackEnvelopeState};
use engelfo::stage_capture::{StageEntryEnvelope, StageEntryState};
use engelfo::time::Time;
use numpy::{IntoPyArray, PyArray1, PyArray2, ndarray::Array2};
use pyo3::{exceptions::PyValueError, prelude::*};
use ufor::codec::{self, Format};
use ufor::envelfo::{self, Body, EnvelopeSegment, PreparationLimits};
use ufor::envelope::{FrameAnchor, ResolvedPhase, frame_spans, modulation_frame_spans};
use ufor::number::Rational;

type Ratio = (i64, i64);
type SpanPosition = (usize, f64, (Ratio, Ratio, Ratio), bool);

#[pyfunction]
pub(crate) fn prepare_envelope_spans<'py>(
    py: Python<'py>,
    document: &str,
    position: SpanPosition,
    start: i64,
    frames: i64,
    sample_rate: i64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let definition = codec::parse_generator(document, Format::Json, PreparationLimits::default())
        .map_err(span_error)?;
    let envelope = span_envelope(&definition)?;
    let values = span_rows(envelope, position, start, frames, sample_rate, false)?;
    let result = Array2::from_shape_vec((values.len() / 8, 8), values)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(result.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (document, position, start, frames, sample_rate, tempo=None))]
pub(crate) fn sample_modulation_envelope<'py>(
    py: Python<'py>,
    document: &str,
    position: SpanPosition,
    start: i64,
    frames: i64,
    sample_rate: i64,
    tempo: Option<&PreparedTempoMap>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let count = usize::try_from(frames)
        .map_err(|_| PyValueError::new_err("Invalid Envelope frame count"))?;
    let definition = codec::parse_generator(document, Format::Json, PreparationLimits::default())
        .map_err(span_error)?;
    let envelope = span_envelope(&definition)?;
    if let Some(tempo) = tempo {
        let (parts, indefinite, anchor) = span_phase(envelope, position, true)?;
        let phase = ResolvedPhase::new(position.1, parts, indefinite).map_err(span_error)?;
        let values = py
            .detach(|| phase.beat_samples(anchor, &tempo.0, start, count, sample_rate))
            .map_err(span_error)?;
        return Ok(values.into_pyarray(py));
    }
    let values = span_rows(envelope, position, start, frames, sample_rate, true)?;
    Ok(py
        .detach(|| crate::envelope_amplitudes(&values, count))
        .into_pyarray(py))
}

fn span_envelope(definition: &envelfo::Generator) -> PyResult<&envelfo::Envelope> {
    let Body::Envelope(envelope) = definition.body() else {
        return Err(PyValueError::new_err("Expected an Envelope definition"));
    };
    Ok(envelope)
}

fn span_error(error: ufor::error::Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn span_phase(
    envelope: &envelfo::Envelope,
    position: SpanPosition,
    modulation: bool,
) -> PyResult<(&[EnvelopeSegment], bool, FrameAnchor)> {
    let (index, _, (at, coordinate, rate), release) = position;
    let parts = if release {
        envelope.release()
    } else {
        envelope.segments()
    };
    let indefinite = envelope
        .segments()
        .iter()
        .chain(envelope.release())
        .any(|part| matches!(part, EnvelopeSegment::Indefinite));
    let index = if modulation && !indefinite { 0 } else { index };
    let parts = parts
        .get(index..)
        .ok_or_else(|| PyValueError::new_err("Invalid Envelope segment index"))?;
    let ratio = |(n, d)| Rational::new(n, d).map_err(span_error);
    let anchor = FrameAnchor {
        at: ratio(at)?,
        coordinate: ratio(coordinate)?,
        rate: ratio(rate)?,
    };
    Ok((parts, indefinite, anchor))
}

fn span_rows(
    envelope: &envelfo::Envelope,
    position: SpanPosition,
    start: i64,
    frames: i64,
    sample_rate: i64,
    modulation: bool,
) -> PyResult<Vec<f64>> {
    let (parts, indefinite, anchor) = span_phase(envelope, position, modulation)?;
    let (_, initial, _, release) = position;
    let first = Rational::new(start, sample_rate).map_err(span_error)?;
    let held_at_end = !release && envelope.hold() && !envelope.release().is_empty();
    let Some((elapsed, speed)) = anchor
        .timing(parts, indefinite, first)
        .map_err(span_error)?
    else {
        if first < anchor.at {
            return Err(PyValueError::new_err(
                "query precedes current state; replay events to seek",
            ));
        }
        let phase = ResolvedPhase::new(initial, parts, indefinite).map_err(span_error)?;
        let (value, complete) = phase.value_at(anchor.coordinate).map_err(span_error)?;
        let value = if !modulation && complete && !held_at_end {
            0.0
        } else {
            value
        };
        return Ok(vec![0.0, frames as f64, value, 0.0, 0.0, 1.0, 0.0, 0.0]);
    };
    let spans = if modulation {
        modulation_frame_spans(initial, parts, elapsed, speed, frames, sample_rate)
    } else {
        let silence_at_end = release || (speed < 0.into() && !held_at_end);
        frame_spans(
            initial,
            parts,
            elapsed,
            speed,
            frames,
            sample_rate,
            silence_at_end,
        )
    }
    .map_err(span_error)?;
    Ok(spans
        .into_iter()
        .flat_map(|span| {
            [
                span.first as f64,
                span.end as f64,
                span.entry,
                span.delta,
                span.origin,
                span.duration_frames,
                span.origin_frame as f64,
                span.curve,
            ]
        })
        .collect())
}

#[derive(Clone, PartialEq)]
pub(crate) struct Amplitude {
    body: Envelope,
    initial: EnvelopeState,
}

#[derive(Clone, PartialEq)]
pub(crate) enum ControlledEnvelope {
    Portable(StageEntryEnvelope),
    Callback(CallbackEnvelope),
}

#[derive(Clone, Copy)]
pub(crate) enum ControlledEnvelopeState {
    Portable(StageEntryState),
    Callback(CallbackEnvelopeState),
}

impl ControlledEnvelope {
    pub(crate) fn uses_callback(&self) -> bool {
        matches!(self, Self::Callback(_))
    }

    pub(crate) fn observe(
        &self,
        state: Option<ControlledEnvelopeState>,
        frame: i64,
        release: bool,
        controls: &ControlBank,
        voice: usize,
        callback: Option<CallbackFrame<'_>>,
    ) -> NativeResult<(ControlledEnvelopeState, Value)> {
        match (self, state) {
            (Self::Portable(definition), None | Some(ControlledEnvelopeState::Portable(_))) => {
                let observe = |index, entry| {
                    if frame != entry || index >= controls.control_definitions.len() {
                        return Err(engelfo::Error::InvalidSignal);
                    }
                    controls
                        .value(voice, index)
                        .map_err(|_| engelfo::Error::InvalidSignal)
                };
                let current = if let Some(ControlledEnvelopeState::Portable(current)) = state {
                    current
                } else {
                    definition.start(frame, observe).map_err(error)?
                };
                let current = if release {
                    definition.note_off(current, frame, observe)
                } else {
                    definition.settle(current, frame, observe)
                }
                .map_err(error)?;
                let value = definition.value(current, frame).map_err(error)?;
                Ok((ControlledEnvelopeState::Portable(current), value))
            }
            (Self::Callback(definition), None | Some(ControlledEnvelopeState::Callback(_))) => {
                let callback = callback.ok_or(NativeError::Message(
                    "Callback-timed envelope requires the live sample callback",
                ))?;
                let mut current = if let Some(ControlledEnvelopeState::Callback(current)) = state {
                    current
                } else {
                    definition.start()
                };
                let value = definition
                    .sample_with(&mut current, callback.offset, release, |index, offset| {
                        controls.callback_value(voice, index, offset, callback.actions)
                    })
                    .map_err(error)?;
                Ok((ControlledEnvelopeState::Callback(current), value))
            }
            _ => Err(NativeError::Message(
                "Envelope continuation has the wrong timing mode",
            )),
        }
    }
}

#[derive(Clone)]
pub(crate) struct AmplitudeState {
    state: EnvelopeState,
    storage: EnvelopeCommandStorage,
    ordinal: u64,
}

impl Amplitude {
    pub(crate) fn new(mut body: Envelope) -> NativeResult<Self> {
        // Each voice owns a fresh activation; authored retrigger policy applies
        // to named generators, not amplitude voice reuse.
        body.retrigger = Retrigger::Current;
        body.bipolar = true;
        body.validate().map_err(error)?;
        let initial = initial_state(&body)?;
        Ok(Self { body, initial })
    }

    pub(crate) fn start(&self) -> NativeResult<AmplitudeState> {
        let mut state = self.initial.clone();
        let storage = self.body.prepare_commands(&mut state).map_err(error)?;
        Ok(AmplitudeState {
            state,
            storage,
            ordinal: 0,
        })
    }

    pub(crate) fn reset(&self, state: &mut AmplitudeState) {
        state.state.clone_from(&self.initial);
        state.ordinal = 0;
    }

    pub(crate) fn settle(
        &self,
        state: &mut AmplitudeState,
        release: Option<Time>,
        age: usize,
    ) -> NativeResult<()> {
        let age = frame_position(age)?;
        if let Some(at) = release.filter(|at| age >= *at && state.state.phase() == Phase::On) {
            self.send(state, at, EnvelopeCommand::Playback(Command::NoteOff))?;
        }
        Ok(())
    }

    pub(crate) fn command(
        &self,
        state: &mut AmplitudeState,
        age: usize,
        kind: usize,
        position: f64,
    ) -> NativeResult<()> {
        let command = match kind {
            0 => EnvelopeCommand::Playback(Command::Pause),
            1 => EnvelopeCommand::Playback(Command::Resume),
            2 => EnvelopeCommand::Playback(Command::Reverse),
            3 => EnvelopeCommand::Playback(Command::Seek(frame_time(position)?)),
            4 => EnvelopeCommand::Playback(Command::Shift(frame_time(position)?)),
            5 => EnvelopeCommand::Advance,
            _ => return Err(NativeError::Message("Invalid amplitude command")),
        };
        self.send(
            state,
            Time::from_integer(
                i64::try_from(age).map_err(|_| NativeError::Message("Amplitude age overflow"))?,
            ),
            command,
        )
    }

    pub(crate) fn choke_release(
        &self,
        state: &mut AmplitudeState,
        age: usize,
        time_constant_seconds: f64,
    ) -> NativeResult<()> {
        let ordinal = state
            .ordinal
            .checked_add(1)
            .ok_or(NativeError::Message("Amplitude ordinal overflow"))?;
        self.body
            .choke_release_with_storage(
                &mut state.state,
                &mut state.storage,
                frame_position(age)?,
                ordinal,
                time_constant_seconds,
            )
            .map_err(error)?;
        state.ordinal = ordinal;
        Ok(())
    }

    pub(crate) fn value(&self, state: &AmplitudeState, age: usize) -> NativeResult<Value> {
        self.body
            .value(
                &state.state,
                Time::from_integer(
                    i64::try_from(age)
                        .map_err(|_| NativeError::Message("Amplitude age overflow"))?,
                ),
            )
            .map_err(error)
    }

    pub(crate) fn complete(&self, state: &AmplitudeState, value: &Value) -> bool {
        state.state.phase() == Phase::Release && value.status == Status::Complete
    }

    fn send(
        &self,
        state: &mut AmplitudeState,
        at: Time,
        command: EnvelopeCommand,
    ) -> NativeResult<()> {
        let ordinal = state
            .ordinal
            .checked_add(1)
            .ok_or(NativeError::Message("Amplitude ordinal overflow"))?;
        self.body
            .command_with_storage(&mut state.state, &mut state.storage, at, ordinal, command)
            .map_err(error)?;
        state.ordinal = ordinal;
        Ok(())
    }
}

#[derive(Clone)]
// SampleRuntime is already boxed. Keep the existing fixed definition inline.
#[allow(clippy::large_enum_variant)]
pub(crate) enum SampleAmplitude {
    Fixed {
        definition: Amplitude,
        voices: Vec<AmplitudeState>,
    },
    StageEntry {
        definition: ControlledEnvelope,
        voices: Vec<Option<ControlledEnvelopeState>>,
        first_control: usize,
        control_count: usize,
    },
}

pub(crate) struct SampleTiming {
    pub(crate) frame: i64,
    pub(crate) age: usize,
    pub(crate) release: Option<f64>,
    pub(crate) terminal_release: Option<f64>,
}

impl SampleAmplitude {
    pub(crate) fn fixed(definition: Amplitude, voices: usize) -> NativeResult<Self> {
        let voices = (0..voices)
            .map(|_| definition.start())
            .collect::<NativeResult<_>>()?;
        Ok(Self::Fixed { definition, voices })
    }

    pub(crate) fn stage_controls(&self) -> Option<(usize, usize)> {
        match self {
            Self::Fixed { .. } => None,
            Self::StageEntry {
                first_control,
                control_count,
                ..
            } => Some((*first_control, *control_count)),
        }
    }

    pub(crate) fn uses_callback(&self) -> bool {
        matches!(self, Self::StageEntry { definition, .. } if definition.uses_callback())
    }

    pub(crate) fn same_definition(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Fixed { definition: a, .. }, Self::Fixed { definition: b, .. }) => a == b,
            (Self::StageEntry { definition: a, .. }, Self::StageEntry { definition: b, .. }) => {
                a == b && self.stage_controls() == other.stage_controls()
            }
            _ => false,
        }
    }

    pub(crate) fn reset(&mut self, voice: usize) {
        match self {
            Self::Fixed { definition, voices } => definition.reset(&mut voices[voice]),
            Self::StageEntry { voices, .. } => voices[voice] = None,
        }
    }

    pub(crate) fn observe(
        &mut self,
        voice: usize,
        timing: SampleTiming,
        controls: &ControlBank,
        callback: CallbackFrame<'_>,
    ) -> NativeResult<(f64, bool)> {
        let SampleTiming {
            frame,
            age,
            release,
            terminal_release,
        } = timing;
        match self {
            Self::Fixed { definition, voices } => {
                let state = &mut voices[voice];
                definition.settle(state, release.map(frame_time).transpose()?, age)?;
                if let Some(seconds) = terminal_release {
                    definition.choke_release(state, age, seconds)?;
                }
                let value = definition.value(state, age)?;
                Ok((value.value, definition.complete(state, &value)))
            }
            Self::StageEntry {
                definition, voices, ..
            } => {
                if terminal_release.is_some() {
                    return Err(NativeError::Message(
                        "Held sample end requires a fixed sampler envelope",
                    ));
                }
                let (state, value) = definition.observe(
                    voices[voice],
                    frame,
                    release.is_some_and(|at| age as f64 >= at.ceil()),
                    controls,
                    voice,
                    Some(callback),
                )?;
                voices[voice] = Some(state);
                Ok((value.value, value.status == Status::Complete))
            }
        }
    }

    pub(crate) fn choke_release(
        &mut self,
        voice: usize,
        age: usize,
        pending: Option<f64>,
        seconds: f64,
    ) -> NativeResult<()> {
        let Self::Fixed { definition, voices } = self else {
            return Err(NativeError::Message(
                "Timed choke release requires a fixed sampler envelope",
            ));
        };
        let state = &mut voices[voice];
        definition.settle(state, pending.map(frame_time).transpose()?, age)?;
        definition.choke_release(state, age, seconds)
    }

    pub(crate) fn command(
        &mut self,
        voice: usize,
        age: usize,
        pending: Option<f64>,
        kind: usize,
        position: f64,
    ) -> NativeResult<()> {
        let Self::Fixed { definition, voices } = self else {
            return Err(NativeError::Message(
                "Envelope commands require a fixed sampler envelope",
            ));
        };
        let state = &mut voices[voice];
        definition.settle(state, pending.map(frame_time).transpose()?, age)?;
        definition.command(state, age, kind, position)
    }
}

fn initial_state(body: &Envelope) -> NativeResult<EnvelopeState> {
    let mut state = body.initial(Time::ZERO).map_err(error)?;
    body.command(
        &mut state,
        Time::ZERO,
        0,
        EnvelopeCommand::Playback(Command::NoteOn),
    )
    .map_err(error)?;
    Ok(state)
}

fn error(value: engelfo::Error) -> NativeError {
    NativeError::Amplitude(value)
}

pub(crate) fn frame_position(frame: usize) -> NativeResult<Time> {
    let frame =
        i64::try_from(frame).map_err(|_| NativeError::Message("Native EnveLFO frame overflow"))?;
    Ok(Time::from_integer(frame))
}

pub(crate) fn frame_time(value: f64) -> NativeResult<Time> {
    if !value.is_finite() {
        return Err(NativeError::Message("Invalid amplitude time"));
    }
    let time =
        Rational::from_f64(value).map_err(|_| NativeError::Message("Amplitude time overflow"))?;
    Time::new(time.numerator(), time.denominator()).map_err(error)
}
