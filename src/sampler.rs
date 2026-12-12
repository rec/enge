//! Sample traversal uses pending boundary choices, exactly as the reference does.
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::{collections::BTreeMap, sync::Arc};
use ufor::arpeggiator_capture::SourceNote;
use ufor::codec::{self, Format};
use ufor::envelfo::PreparationLimits;
use ufor::events::PerformanceEvent;
use ufor::identifier::Identifier;
use ufor::number::Rational;
use ufor::samples::assets::SlotMix;
use ufor::samples::controls::ControlDeclaration;
use ufor::samples::crossfade::{ControlScope, Crossfade};
use ufor::samples::cursor::{Cursor, CursorState};
use ufor::samples::playback::{Mapping, ResolvedSlotPlayback, onset_gain};
use ufor::samples::regions::{self, Tail};
use ufor::samples::slots::PreparedSlots;
use ufor::samples::trace;
use ufor::samples::{loop_points::ResolvedLoopPoints, window::SourceWindow};
use ufor::score::Score;

#[pyfunction]
#[pyo3(signature = (document, selected, decoded_shapes, channels, seam_fade_frames, gate, *, max_records=10_000))]
pub(crate) fn prepare_sample_regions(
    document: &str,
    selected: &str,
    decoded_shapes: BTreeMap<String, Vec<usize>>,
    channels: Vec<i64>,
    seam_fade_frames: i64,
    gate: bool,
    max_records: usize,
) -> PyResult<Vec<(String, String, i64, i64)>> {
    let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
    let limits = PreparationLimits::new(max_records).map_err(invalid)?;
    let phrase = codec::parse_captured_phrase(document, Format::Json, limits).map_err(invalid)?;
    let selected: Vec<SourceNote> =
        serde_json::from_value(codec::parse_value(selected, Format::Json).map_err(invalid)?)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(regions::prepare(
        &phrase,
        &selected,
        &decoded_shapes,
        &channels,
        seam_fade_frames,
        if gate { Tail::Gate } else { Tail::Whole },
        limits,
    )
    .map_err(invalid)?
    .into_iter()
    .map(|run| {
        (
            run.name.as_str().to_owned(),
            run.asset.as_str().to_owned(),
            run.start_frame,
            run.end_frame,
        )
    })
    .collect())
}

#[pyfunction]
#[pyo3(signature = (document, decoded_shapes, *, max_records=10_000))]
pub(crate) fn prepare_sampler(
    document: &str,
    decoded_shapes: BTreeMap<String, Vec<usize>>,
    max_records: usize,
) -> PyResult<(i64, BTreeMap<String, i64>, PreparedSampleSlots)> {
    let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
    let limits = PreparationLimits::new(max_records).map_err(invalid)?;
    let Score::Instrument(score) =
        codec::parse_score(document, Format::Json, limits).map_err(invalid)?
    else {
        return Err(PyValueError::new_err("Expected a sample instrument score"));
    };
    let (output, rates) = score
        .inventory()
        .integer_rates(&decoded_shapes)
        .map_err(invalid)?;
    let mixes = score.prepare_slot_mixes().map_err(invalid)?;
    Ok((
        output,
        rates,
        PreparedSampleSlots {
            slots: score.into_slots(),
            limits,
            mixes: mixes
                .into_iter()
                .map(|(name, mix)| (name.into(), mix))
                .collect(),
        },
    ))
}

#[pyfunction]
#[pyo3(signature = (document, events, seed, *, clock=None, max_records=10_000))]
pub(crate) fn prepare_sampler_trace(
    document: &str,
    events: Vec<String>,
    seed: u64,
    clock: Option<(&str, i64)>,
    max_records: usize,
) -> PyResult<String> {
    let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
    let limits = PreparationLimits::new(max_records).map_err(invalid)?;
    let slots = PreparedSlots::from_json(document, limits).map_err(invalid)?;
    prepare_trace(&slots, &events, seed, clock, limits)
}

fn prepare_trace(
    slots: &PreparedSlots,
    events: &[String],
    seed: u64,
    clock: Option<(&str, i64)>,
    limits: PreparationLimits,
) -> PyResult<String> {
    let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
    let events = parse_trace_events(events)?;
    let trace = if let Some((tempo, rate)) = clock {
        let tempo = codec::parse_tempo_map(tempo, Format::Json, limits).map_err(invalid)?;
        trace::prepare_with_clock(slots, &events, seed, &tempo, rate)
    } else {
        trace::prepare(slots, &events, seed)
    }
    .map_err(invalid)?;
    serde_json::to_string(&trace).map_err(|error| PyValueError::new_err(error.to_string()))
}

fn parse_trace_events(events: &[String]) -> PyResult<Vec<PerformanceEvent>> {
    events
        .iter()
        .map(|event| {
            codec::parse_performance_event(event, Format::Json)
                .map_err(|error| PyValueError::new_err(error.to_string()))
        })
        .collect()
}

// Integers stay integers across the binding, including frames beyond 2**53.
pub(crate) type State = (
    i64,
    f64,
    f64,
    i64,
    bool,
    bool,
    bool,
    Option<i64>,
    Option<u64>,
    u64,
    Option<i64>,
    Option<i64>,
);

type RenderedSample<'py> = (Bound<'py, PyArray2<f64>>, State, Bound<'py, PyArray3<f64>>);

fn state_tuple(state: &CursorState) -> State {
    (
        state.index,
        state.position,
        state.error,
        state.direction,
        state.looping,
        state.overlap,
        state.released,
        state.exhausted,
        state.repeats_remaining,
        state.plays_remaining,
        state.end_fade_at,
        state.terminal_at,
    )
}

fn restore_cursor(cursor: Cursor, state: State, frame: i64) -> PyResult<Cursor> {
    let (
        index,
        position,
        error,
        direction,
        looping,
        overlap,
        released,
        exhausted,
        repeats_remaining,
        plays_remaining,
        end_fade_at,
        terminal_at,
    ) = state;
    cursor
        .resume(
            CursorState {
                index,
                position,
                error,
                direction,
                looping,
                overlap,
                released,
                exhausted,
                repeats_remaining,
                plays_remaining,
                end_fade_at,
                terminal_at,
            },
            frame,
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyclass(frozen)]
#[derive(Clone)]
pub struct SampleBuffer {
    pub(crate) audio: Arc<Array2<f64>>,
}

#[pymethods]
impl SampleBuffer {
    #[new]
    fn new(samples: PyReadonlyArray2<'_, f64>) -> PyResult<Self> {
        if samples.shape().contains(&0) || samples.as_array().iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("Invalid native sample audio"));
        }
        Ok(Self {
            audio: Arc::new(samples.as_array().to_owned()),
        })
    }
}

#[pyclass(frozen)]
pub(crate) struct PreparedSampleSlots {
    slots: Arc<PreparedSlots>,
    limits: PreparationLimits,
    mixes: BTreeMap<String, SlotMix>,
}

type PreparedMix = (Vec<Vec<f64>>, Vec<[f64; 5]>);

#[pymethods]
impl PreparedSampleSlots {
    #[pyo3(signature = (events, seed, *, clock=None))]
    fn prepare_trace(
        &self,
        events: Vec<String>,
        seed: u64,
        clock: Option<(&str, i64)>,
    ) -> PyResult<String> {
        prepare_trace(&self.slots, &events, seed, clock, self.limits)
    }

    #[pyo3(signature = (events, seed, window, *, clock=None, checkpoint=None, callback_voices=None))]
    fn prepare_trace_window(
        &self,
        events: Vec<String>,
        seed: u64,
        window: (i64, i64),
        clock: Option<(&str, i64)>,
        checkpoint: Option<&str>,
        callback_voices: Option<&str>,
    ) -> PyResult<(String, String)> {
        let (start_frame, end_frame) = window;
        let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
        let clock = clock
            .map(|(tempo, rate)| {
                codec::parse_tempo_map(tempo, Format::Json, self.limits).map(|tempo| (tempo, rate))
            })
            .transpose()
            .map_err(invalid)?;
        let clock = clock.as_ref().map(|(tempo, rate)| (tempo, *rate));
        let mut session =
            trace::TraceSession::new(&self.slots, seed, start_frame, clock).map_err(invalid)?;
        if let Some(checkpoint) = checkpoint {
            let checkpoint = trace::TraceCheckpoint::from_json(checkpoint).map_err(invalid)?;
            session.restore(checkpoint).map_err(invalid)?;
            if session.next_frame() != start_frame {
                return Err(PyValueError::new_err(
                    "Sampler checkpoint frame does not match the requested window",
                ));
            }
        }
        let events = parse_trace_events(&events)?;
        let actions = match callback_voices {
            Some(voices) => {
                let voices: Vec<trace::CallbackVoice> = serde_json::from_str(voices)
                    .map_err(|error| PyValueError::new_err(error.to_string()))?;
                session.advance_callback(end_frame, &events, &voices)
            }
            None => session.advance(end_frame, &events),
        }
        .map_err(invalid)?;
        let actions = serde_json::to_string(&actions)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let checkpoint = session.checkpoint().to_json().map_err(invalid)?;
        Ok((actions, checkpoint))
    }

    fn resolved_settings(&self) -> PyResult<BTreeMap<&str, String>> {
        self.slots
            .settings()
            .iter()
            .map(|(name, settings)| {
                let text = serde_json::to_string(settings)
                    .map_err(|error| PyValueError::new_err(error.to_string()))?;
                Ok((name.as_str(), text))
            })
            .collect()
    }

    fn playback(&self, slot: &str) -> PyResult<PreparedSlotPlayback> {
        self.slots
            .playback(slot)
            .map(PreparedSlotPlayback)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown sample slot: {slot}")))
    }

    fn mix(&self, slot: &str) -> PyResult<PreparedMix> {
        let mix = self
            .mixes
            .get(slot)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown sample slot: {slot}")))?;
        let bands = mix
            .equalizer
            .iter()
            .map(|band| [band.b0, band.b1, band.b2, band.a1, band.a2])
            .collect();
        Ok((mix.routes.clone(), bands))
    }
}

#[pyclass(frozen)]
pub(crate) struct SampleCrossfades {
    latched: Vec<Crossfade>,
    controls: Vec<Crossfade>,
}

type LiveFadeRoute = (
    String,
    &'static str,
    [f64; 3],
    (u64, u64),
    (f64, f64),
    (bool, bool),
);

#[pymethods]
impl SampleCrossfades {
    #[new]
    fn new(documents: Vec<String>) -> PyResult<Self> {
        let fades = documents
            .iter()
            .map(|text| {
                codec::parse_sample_crossfade(text, Format::Json)
                    .map_err(|error| PyValueError::new_err(error.to_string()))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let (controls, latched) = fades
            .into_iter()
            .partition(|fade| fade.control_route().is_some());
        Ok(Self { latched, controls })
    }

    #[pyo3(signature = (key, velocity, volume_db, apply_note_fades))]
    fn onset_gain(
        &self,
        key: Option<i64>,
        velocity: f64,
        volume_db: [f64; 3],
        apply_note_fades: bool,
    ) -> PyResult<f64> {
        let fades = if apply_note_fades {
            self.latched.as_slice()
        } else {
            &[]
        };
        onset_gain(fades, key, velocity, volume_db)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn control_routes(&self, declarations: &str, sample_rate: i64) -> PyResult<Vec<LiveFadeRoute>> {
        if self.controls.is_empty() {
            return Ok(Vec::new());
        }
        let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
        let declarations = codec::parse_value(declarations, Format::Json).map_err(invalid)?;
        let declarations: BTreeMap<Identifier, ControlDeclaration> =
            serde_json::from_value(declarations)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
        self.controls
            .iter()
            .filter_map(|fade| fade.prepare_control(&declarations, sample_rate).transpose())
            .map(|fade| {
                let fade = fade.map_err(invalid)?;
                let (scope, scope_index) = match fade.scope {
                    ControlScope::Instrument => ("instrument", 0.0),
                    ControlScope::Part => ("part", 1.0),
                    ControlScope::Trigger => ("trigger", 2.0),
                };
                Ok((
                    fade.control.as_str().to_owned(),
                    scope,
                    [fade.default, scope_index, fade.minimum],
                    (
                        fade.smoothing_frames.numerator() as u64,
                        fade.smoothing_frames.denominator() as u64,
                    ),
                    fade.interval,
                    fade.shape,
                ))
            })
            .collect()
    }

    fn control_weights<'py>(
        &self,
        py: Python<'py>,
        index: usize,
        values: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let fade = self
            .controls
            .get(index)
            .ok_or_else(|| PyValueError::new_err("Unknown control crossfade"))?;
        let weights = values
            .as_array()
            .iter()
            .map(|&value| {
                fade.control_weight(value)
                    .map_err(|error| PyValueError::new_err(error.to_string()))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(weights.into_pyarray(py))
    }
}

#[pyclass(frozen)]
pub(crate) struct PreparedSlotPlayback(ResolvedSlotPlayback);

#[pymethods]
impl PreparedSlotPlayback {
    fn resolved(&self) -> PyResult<(String, u64, f64, Option<f64>)> {
        let playback = serde_json::to_string(&self.0.playback)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok((
            playback,
            self.0.additional_plays,
            self.0.end_fade_seconds,
            self.0.end_hold_release_time_constant_seconds,
        ))
    }

    #[getter]
    fn repeat_span_frames(&self) -> Option<i64> {
        self.0.repeat_span_frames
    }

    fn delay_frames(&self, variation: &str, sample_rate: i64) -> PyResult<i64> {
        let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
        let variation = ufor::quantity::exact(variation, "seconds").map_err(invalid)?;
        self.0.delay_frames(variation, sample_rate).map_err(invalid)
    }
}

#[pyclass(frozen)]
pub(crate) struct SamplePitchMapping(Mapping);

#[pymethods]
impl SamplePitchMapping {
    #[new]
    fn new(document: &str) -> PyResult<Self> {
        codec::parse_sample_mapping(document, Format::Json)
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    #[pyo3(signature = (pitch_hz, tuning_cents, variation_cents))]
    fn pitch_ratio(
        &self,
        pitch_hz: Option<f64>,
        tuning_cents: f64,
        variation_cents: f64,
    ) -> PyResult<f64> {
        self.0
            .pitch_ratio(pitch_hz, tuning_cents, variation_cents)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

#[pyclass(frozen)]
pub(crate) struct SampleTraversal {
    pub(crate) buffer: SampleBuffer,
    cursor: Cursor,
    pub(crate) end_hold_release_time_constant_seconds: Option<f64>,
    pub(crate) repeat_span_frames: Option<i64>,
}

#[pymethods]
impl SampleTraversal {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (buffer, slice, playback, rate, additional_plays=0, end_fade_seconds=0.0, end_hold_release_time_constant_seconds=None, repeat_span_frames=None, loop_exit_release_time_constant_seconds=None))]
    fn new(
        buffer: &SampleBuffer,
        slice: &str,
        playback: &str,
        rate: f64,
        additional_plays: u64,
        end_fade_seconds: f64,
        end_hold_release_time_constant_seconds: Option<f64>,
        repeat_span_frames: Option<i64>,
        loop_exit_release_time_constant_seconds: Option<f64>,
    ) -> PyResult<Self> {
        let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
        let slice = codec::parse_sample_slice(slice, Format::Json).map_err(invalid)?;
        let playback = codec::parse_sample_playback(playback, Format::Json).map_err(invalid)?;
        let frames = i64::try_from(buffer.audio.nrows())
            .map_err(|_| PyValueError::new_err("Decoded sample frame count exceeds i64"))?;
        if end_hold_release_time_constant_seconds.is_some_and(|time_constant| {
            !time_constant.is_finite()
                || time_constant <= 0.0
                || (additional_plays != 0 && repeat_span_frames.is_none())
                || end_fade_seconds != 0.0
        }) {
            return Err(PyValueError::new_err("Invalid held sample end settings"));
        }
        if loop_exit_release_time_constant_seconds.is_some_and(|time_constant| {
            !time_constant.is_finite()
                || time_constant <= 0.0
                || end_hold_release_time_constant_seconds.is_some()
                || slice.loop_settings().is_none()
        }) {
            return Err(PyValueError::new_err("Invalid held loop exit settings"));
        }
        let cursor = if let Some(span) = repeat_span_frames {
            if end_fade_seconds != 0.0 {
                return Err(PyValueError::new_err(
                    "An explicit repeat span excludes end fade",
                ));
            }
            Cursor::new_with_repeat_span(
                &slice,
                playback,
                frames,
                rate,
                additional_plays,
                span,
                end_hold_release_time_constant_seconds.is_some(),
            )
        } else if end_hold_release_time_constant_seconds.is_some() {
            Cursor::new_with_end_hold(&slice, playback, frames, rate)
        } else {
            Cursor::new(
                &slice,
                playback,
                frames,
                rate,
                additional_plays,
                end_fade_seconds,
            )
        }
        .map_err(invalid)?;
        Ok(Self {
            buffer: buffer.clone(),
            cursor,
            end_hold_release_time_constant_seconds: end_hold_release_time_constant_seconds
                .or(loop_exit_release_time_constant_seconds),
            repeat_span_frames,
        })
    }

    fn start_offset(&self, alignment: i64, variation: i64) -> PyResult<i64> {
        self.cursor
            .start_offset(alignment, variation)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    #[pyo3(signature = (start_frame, end_frame, terminal_frame=None))]
    fn with_source_window(
        &self,
        start_frame: i64,
        end_frame: i64,
        terminal_frame: Option<i64>,
    ) -> PyResult<Self> {
        if terminal_frame.is_some() != self.end_hold_release_time_constant_seconds.is_some() {
            return Err(PyValueError::new_err("Invalid held loop exit window"));
        }
        let cursor = self
            .cursor
            .with_source_window(SourceWindow {
                start_frame,
                end_frame,
                terminal_frame,
            })
            .ok_or_else(|| PyValueError::new_err("Invalid captured sample source window"))?;
        Ok(Self {
            buffer: self.buffer.clone(),
            cursor,
            end_hold_release_time_constant_seconds: self.end_hold_release_time_constant_seconds,
            repeat_span_frames: None,
        })
    }

    fn initial_state(&self, alignment: i64, variation: i64) -> PyResult<State> {
        let mut cursor = self.cursor;
        cursor
            .offset_start(self.start_offset(alignment, variation)?, 0)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(state_tuple(cursor.state()))
    }

    fn with_loop_points(&self, start_frame: i64, end_frame: i64, fade: i64) -> PyResult<Self> {
        let mut cursor = self.cursor;
        cursor
            .update_loop_points(ResolvedLoopPoints {
                start_frame,
                end_frame,
                pre_entry_fade_frames: fade,
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            buffer: self.buffer.clone(),
            cursor,
            end_hold_release_time_constant_seconds: self.end_hold_release_time_constant_seconds,
            repeat_span_frames: self.repeat_span_frames,
        })
    }

    fn active_prefix(
        &self,
        state: State,
        frame: i64,
        release_now: bool,
        maximum_step: f64,
        requested: usize,
    ) -> PyResult<usize> {
        Ok(restore_cursor(self.cursor, state, frame)?.active_prefix(
            frame,
            release_now,
            maximum_step,
            requested,
        ))
    }

    fn settle(&self, state: State, frame: i64, release_now: bool) -> PyResult<State> {
        let mut cursor = restore_cursor(self.cursor, state, frame)?;
        if release_now {
            cursor.release();
        }
        cursor.settle(frame);
        Ok(state_tuple(cursor.state()))
    }
}

impl SampleTraversal {
    pub(crate) fn start(&self) -> Cursor {
        self.cursor
    }
}

#[pyfunction]
#[pyo3(signature = (traversal, state, frame, steps, release, prepared_gain, gains, envelope, routes, frames, filters=None, filter_after_amplitude=false))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_sample<'py>(
    py: Python<'py>,
    traversal: &SampleTraversal,
    state: State,
    frame: i64,
    steps: PyReadonlyArray1<'py, f64>,
    release: Option<(usize, i64, i64)>,
    prepared_gain: f64,
    gains: PyReadonlyArray1<'py, f64>,
    envelope: PyReadonlyArray2<'py, f64>,
    routes: PyReadonlyArray2<'py, f64>,
    frames: usize,
    filters: Option<super::filters::Inputs<'py>>,
    filter_after_amplitude: bool,
) -> PyResult<RenderedSample<'py>> {
    let count = steps.len();
    let channels = routes.shape()[1];
    let SampleTraversal { buffer, cursor, .. } = traversal;
    let rate = cursor.rate();
    if i64::try_from(count)
        .ok()
        .and_then(|n| frame.checked_add(n))
        .is_none()
        || steps.as_array().iter().any(|s| !s.is_finite() || *s <= 0.0)
        || frames < count
        || gains.len() != count
        || routes.shape()[0] != buffer.audio.ncols()
        || channels == 0
        || !steps.is_c_contiguous()
        || !gains.is_c_contiguous()
        || !routes.is_c_contiguous()
        || release.is_some_and(|(i, numerator, denominator)| {
            i >= count || numerator < 0 || numerator >= denominator
        })
    {
        return Err(PyValueError::new_err(
            "Invalid native sample settings, state, or buffers",
        ));
    }
    let initial = restore_cursor(*cursor, state, frame)?;
    let release = release
        .map(|(index, n, d)| Rational::new(n, d).map(|fraction| (index, fraction)))
        .transpose()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let envelope = super::envelope_spans(envelope, count)?;
    let steps = steps.as_slice()?.to_vec();
    let gains = gains.as_slice()?.to_vec();
    let routes = routes.as_slice()?.to_vec();
    let audio = Arc::clone(&buffer.audio);
    let mut filters = super::filters::FilterBank::new(filters, rate, count, audio.ncols())?;
    let (output, state, filter_states) = py.detach(move || -> PyResult<_> {
        let amplitude = super::envelope_amplitudes(&envelope, count);
        let mut cursor = initial;
        let mut output = Array2::zeros((frames, channels));
        let mut sources = vec![0.0; audio.ncols()];
        for (i, step) in steps.into_iter().enumerate() {
            if cursor.state().exhausted.is_some() {
                break;
            }
            let current = frame + i as i64;
            let fraction = release
                .filter(|(index, _)| *index == i)
                .map(|(_, value)| value);
            if fraction.is_some_and(|value| value.numerator() == 0) {
                cursor.release();
            }
            cursor.settle(current);
            if cursor.state().exhausted.is_some() {
                break;
            }
            let end_gain = cursor.end_gain(current, step);
            let Some(read) = cursor.read_plan(current) else {
                break;
            };
            for (c, source) in sources.iter_mut().enumerate() {
                *source = read.sample(|index| audio[[index as usize, c]]);
            }
            let gain = (amplitude[i] * prepared_gain) * gains[i];
            if filter_after_amplitude {
                for source in &mut sources {
                    *source *= gain;
                }
            }
            filters.process(i, &mut sources)?;
            for c in 0..channels {
                let mut mixed = 0.0;
                for (s, source) in sources.iter().enumerate() {
                    mixed += source * routes[s * channels + c];
                }
                output[[i, c]] = end_gain
                    * if filter_after_amplitude {
                        mixed
                    } else {
                        mixed * gain
                    };
            }
            let invalid = |_| PyValueError::new_err("Invalid native sample advance");
            if let Some(fraction) = fraction.filter(|value| value.numerator() != 0) {
                cursor
                    .advance_with_release(step, fraction, current + 1)
                    .map_err(invalid)?;
            } else {
                cursor.advance(step, current + 1).map_err(invalid)?;
            }
        }
        Ok((output, state_tuple(cursor.state()), filters.states))
    })?;
    Ok((
        output.into_pyarray(py),
        state,
        filter_states.into_pyarray(py),
    ))
}
