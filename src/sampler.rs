//! Sample traversal uses pending boundary choices, exactly as the reference does.
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use ufor::arpeggiator_capture::SourceNote;
use ufor::codec::{self, Format};
use ufor::envelfo::PreparationLimits;
use ufor::identifier::Identifier;
use ufor::number::Rational;
use ufor::samples::controls::ControlDeclaration;
use ufor::samples::crossfade::{ControlScope, Crossfade};
use ufor::samples::cursor::{Cursor, CursorState};
use ufor::samples::playback::{Mapping, ResolvedSlotPlayback, onset_gain};
use ufor::samples::slots::PreparedSlots;
use ufor::samples::variation::DrawEvent;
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
    if phrase.timebase().rate().integer_hz().is_none()
        || channels.is_empty()
        || channels.iter().collect::<BTreeSet<_>>().len() != channels.len()
    {
        return Err(PyValueError::new_err(
            "region playback requires an integer rate and selected channels",
        ));
    }
    if seam_fade_frames < 0 {
        return Err(PyValueError::new_err(
            "seam fade frames must be nonnegative",
        ));
    }
    let selected: Vec<SourceNote> =
        serde_json::from_value(codec::parse_value(selected, Format::Json).map_err(invalid)?)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
    if selected.len() > max_records {
        return Err(PyValueError::new_err(
            "selected region count exceeds preparation limit",
        ));
    }
    let known: BTreeMap<_, _> = phrase
        .notes()
        .iter()
        .map(|note| (&note.note_id, note))
        .collect();
    let mut runs: Vec<(String, String, i64, i64)> = Vec::new();
    for note in selected {
        let region = note
            .region
            .as_ref()
            .filter(|_| known.get(&note.note_id) == Some(&&note))
            .ok_or_else(|| PyValueError::new_err("region note must belong to the source phrase"))?;
        if region.loop_settings().is_some() {
            return Err(PyValueError::new_err(
                "looped regions require a playback policy",
            ));
        }
        let start = region.start_frame();
        let end = if gate {
            note.gate_end_tick
        } else {
            region.end_frame()
        };
        if !(start < end && end <= region.end_frame()) {
            return Err(PyValueError::new_err(
                "sample gate must end within its region",
            ));
        }
        let asset = region.asset().as_str();
        let width = decoded_shapes
            .get(asset)
            .and_then(|shape| shape.get(1).copied());
        if !width.is_some_and(|width| {
            channels
                .iter()
                .all(|&channel| usize::try_from(channel).is_ok_and(|channel| channel < width))
        }) {
            return Err(PyValueError::new_err(
                "region asset or channel is unavailable",
            ));
        }
        if let Some(last) = runs
            .last_mut()
            .filter(|run| run.1 == asset && run.3 == start)
        {
            last.3 = end;
        } else {
            runs.push((
                region.name().as_str().to_owned(),
                asset.to_owned(),
                start,
                end,
            ));
        }
    }
    if runs
        .windows(2)
        .any(|pair| seam_fade_frames > (pair[0].3 - pair[0].2).min(pair[1].3 - pair[1].2))
    {
        return Err(PyValueError::new_err(
            "seam fade exceeds an adjacent region run",
        ));
    }
    Ok(runs)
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
    Ok((output, rates, PreparedSampleSlots(score.into_slots())))
}

#[pyfunction]
#[pyo3(signature = (seed, part, trigger_id, tick, ordinal))]
pub(crate) fn draw_sample_range(
    seed: u64,
    part: String,
    trigger_id: Option<String>,
    tick: i64,
    ordinal: u64,
) -> PyResult<f64> {
    let event = sample_draw_event(seed, part, trigger_id, tick, ordinal)?;
    Ok(event.random_range_value())
}

#[pyfunction]
#[pyo3(signature = (document, seed, part, trigger_id, tick, ordinal, identity))]
pub(crate) fn resolve_sample_variation(
    document: &str,
    seed: u64,
    part: String,
    trigger_id: Option<String>,
    tick: i64,
    ordinal: u64,
    identity: String,
) -> PyResult<String> {
    let event = sample_draw_event(seed, part, trigger_id, tick, ordinal)?;
    let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
    let variation = codec::parse_sample_variation(document, Format::Json).map_err(invalid)?;
    let identity = Identifier::new(identity).map_err(invalid)?;
    let variation = variation.resolve(&event, &identity).map_err(invalid)?;
    serde_json::to_string(&variation).map_err(|error| PyValueError::new_err(error.to_string()))
}

fn sample_draw_event(
    seed: u64,
    part: String,
    trigger_id: Option<String>,
    tick: i64,
    ordinal: u64,
) -> PyResult<DrawEvent> {
    let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
    Ok(DrawEvent {
        seed,
        part: Identifier::new(part).map_err(invalid)?,
        trigger_id: trigger_id
            .map(Identifier::new)
            .transpose()
            .map_err(invalid)?,
        tick,
        ordinal,
    })
}

#[pyfunction]
pub(crate) fn advance_sample_selection(
    mode: &str,
    seed: u64,
    document: &str,
) -> PyResult<(String, String)> {
    let mode = serde_json::from_value(serde_json::Value::String(mode.to_owned()))
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
    let sequence =
        codec::parse_sample_selection_sequence(document, Format::Json).map_err(invalid)?;
    let (choice, next) = sequence.advance(mode, seed).map_err(invalid)?;
    let next =
        serde_json::to_string(&next).map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok((choice.into(), next))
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
            },
            frame,
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyclass(frozen, skip_from_py_object)]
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
pub(crate) struct PreparedSampleSlots(Arc<PreparedSlots>);

#[pymethods]
impl PreparedSampleSlots {
    #[new]
    #[pyo3(signature = (document, *, max_records=10_000))]
    fn new(document: &str, max_records: usize) -> PyResult<Self> {
        PreparationLimits::new(max_records)
            .and_then(|limits| PreparedSlots::from_json(document, limits))
            .map(Arc::new)
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn matching_slots(&self, document: &str) -> PyResult<Vec<String>> {
        let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
        let context =
            codec::parse_sample_eligibility_context(document, Format::Json).map_err(invalid)?;
        Ok(self
            .0
            .eligibility()
            .matching_slots(&context)
            .map_err(invalid)?
            .into_iter()
            .map(|name| name.as_str().to_owned())
            .collect())
    }

    fn validate_event(&self, payload: &str) -> PyResult<()> {
        crate::performance::validate_event_payload(payload, self.0.controls())
    }

    #[getter]
    fn sustain_pressed(&self) -> bool {
        self.0.sustain_pressed()
    }

    fn keyswitches(&self) -> PyResult<BTreeMap<i64, (Option<&str>, bool)>> {
        Ok(self
            .0
            .latched_keys()
            .map_err(|error| PyValueError::new_err(error.to_string()))?
            .iter()
            .map(|switch| {
                let articulation = switch.articulation.as_ref().map(Identifier::as_str);
                (switch.key, (articulation, switch.consume))
            })
            .collect())
    }

    fn resolved_settings(&self) -> PyResult<BTreeMap<&str, String>> {
        self.0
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
        self.0
            .playback(slot)
            .map(PreparedSlotPlayback)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown sample slot: {slot}")))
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

    #[pyo3(signature = (key, velocity, volume_db))]
    fn onset_gain(&self, key: Option<i64>, velocity: f64, volume_db: [f64; 3]) -> PyResult<f64> {
        onset_gain(&self.latched, key, velocity, volume_db)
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
    fn resolved(&self) -> PyResult<(String, u64, f64)> {
        let playback = serde_json::to_string(&self.0.playback)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok((playback, self.0.additional_plays, self.0.end_fade_seconds))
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
}

#[pymethods]
impl SampleTraversal {
    #[new]
    #[pyo3(signature = (buffer, slice, playback, rate, additional_plays=0, end_fade_seconds=0.0))]
    fn new(
        buffer: &SampleBuffer,
        slice: &str,
        playback: &str,
        rate: f64,
        additional_plays: u64,
        end_fade_seconds: f64,
    ) -> PyResult<Self> {
        let invalid = |error: ufor::error::Error| PyValueError::new_err(error.to_string());
        let slice = codec::parse_sample_slice(slice, Format::Json).map_err(invalid)?;
        let playback = codec::parse_sample_playback(playback, Format::Json).map_err(invalid)?;
        let frames = i64::try_from(buffer.audio.nrows())
            .map_err(|_| PyValueError::new_err("Decoded sample frame count exceeds i64"))?;
        let cursor = Cursor::new(
            &slice,
            playback,
            frames,
            rate,
            additional_plays,
            end_fade_seconds,
        )
        .map_err(invalid)?;
        Ok(Self {
            buffer: buffer.clone(),
            cursor,
        })
    }

    fn start_offset(&self, alignment: i64, variation: i64) -> PyResult<i64> {
        self.cursor
            .start_offset(alignment, variation)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn initial_state(&self, alignment: i64, variation: i64) -> PyResult<State> {
        let mut cursor = self.cursor;
        cursor
            .offset_start(self.start_offset(alignment, variation)?, 0)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(state_tuple(cursor.state()))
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
    let SampleTraversal { buffer, cursor } = traversal;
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
