use crate::control::callback::{CallbackControlState, fill_callback_control, map_control};
use crate::error::{NativeError, NativeResult};
use ufor::samples::controls::FrameRamp;

pub(crate) type CallbackControlInput = (
    usize,
    String,
    Vec<f64>,
    f32,
    f32,
    Option<f32>,
    Option<String>,
);

#[derive(Clone, PartialEq)]
struct Lane {
    source: usize,
    control: String,
    points: Vec<f64>,
    step: f32,
    smooth_frames: usize,
    initial: Option<f32>,
    key_pressure_group: Option<String>,
}

#[derive(Clone)]
pub(super) struct CallbackControls {
    lanes: Vec<Lane>,
    routes: Vec<Option<usize>>,
    states: Vec<Option<CallbackControlState>>,
    default_states: Vec<CallbackControlState>,
    default_samples: Vec<f64>,
    samples: Vec<f64>,
    maximum_frames: usize,
    offset: usize,
}

impl CallbackControls {
    pub(super) fn prepare(
        inputs: Vec<CallbackControlInput>,
        definitions: &[super::ControlDefinition],
        contexts: usize,
        maximum_frames: usize,
        rate: f32,
    ) -> NativeResult<Self> {
        let invalid = NativeError::Message("Invalid callback depth control");
        let mut routes = vec![None; definitions.len()];
        let mut lanes: Vec<Lane> = Vec::new();
        for (source, control, points, step, smoothing, initial, key_pressure_group) in inputs {
            let d = definitions.get(source).ok_or(invalid)?;
            if routes[source].is_some()
                || d.scope != 1
                || d.minimum != 0.0
                || d.maximum != 1.0
                || !(2..=128).contains(&points.len())
                || points.iter().any(|&v| v.abs() > f64::from(f32::MAX / 4.0))
                || points.iter().any(|v| !v.is_finite())
                || !step.is_finite()
                || step < 0.0
                || !smoothing.is_finite()
                || smoothing < 0.0
                || initial.is_some_and(|v| !v.is_finite() || v.abs() > f32::MAX / 4.0)
            {
                return Err(invalid);
            }
            let smooth_frames = (smoothing * rate) as usize;
            let lane = lanes
                .iter()
                .position(|l| {
                    l.control == control
                        && l.points == points
                        && l.step == step
                        && l.smooth_frames == smooth_frames
                        && l.initial == initial
                        && l.key_pressure_group == key_pressure_group
                })
                .unwrap_or_else(|| {
                    lanes.push(Lane {
                        source,
                        control,
                        points,
                        step,
                        smooth_frames,
                        initial,
                        key_pressure_group,
                    });
                    lanes.len() - 1
                });
            routes[source] = Some(lane);
        }
        let count = contexts.checked_mul(lanes.len()).ok_or(invalid)?;
        let sample_count = count.checked_mul(maximum_frames).ok_or(invalid)?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(sample_count)
            .map_err(|_| invalid)?;
        samples.resize(sample_count, 0.0);
        let default_states = lanes
            .iter()
            .map(|lane| {
                CallbackControlState::new(lane.initial.unwrap_or_else(|| {
                    map_control(&lane.points, definitions[lane.source].default as f32)
                }))
            })
            .collect();
        Ok(Self {
            lanes,
            routes,
            states: vec![None; count],
            default_states,
            default_samples: vec![0.0; maximum_frames],
            samples,
            maximum_frames,
            offset: 0,
        })
    }

    pub(super) fn same_definition(&self, other: &Self) -> bool {
        self.lanes == other.lanes
            && self.routes == other.routes
            && self.maximum_frames == other.maximum_frames
    }

    pub(super) fn start(
        &mut self,
        frames: usize,
        actions: &[f64],
        definitions: &[super::ControlDefinition],
        contexts: &[usize],
        held: &[FrameRamp],
    ) -> NativeResult<()> {
        if frames > self.maximum_frames {
            return Err(NativeError::Message(
                "Callback depth buffer capacity exceeded",
            ));
        }
        self.offset = 0;
        for (context, &kind) in contexts.iter().enumerate() {
            let new_part = kind == 0
                && actions
                    .chunks_exact(6)
                    .any(|a| a[1] == 9.0 && a[2] == context as f64 && a[3] == 1.0);
            if kind != 1 && !new_part {
                continue;
            }
            for (index, lane) in self.lanes.iter().enumerate() {
                let d = &definitions[lane.source];
                let initial = if new_part {
                    d.default
                } else {
                    held[context * definitions.len() + lane.source].value(d.smoothing)
                } as f32;
                let events = actions.chunks_exact(6).filter_map(|a| {
                    (a[1] == 7.0 && a[2] == lane.source as f64 && a[4] == context as f64)
                        .then(|| (a[0] as usize, a[3] as f32))
                });
                let slot = context * self.lanes.len() + index;
                let mut state = self.states[slot].unwrap_or(self.default_states[index]);
                let start = slot * self.maximum_frames;
                fill_callback_control(
                    &lane.points,
                    lane.step,
                    lane.smooth_frames,
                    initial,
                    events,
                    &mut state,
                    &mut self.samples[start..start + frames],
                )?;
                self.states[slot] = Some(state);
            }
        }
        for (lane, state) in self.lanes.iter().zip(&mut self.default_states) {
            fill_callback_control(
                &lane.points,
                lane.step,
                lane.smooth_frames,
                definitions[lane.source].default as f32,
                std::iter::empty(),
                state,
                &mut self.default_samples[..frames],
            )?;
        }
        Ok(())
    }

    pub(super) fn value(&self, context: usize, source: usize) -> Option<f64> {
        let lane = self.routes[source]?;
        Some(self.samples[(context * self.lanes.len() + lane) * self.maximum_frames + self.offset])
    }

    pub(super) fn advance(&mut self) {
        self.offset += 1;
    }
}
