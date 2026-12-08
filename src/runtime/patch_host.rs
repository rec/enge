//! Audio-host preparation, clocks and voice lifetime around the shared scheduler.

use super::controls::{CallbackFrame, ControlBank};
use super::generators::GeneratorBank;
use super::{BeatPoint, core_error};
use crate::amplitude::frame_position;
use crate::error::{NativeError, NativeResult};
use engelfo::envelope::Marker;
use engelfo::lfo;
use engelfo::lfo::Command;
use engelfo::patch::{
    Child, ChildCommand, ChildEvent, Connection, ConnectionAction, Node, Output, Patch, Port,
    StreamKeys,
};
use engelfo::sample_hold::SampleHold;
use engelfo::signal::Operator;
use engelfo::snapshot::Snapshot;
use engelfo::time::Time;
use pyo3::{PyResult, exceptions::PyValueError};
use std::collections::BTreeMap;

#[derive(Clone, PartialEq)]
pub(super) struct PatchHost {
    body: Patch,
    keys: StreamKeys,
    clocks: BTreeMap<String, u8>,
    lfos: Vec<String>,
    named: Vec<String>,
    staged: Vec<String>,
    transforms: Vec<String>,
    shapes: Vec<(f64, f64)>,
}

pub(super) struct Clocks<'a> {
    points: &'a [BeatPoint],
    kinds: &'a BTreeMap<String, u8>,
}

#[derive(Clone)]
pub(super) struct StoppedClock {
    spans: Vec<StoppedSpan>,
    onsets: Vec<Time>,
}

#[derive(Clone)]
struct StoppedSpan {
    start: Time,
    end: Option<Time>,
    before: Time,
}

impl StoppedClock {
    fn prepare(points: &[BeatPoint], voices: usize) -> Result<Self, engelfo::Error> {
        beat_point_at(points, Time::ZERO)?;
        let mut spans = Vec::new();
        let mut start = None;
        let mut before = Time::ZERO;
        for point in points {
            if point.clock_rate == Time::ZERO {
                start.get_or_insert(point.clock_frame);
            } else if let Some(start) = start.take() {
                let end = point.clock_frame;
                spans.push(StoppedSpan {
                    start,
                    end: Some(end),
                    before,
                });
                before = before.checked_add(end.checked_sub(start)?)?;
            }
        }
        if let Some(start) = start {
            spans.push(StoppedSpan {
                start,
                end: None,
                before,
            });
        }
        Ok(Self {
            spans,
            onsets: vec![Time::ZERO; voices],
        })
    }

    fn at(&self, frame: Time) -> Result<Time, engelfo::Error> {
        let index = self.spans.partition_point(|span| span.start <= frame);
        let Some(span) = self.spans.get(index.wrapping_sub(1)) else {
            return Ok(Time::ZERO);
        };
        let at = frame.min(span.end.unwrap_or(frame));
        span.before.checked_add(at.checked_sub(span.start)?)
    }

    fn capture_onset(&mut self, voice: usize, frame: Time) -> Result<(), engelfo::Error> {
        self.onsets[voice] = self.at(frame)?;
        Ok(())
    }

    pub(super) fn elapsed(&self, voice: usize, frame: Time) -> Result<Time, engelfo::Error> {
        self.at(frame)?.checked_sub(self.onsets[voice])
    }
}

impl engelfo::patch::ClockMapping for Clocks<'_> {
    fn local_time(&self, child: &str, at: Time) -> Result<Time, engelfo::Error> {
        clock_at(self.points, self.kinds.get(child).copied().unwrap_or(0), at)
    }

    fn host_time(&self, child: &str, at: Time) -> Result<Option<Time>, engelfo::Error> {
        if self.kinds.get(child).copied().unwrap_or(0) == 0 {
            return Ok(Some(at));
        }
        for (index, point) in self.points.iter().enumerate() {
            if point.clock_rate > Time::ZERO && at >= point.clock_beat {
                let frame = point.clock_frame.checked_add(
                    at.checked_sub(point.clock_beat)?
                        .checked_div(point.clock_rate)?,
                )?;
                if self
                    .points
                    .get(index + 1)
                    .is_none_or(|n| frame <= n.clock_frame)
                {
                    return Ok(Some(frame));
                }
            }
        }
        Ok(None)
    }
}

impl PatchHost {
    pub(super) fn prepare(runtime: &GeneratorBank) -> NativeResult<Option<Self>> {
        let lfos: Vec<String> = runtime
            .lfo_owners
            .iter()
            .map(|i| format!("lfo-{i}"))
            .collect();
        let named: Vec<String> = runtime
            .named_owners
            .iter()
            .map(|i| format!("named-{i}"))
            .collect();
        let staged: Vec<String> = runtime
            .staged_owners
            .iter()
            .map(|i| format!("stage-{i}"))
            .collect();
        let transforms: Vec<String> = (0..runtime.envelfo_transforms.len())
            .map(|i| format!("signal-{i}"))
            .collect();
        let mut body = Patch {
            children: vec![],
            outputs: vec![],
            event_outputs: vec![],
            connections: vec![],
        };
        let mut keys = StreamKeys::default();
        let mut clocks = BTreeMap::new();
        // Graph inputs include the authored LFO range. Audio route coefficients
        // are prepared against the raw waveform, so patch_value undoes this
        // affine range while keeping the core's activation weight separate.
        let mut shapes = vec![(0.0, 1.0); lfos.len()];
        for (_, inputs, _, _, _) in &runtime.envelfo_transforms {
            for &(kind, source, center, depth) in inputs {
                if kind == 0 {
                    shapes[runtime.lfo_owners[source]] = (center, depth);
                }
            }
        }
        for (i, definition) in runtime.lfo_definitions.iter().enumerate() {
            if runtime.lfo_owners[i] != i || matches!(runtime.audio_lfos.get(i), Some(Some(_))) {
                continue;
            }
            let mut lfo = definition.body.clone();
            (lfo.center, lfo.depth) = shapes[i];
            let kind = if lfo.driver == lfo::Driver::Transport {
                2
            } else {
                u8::from(lfo.clock == lfo::Clock::Beats)
            };
            clocks.insert(lfos[i].clone(), kind);
            body.children.push(Child {
                name: lfos[i].clone(),
                node: if definition.scope == 3 && definition.stopped_transport.is_none() {
                    Node::LFO {
                        body: lfo,
                        markers: vec![],
                    }
                } else {
                    Node::Input
                },
            });
        }
        for (i, definition) in runtime.named_envelopes.iter().enumerate() {
            if runtime.named_owners[i] != i {
                continue;
            }
            clocks.insert(named[i].clone(), u8::from(definition.beat_clock));
            let node = if definition.capture.is_some() {
                Node::Input
            } else if let Some((key, minimum, maximum)) = definition.sample_hold {
                keys.samples.insert(named[i].clone(), key);
                Node::SampleHold(SampleHold { minimum, maximum })
            } else {
                Node::Envelope(definition.body.clone())
            };
            body.children.push(Child {
                name: named[i].clone(),
                node,
            });
        }
        for (i, definition) in runtime.staged_envelfos.iter().enumerate() {
            if runtime.staged_owners[i] != i {
                continue;
            }
            clocks.insert(staged[i].clone(), u8::from(definition.beat_clock));
            body.children.push(Child {
                name: staged[i].clone(),
                node: Node::Stages(definition.body.clone()),
            });
        }
        for (i, (kind, inputs, scale, offset, initial)) in
            runtime.envelfo_transforms.iter().enumerate()
        {
            let mut names = vec![];
            for &(source_kind, source, _, _) in inputs {
                let name = match source_kind {
                    0 => lfos[source].clone(),
                    1 => named[source].clone(),
                    2 => staged[source].clone(),
                    _ => transforms[source].clone(),
                };
                names.push(name);
            }
            let input = names[0].clone();
            let operator = match kind {
                0 => Operator::Sum(names),
                1 => Operator::Product(names),
                2 => Operator::Affine {
                    input,
                    scale: *scale,
                    offset: *offset,
                },
                3 => Operator::Threshold {
                    input,
                    lower: *scale,
                    upper: *offset,
                },
                4 => Operator::Slew {
                    input,
                    rise: *scale,
                    fall: *offset,
                    initial: *initial,
                },
                5 => Operator::Quantize {
                    input,
                    step: *scale,
                    origin: *offset,
                },
                _ => Operator::Latch(input),
            };
            body.children.push(Child {
                name: transforms[i].clone(),
                node: Node::Signal(operator),
            });
            body.outputs.push(Output {
                name: transforms[i].clone(),
                source: transforms[i].clone(),
            });
        }
        for c in &runtime.staged_connections {
            body.connections.push(Connection {
                source: Port {
                    child: staged[c.source].clone(),
                    port: c.port.clone(),
                },
                target: staged[c.destination].clone(),
                action: ConnectionAction::Cue(c.cue.clone()),
                every: c.every as u64,
                offset: c.offset as u64,
                probability: c.probability as f64 / (1_u64 << 53) as f64,
                delay: c.delay,
            });
            keys.connections.push(c.key);
        }
        for (i, c) in runtime.patch_events.iter().enumerate() {
            let source = if c.threshold {
                Port {
                    child: transforms[c.source].clone(),
                    port: if c.marker == Time::ONE {
                        "rising"
                    } else {
                        "falling"
                    }
                    .into(),
                }
            } else {
                let port = format!("marker-{i}");
                let child = body
                    .children
                    .iter_mut()
                    .find(|n| n.name == lfos[c.source])
                    .expect("prepared source exists");
                if let Node::LFO { markers, .. } = &mut child.node {
                    markers.push(Marker {
                        name: port.clone(),
                        position: c.marker,
                    });
                }
                Port {
                    child: lfos[c.source].clone(),
                    port,
                }
            };
            let (target, action) = destination(
                runtime,
                &named,
                &staged,
                &transforms,
                c.destination,
                c.capture,
                &c.cue,
            );
            body.connections.push(Connection {
                source,
                target,
                action,
                every: c.every as u64,
                offset: c.offset as u64,
                probability: c.probability as f64 / (1_u64 << 53) as f64,
                delay: if c.threshold {
                    c.delay.checked_sub(Time::ONE).map_err(core_error)?
                } else {
                    c.delay
                },
            });
            keys.connections.push(c.key);
        }
        for c in &runtime.patch_stage_starts {
            let (target, action) = destination(
                runtime,
                &named,
                &staged,
                &transforms,
                c.destination,
                c.capture,
                &None,
            );
            body.connections.push(Connection {
                source: Port {
                    child: staged[c.source].clone(),
                    port: c.port.clone(),
                },
                target,
                action,
                every: c.every as u64,
                offset: c.offset as u64,
                probability: c.probability as f64 / (1_u64 << 53) as f64,
                delay: c.delay,
            });
            keys.connections.push(c.key);
        }
        if body.children.is_empty() {
            return Ok(None);
        }
        if body.outputs.is_empty() {
            body.outputs.push(Output {
                name: "value".into(),
                source: body.children[0].name.clone(),
            });
        }
        Ok(Some(Self {
            body,
            keys,
            clocks,
            lfos,
            named,
            staged,
            transforms,
            shapes,
        }))
    }
}

impl GeneratorBank {
    pub(crate) fn effect_patch_snapshot(&self) -> PyResult<Option<String>> {
        let Some(host) = &self.patch_host else {
            return Ok(None);
        };
        let state = self.patch_states[0]
            .as_ref()
            .expect("prepared effect Patch");
        let patch = Snapshot::Patch {
            definition: host.body.clone(),
            state: state.clone(),
        }
        .to_json()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        serde_json::to_string(&(patch, &self.pending_releases[0]))
            .map(Some)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub(crate) fn restore_effect_patch(&mut self, snapshot: &str) -> PyResult<()> {
        let invalid = || PyValueError::new_err("Effect Patch snapshot differs from preparation");
        let host = self.patch_host.as_ref().ok_or_else(invalid)?;
        let (patch, releases): (String, Vec<Option<Time>>) = serde_json::from_str(snapshot)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let Snapshot::Patch {
            definition,
            mut state,
        } = Snapshot::from_json(&patch)
            .map_err(|error| PyValueError::new_err(error.to_string()))?
        else {
            return Err(invalid());
        };
        if definition != host.body || releases.len() != self.pending_releases[0].len() {
            return Err(invalid());
        }
        let storage = host
            .body
            .prepare_storage(&mut state, 4096, 0)
            .map_err(core_error)?;
        self.patch_states[0] = Some(state);
        self.patch_storage[0] = Some(storage);
        self.pending_releases[0] = releases;
        Ok(())
    }

    pub(crate) fn prepare_patch(&mut self, frame: usize) -> NativeResult<()> {
        if self.patch_host.is_none() {
            if self
                .lfo_definitions
                .iter()
                .any(|d| d.stopped_transport.is_some())
            {
                self.stopped_clock = Some(
                    StoppedClock::prepare(&self.beat_points, self.patch_states.len())
                        .map_err(core_error)?,
                );
            }
            self.patch_host = PatchHost::prepare(self)?;
            if self.has_stage_capture() {
                self.captured_states =
                    vec![vec![None; self.named_envelopes.len()]; self.patch_states.len()];
            }
        }
        if let Some(host) = &self.patch_host {
            let clock = Clocks {
                points: &self.beat_points,
                kinds: &host.clocks,
            };
            for voice in 0..self.patch_states.len() {
                if self.patch_states[voice].is_none() {
                    self.patch_states[voice] = Some(
                        host.body
                            .initial(
                                frame_position(frame)?,
                                "native",
                                self.envelfo_keys[voice],
                                Some(&host.keys),
                                &clock,
                            )
                            .map_err(core_error)?,
                    );
                }
                if self.patch_storage[voice].is_none() {
                    // Patch outputs are internal signal values; no named output
                    // events leave this host. Connection work remains capped.
                    self.patch_storage[voice] = Some(
                        host.body
                            .prepare_storage(self.patch_states[voice].as_mut().unwrap(), 4096, 0)
                            .map_err(core_error)?,
                    );
                }
            }
        }
        Ok(())
    }

    pub(crate) fn start_patch(&mut self, voice: usize, frame: usize) -> NativeResult<()> {
        let Some(host) = &self.patch_host else {
            return Ok(());
        };
        let clock = Clocks {
            points: &self.beat_points,
            kinds: &host.clocks,
        };
        let at = frame_position(frame)?;
        if let Some(clock) = &mut self.stopped_clock {
            clock.capture_onset(voice, at).map_err(core_error)?;
        }
        let state = self.patch_states[voice]
            .as_mut()
            .expect("prepared Patch state");
        let storage = self.patch_storage[voice]
            .as_mut()
            .expect("prepared Patch storage");
        host.body
            .reset_into(
                state,
                at,
                self.envelfo_keys[voice],
                Some(&host.keys),
                &clock,
                storage,
            )
            .map_err(core_error)?;
        for child in &host.body.children {
            if matches!(child.node, Node::Envelope(_) | Node::Stages(_)) {
                let ordinal = host
                    .body
                    .next_ordinal(state, &child.name)
                    .map_err(core_error)?;
                host.body
                    .command_into(
                        state,
                        &child.name,
                        &ChildEvent {
                            at,
                            ordinal,
                            command: ChildCommand::Playback(Command::NoteOn),
                        },
                        &clock,
                        false,
                        storage,
                    )
                    .map_err(core_error)?;
            }
        }
        self.pending_releases[voice].fill(None);
        if let Some(states) = self.captured_states.get_mut(voice) {
            states.fill(None);
        }
        Ok(())
    }

    pub(super) fn patch_command(
        &mut self,
        voice: usize,
        kind: u8,
        source: usize,
        at: Time,
        command: ChildCommand<&str>,
    ) -> NativeResult<()> {
        let Some(host) = &self.patch_host else {
            return Ok(());
        };
        let name = match kind {
            0 => &host.lfos[source],
            1 => &host.named[source],
            _ => &host.staged[source],
        };
        let state = self.patch_states[voice]
            .as_mut()
            .expect("active voice owns its Patch state");
        let ordinal = host.body.next_ordinal(state, name).map_err(core_error)?;
        host.body
            .command_into(
                state,
                name,
                &ChildEvent {
                    at,
                    ordinal,
                    command,
                },
                &Clocks {
                    points: &self.beat_points,
                    kinds: &host.clocks,
                },
                false,
                self.patch_storage[voice]
                    .as_mut()
                    .expect("prepared Patch storage"),
            )
            .map_err(core_error)?;
        Ok(())
    }

    pub(crate) fn settle_patches(
        &mut self,
        active: &[bool],
        frame: usize,
        inclusive: bool,
    ) -> NativeResult<()> {
        let at = frame_position(frame)?;
        for (voice, &running) in active.iter().enumerate() {
            if !running {
                continue;
            }
            while let Some((t, source)) = self.pending_releases[voice]
                .iter()
                .enumerate()
                .filter(|(i, _)| self.named_envelopes[*i].capture.is_none())
                .filter_map(|(i, t)| {
                    t.filter(|t| if inclusive { *t <= at } else { *t < at })
                        .map(|t| (t, i))
                })
                .min()
            {
                self.patch_command(
                    voice,
                    1,
                    source,
                    t,
                    ChildCommand::Playback(Command::NoteOff),
                )?;
                self.pending_releases[voice][source] = None;
            }
            // The frame observation performs the inclusive event phase once.
            if inclusive {
                continue;
            }
            if let (Some(host), Some(state)) = (&self.patch_host, &mut self.patch_states[voice]) {
                host.body
                    .settle_into(
                        state,
                        at,
                        inclusive,
                        &Clocks {
                            points: &self.beat_points,
                            kinds: &host.clocks,
                        },
                        self.patch_storage[voice]
                            .as_mut()
                            .expect("prepared Patch storage"),
                    )
                    .map_err(core_error)?;
            }
        }
        Ok(())
    }

    pub(crate) fn observe_patch(
        &mut self,
        voice: usize,
        frame: usize,
        controls: &ControlBank,
        callback: Option<CallbackFrame<'_>>,
    ) -> NativeResult<()> {
        let Some(host) = &self.patch_host else {
            return Ok(());
        };
        let at = frame_position(frame)?;
        for (i, definition) in self.lfo_definitions.iter().enumerate() {
            if (definition.scope != 3 || definition.stopped_transport.is_some())
                && self.lfo_owners[i] == i
            {
                let (value, weight) = self.lfo_signal(voice, i, frame, controls)?;
                let (center, depth) = host.shapes[i];
                host.body
                    .set_input(
                        self.patch_states[voice]
                            .as_mut()
                            .expect("prepared Patch state"),
                        &host.lfos[i],
                        (center + depth * value) * weight,
                    )
                    .map_err(core_error)?;
            }
        }
        let state = self.patch_states[voice]
            .as_mut()
            .expect("active voice owns its Patch state");
        if let Some(captured) = self.captured_states.get_mut(voice) {
            let frame = i64::try_from(frame)
                .map_err(|_| NativeError::Message("Envelope capture frame overflow"))?;
            for (index, definition) in self.named_envelopes.iter().enumerate() {
                if self.named_owners[index] != index {
                    continue;
                }
                let Some(capture) = &definition.capture else {
                    continue;
                };
                let pending = &mut self.pending_releases[voice][index];
                let release = pending.is_some_and(|release| release <= at);
                let (current, value) = capture.definition.observe(
                    captured[index].map(|(current, _)| current),
                    frame,
                    release,
                    controls,
                    voice,
                    callback,
                )?;
                if release {
                    *pending = None;
                }
                captured[index] = Some((current, value));
                host.body
                    .set_input(state, &host.named[index], value.value * value.weight)
                    .map_err(core_error)?;
            }
        }
        let storage = self.patch_storage[voice]
            .as_mut()
            .expect("prepared Patch storage");
        host.body
            .advance_into(
                state,
                at,
                at.checked_add(Time::ONE).map_err(core_error)?,
                &Clocks {
                    points: &self.beat_points,
                    kinds: &host.clocks,
                },
                storage,
            )
            .map_err(core_error)?;
        let base = voice * self.envelfo_transforms.len();
        for (i, value) in storage.values().take(host.transforms.len()).enumerate() {
            self.envelfo_transform_values[base + i] = value;
        }
        Ok(())
    }

    pub(super) fn patch_value(
        &self,
        voice: usize,
        kind: u8,
        source: usize,
        frame: usize,
    ) -> NativeResult<lfo::Value> {
        if kind == 1 && self.named_envelopes[source].capture.is_some() {
            return self.captured_states[voice][self.named_owners[source]]
                .map(|(_, value)| value)
                .ok_or(NativeError::Message("Missing captured envelope value"));
        }
        let host = self
            .patch_host
            .as_ref()
            .expect("prepared Patch owns executable children");
        let name = match kind {
            0 => &host.lfos[source],
            1 => &host.named[source],
            _ => &host.staged[source],
        };
        let state = self.patch_states[voice]
            .as_ref()
            .expect("active voice owns its Patch state");
        let mut value = host
            .body
            .child_value(
                state,
                name,
                frame_position(frame)?,
                &Clocks {
                    points: &self.beat_points,
                    kinds: &host.clocks,
                },
            )
            .map_err(core_error)?;
        if kind == 0 {
            let (center, depth) = host.shapes[self.lfo_owners[source]];
            value.value = if depth == 0.0 {
                0.0
            } else {
                (value.value - center) / depth
            };
        }
        Ok(value)
    }
}

pub(super) fn clock_at(points: &[BeatPoint], kind: u8, at: Time) -> Result<Time, engelfo::Error> {
    if kind == 0 {
        return Ok(at);
    }
    let point = beat_point_at(points, at)?;
    let origin = if kind == 2 {
        point.song_beat
    } else {
        point.clock_beat
    };
    point.beat_at(origin, at)
}

pub(super) fn beat_point_at(points: &[BeatPoint], at: Time) -> Result<&BeatPoint, engelfo::Error> {
    let index = points.partition_point(|p| p.clock_frame <= at);
    points
        .get(index.wrapping_sub(1))
        .ok_or(engelfo::Error::InvalidDefinition(
            "beat clock requires a tempo map",
        ))
}

impl BeatPoint {
    pub(super) fn beat_at(&self, origin: Time, at: Time) -> Result<Time, engelfo::Error> {
        origin.checked_add(
            at.checked_sub(self.clock_frame)?
                .checked_mul(self.clock_rate)?,
        )
    }
}

fn destination(
    runtime: &GeneratorBank,
    named: &[String],
    staged: &[String],
    transforms: &[String],
    index: usize,
    capture: bool,
    cue: &Option<String>,
) -> (String, ConnectionAction) {
    if capture {
        (transforms[index].clone(), ConnectionAction::Capture)
    } else if let Some(cue) = cue {
        (staged[index].clone(), ConnectionAction::Cue(cue.clone()))
    } else {
        (
            named[index].clone(),
            if runtime.named_envelopes[index].sample_hold.is_some() {
                ConnectionAction::Sample
            } else {
                ConnectionAction::Start
            },
        )
    }
}
