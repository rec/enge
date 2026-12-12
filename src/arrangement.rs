//! Project a validated uFor arrangement into enge's offline render inputs.

use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use ufor::arrangement::ports::{NormalizeMode, OutputBinding};
use ufor::arrangement::{PartScore, PortStream};
use ufor::automation::{self, ArrangementGainTarget, AutomationTarget, MixerTarget};
use ufor::codec::{self, Format};
use ufor::effects::topology::Topology;
use ufor::envelfo::PreparationLimits;
use ufor::error::Error;
use ufor::identifier::Identifier;
use ufor::library::Library;
use ufor::score::Score;
use ufor::time::{TickRange, convert_tick_exact};

#[pyclass(frozen)]
pub(crate) struct ArrangementGain {
    curve: automation::Automation,
    timeline: TickRange,
    source_start: i64,
    freeze: Option<i64>,
}

#[pymethods]
impl ArrangementGain {
    fn values<'py>(
        &self,
        py: Python<'py>,
        start: i64,
        end: i64,
        declared: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(start.abs_diff(end) as usize)
            .map_err(|_| PyValueError::new_err("Arrangement gain block is too large"))?;
        for frame in start..end {
            let frame = self.freeze.map_or(frame, |last| frame.min(last));
            let value = if (self.timeline.start()..self.timeline.end()).contains(&frame) {
                let tick = self.source_start + (frame - self.timeline.start());
                let automation::Value::Number(value) = self
                    .curve
                    .evaluate(tick, Some(automation::Value::Number(declared)))
                    .map_err(|e| PyValueError::new_err(e.to_string()))?
                else {
                    return Err(PyValueError::new_err("Expected numeric arrangement gain"));
                };
                value
            } else {
                declared
            };
            values.push(value);
        }
        Ok(values.into_pyarray(py))
    }
}

pub(crate) fn prepare(
    library: &Library,
    selector: &str,
    outputs: Vec<String>,
    start: i64,
    end: Option<i64>,
    cue: Option<&str>,
    ring_out: bool,
) -> Result<(String, Vec<ArrangementGain>), Error> {
    let selector = selector.parse()?;
    let entry = library.resolve(&selector)?;
    let limits = PreparationLimits::default();
    let Score::Arrangement(score) = library.materialize(&selector, limits)? else {
        return Err(invalid("Expected an arrangement score"));
    };
    let body = score.body();
    let (start, end) = if let Some(name) = cue {
        if start != 0 || end.is_some() {
            return Err(invalid("Choose either a cue or frame bounds"));
        }
        let section = body
            .cues
            .iter()
            .find(|c| c.name.as_str() == name)
            .ok_or_else(|| invalid(&format!("Unknown arrangement cue {name}")))?;
        (section.start, Some(section.end))
    } else {
        (start, end)
    };
    if !score.inputs().is_empty()
        || !score.parameters().is_empty()
        || body.parts.iter().any(|part| !part.parameters.is_empty())
    {
        return Err(invalid(
            "Offline arrangements require embedded events without parameter overrides",
        ));
    }

    let mut parts = BTreeMap::new();
    for part in &body.parts {
        let (identity, definition) = match &part.score {
            PartScore::Inline(child) => (None, child.as_ref()),
            PartScore::Reference(reference) => {
                let (identity, child) = library.resolve_reference(entry.key(), reference)?;
                (Some(identity), child)
            }
        };
        if !matches!(
            definition,
            Score::Instrument(_)
                | Score::SynthInstrument(_)
                | Score::Sequence(_)
                | Score::Automation(_)
        ) {
            return Err(invalid(
                "Offline arrangements support samplers, synths, automation and stored sequences",
            ));
        }
        parts.insert(part.name.as_str(), (identity, definition));
    }
    let graph = score.resolve_streams(entry.key(), limits, |containing, reference| {
        library.resolve_reference(containing, reference)
    })?;
    let mut gains = Vec::new();
    let mut lanes = BTreeMap::new();
    let mut pans = BTreeMap::new();
    let mut parameters = BTreeMap::<_, Vec<_>>::new();
    for clip in &body.control_clips {
        let Score::Automation(control) = parts[clip.source().part.as_str()].1 else {
            return Err(invalid("Expected an automation part"));
        };
        match control.body().target() {
            AutomationTarget::Arrangement(target) => {
                lanes.insert(target, gains.len());
            }
            AutomationTarget::Mixer(MixerTarget::Pan { name }) => {
                pans.insert(name, gains.len());
            }
            AutomationTarget::Mixer(MixerTarget::Effect {
                name,
                processor,
                parameter,
            }) => {
                parameters
                    .entry(name)
                    .or_default()
                    .push(json!({"processor":processor,"parameter":parameter,"lane":gains.len()}));
            }
            AutomationTarget::Parameter(_) => {
                return Err(invalid("Instrument parameter overrides are unsupported"));
            }
        }
        if control.timebase().rate() != score.timebase().rate() {
            return Err(invalid(
                "Arrangement and automation sample rates must match",
            ));
        }
        let placement = clip.prepare(control, score.timebase())?;
        let timeline = placement.timeline();
        let source = placement
            .source_request(timeline)?
            .expect("complete placement");
        gains.push(ArrangementGain {
            curve: control.body().clone(),
            timeline,
            source_start: source.start(),
            freeze: None,
        });
    }
    let outputs = outputs
        .into_iter()
        .map(Identifier::new)
        .collect::<Result<Vec<_>, _>>()?;
    let first = outputs
        .first()
        .ok_or_else(|| invalid("Select at least one arrangement output"))?;
    let contract = graph.output(&[], first)?;
    let PortStream::Audio(stream) = contract.stream else {
        return Err(invalid("Offline arrangement output must be stereo audio"));
    };
    if stream.channels.len() != 2 {
        return Err(invalid("Offline arrangement output must be stereo audio"));
    }
    let sample_rate = contract
        .rate
        .integer_hz()
        .ok_or_else(|| invalid("Offline arrangement output requires an integer sample rate"))?;
    let (_, extent_end) = graph.extent(&[], first)?;
    for output in &outputs[1..] {
        let other = graph.output(&[], output)?;
        if other.rate != contract.rate
            || !matches!(other.stream, PortStream::Audio(a) if a.channels == stream.channels)
        {
            return Err(invalid("Stem sample rates and stereo channels must match"));
        }
        if end.is_none() && graph.extent(&[], output)?.1 != extent_end {
            return Err(invalid(
                "Different stem extents require an explicit end frame",
            ));
        }
    }
    let end = end
        .or(extent_end)
        .ok_or_else(|| invalid("An unbounded output requires an explicit end frame"))?;
    let window = TickRange::new(start, end)?;
    if ring_out {
        for lane in &mut gains {
            lane.freeze = Some(end - 1);
        }
    }
    let mut used = BTreeSet::new();
    for port in score.outputs().iter().filter(|p| outputs.contains(&p.name)) {
        if let OutputBinding::Mix(mix) = &port.binding {
            used.insert(
                mix.track
                    .as_ref()
                    .or(mix.bus.as_ref())
                    .expect("validated mix"),
            );
        }
    }
    for name in body.mix_order().iter().rev() {
        if used.contains(name) {
            used.extend(body.dependencies(name));
        }
    }
    let mut nodes = Vec::new();
    let mut process_start = start;
    let mut latency = BTreeMap::new();
    for name in body.mix_order().iter().filter(|n| used.contains(n)) {
        let bus = body.buses.iter().find(|b| b.name == *name);
        let (effects, pan, gain) = if let Some(bus) = bus {
            (&bus.effects, bus.pan, bus.gain)
        } else {
            let track = body
                .tracks
                .iter()
                .find(|t| t.name == *name)
                .expect("validated track");
            (&track.effects, track.pan, 1.0)
        };
        let arrival = body
            .dependencies(name)
            .map(|s| latency[s])
            .max()
            .unwrap_or(0i64);
        let delay = if let Some(effects) = effects {
            process_start = 0;
            let topology = Topology::decode(effects.clone(), limits)?;
            let frames = topology.latencies(sample_rate)?;
            let output = effects["output"]["processor"]
                .as_str()
                .ok_or_else(|| invalid("Invalid effect output"))?;
            frames[&Identifier::new(output.into())?]
        } else {
            0
        };
        latency.insert(
            name,
            arrival.checked_add(delay).ok_or(Error::ArithmeticRange)?,
        );
        let routes = body
            .routes
            .iter()
            .filter(|r| r.destination == *name)
            .map(|r| {
                json!({"name":r.name,"source": r.source, "gain": r.gain,
                "lane": lanes.get(&ArrangementGainTarget::Route {
                    name: r.source.clone(), destination: r.destination.clone()
                })})
            })
            .collect::<Vec<_>>();
        nodes.push(
            json!({"name":name, "effects":effects,"pan":pan,"pan_lane":pans.get(name),
            "arrival":arrival,"latency":latency[name],
            "parameters":parameters.remove(name).unwrap_or_default(),"gain":gain,
            "lane":lanes.get(&ArrangementGainTarget::Bus{name:name.clone()}),
            "routes":routes,"bus":bus.is_some(),"is_return":bus.is_some_and(|b| b.is_return)}),
        );
    }
    let lookahead = latency.values().copied().max().unwrap_or(0);
    let process_end = end.checked_add(lookahead).ok_or(Error::ArithmeticRange)?;
    let input_end = if ring_out { end } else { process_end };
    let (windows, events) =
        graph.render_inputs(window, TickRange::new(process_start, input_end)?, &outputs)?;
    let mut deliveries = BTreeMap::<String, Vec<_>>::new();
    for mut delivery in events {
        let part = part_name(&delivery.part)?;
        let part = Identifier::new(part.into())?;
        let input = graph.input(&[part], &delivery.input)?;
        delivery.event.tick = convert_tick_exact(delivery.event.tick, input.rate, contract.rate)?;
        deliveries
            .entry(delivery.part)
            .or_default()
            .push(delivery.event);
    }
    let mut instances = BTreeMap::new();
    for ((path, port), window) in windows {
        if path == "root" {
            continue;
        }
        let part = part_name(&path)?;
        let child = graph.output(&[Identifier::new(part.into())?], &port)?;
        if child.rate.integer_hz() != Some(sample_rate) {
            return Err(invalid("Arrangement and part sample rates must match"));
        }
        let (identity, definition) = parts[part];
        if matches!(definition, Score::Automation(_)) {
            continue;
        }
        let mut origin = entry.content_origin().unwrap_or(entry.key());
        let materialized;
        let definition = if let Some(identity) = identity {
            let selector = identity.parse()?;
            let entry = library.resolve(&selector)?;
            origin = entry.content_origin().unwrap_or(entry.key());
            materialized = library.materialize(&selector, limits)?;
            &materialized
        } else {
            definition
        };
        let input = match definition {
            Score::Instrument(score) => &score.input().name,
            Score::SynthInstrument(score) => &score.input().name,
            _ => {
                return Err(invalid(
                    "Offline arrangement audio requires sampler or synth parts",
                ));
            }
        };
        let input_rate = graph.input(&[Identifier::new(part.into())?], input)?.rate;
        let events = deliveries.remove(&path).unwrap_or_default();
        instances.insert(
            path,
            json!({
                "origin": origin,
                "score": codec::score_text(definition, Format::Json)?,
                "input": input,
                "input_rate": input_rate,
                "window": window,
                "events": events,
            }),
        );
    }

    let mut stems = BTreeMap::new();
    let mut clips = Vec::new();
    for output in &outputs {
        let binding = &score
            .outputs()
            .iter()
            .find(|port| &port.name == output)
            .expect("validated arrangement output")
            .binding;
        match binding {
            OutputBinding::Part(part) => {
                // Keep forwarded outputs outside the track and bus namespace.
                let source = format!("root/{}", output.as_str());
                clips.push(clip(&part.part, &source, start, start, end, 1.0, None));
                stems.insert(output, json!({"source": source, "gain": 1.0}));
            }
            OutputBinding::Mix(mix) => {
                if mix.normalize != NormalizeMode::None {
                    return Err(invalid(
                        "Offline arrangement output normalization is unsupported",
                    ));
                }
                let source = mix
                    .track
                    .as_ref()
                    .or(mix.bus.as_ref())
                    .expect("validated mix");
                stems.insert(
                    output,
                    json!({"source": source, "gain": mix.gain,"route":mix.route,"tap":mix.tap}),
                );
            }
        }
    }
    clips.extend(body.clips.iter().filter_map(|placement| {
        if !used.contains(&placement.track) {
            return None;
        }
        let first = process_start.max(placement.timeline_start);
        let last = input_end
            .min(placement.timeline_start + (placement.source_end - placement.source_start));
        (first < last).then(|| {
            clip(
                &placement.source.part,
                placement.track.as_str(),
                placement.source_start + (first - placement.timeline_start),
                first,
                last,
                placement.gain,
                lanes.get(&ArrangementGainTarget::Clip {
                    name: placement.name.clone(),
                }),
            )
        })
    }));
    Ok((
        json!({
            "sample_rate": sample_rate,
            "channels": stream.channels,
            "start": start,
            "end": end,
            "outputs": stems,
            "cues": body.cues,
            "instances": instances,
            "clips": clips,
            "nodes": nodes,
            "master":body.master,
            "process_start":process_start,
            "lookahead":lookahead,
        })
        .to_string(),
        gains,
    ))
}

fn clip(
    part: &Identifier,
    track: &str,
    source: i64,
    start: i64,
    end: i64,
    gain: f64,
    lane: Option<&usize>,
) -> Value {
    json!({
        "part": format!("root/{}", part.as_str()),
        "track": track,
        "source_start": source,
        "start": start,
        "end": end,
        "gain": gain,
        "lane": lane,
    })
}

fn part_name(path: &str) -> Result<&str, Error> {
    path.strip_prefix("root/")
        .filter(|name| !name.contains('/'))
        .ok_or_else(|| invalid("Offline arrangement requires a direct part instance"))
}

fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}
