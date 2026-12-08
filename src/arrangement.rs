//! Project a validated uFor arrangement into enge's offline render inputs.

use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use ufor::arrangement::ports::{NormalizeMode, OutputBinding};
use ufor::arrangement::{PartScore, PortStream};
use ufor::codec::{self, Format};
use ufor::envelfo::PreparationLimits;
use ufor::error::Error;
use ufor::identifier::Identifier;
use ufor::library::Library;
use ufor::score::Score;
use ufor::time::{TickRange, convert_tick_exact};

pub(crate) fn prepare(
    library: &Library,
    selector: &str,
    output: &str,
    start: i64,
    end: Option<i64>,
) -> Result<String, Error> {
    let selector = selector.parse()?;
    let entry = library.resolve(&selector)?;
    let limits = PreparationLimits::default();
    let Score::Arrangement(score) = library.materialize(&selector, limits)? else {
        return Err(invalid("Expected an arrangement score"));
    };
    let body = score.body();
    if !score.inputs().is_empty()
        || !score.parameters().is_empty()
        || !body.control_clips.is_empty()
        || body.parts.iter().any(|part| !part.parameters.is_empty())
    {
        return Err(invalid(
            "Offline arrangements require embedded events and static, unparameterized routing",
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
            Score::Instrument(_) | Score::SynthInstrument(_) | Score::Sequence(_)
        ) {
            return Err(invalid(
                "Offline arrangement parts must be samplers, synths, or stored sequences",
            ));
        }
        parts.insert(part.name.as_str(), (identity, definition));
    }
    let graph = score.resolve_streams(entry.key(), limits, |containing, reference| {
        library.resolve_reference(containing, reference)
    })?;
    let output = Identifier::new(output.into())?;
    let contract = graph.output(&[], &output)?;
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
    let (_, extent_end) = graph.extent(&[], &output)?;
    let end = end
        .or(extent_end)
        .ok_or_else(|| invalid("An unbounded output requires an explicit end frame"))?;
    let window = TickRange::new(start, end)?;
    let selected = Some(std::slice::from_ref(&output));
    let windows = graph.evaluation_windows(window, selected)?;
    let mut deliveries = BTreeMap::<String, Vec<_>>::new();
    for mut delivery in graph.performance_trace(window, selected)? {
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

    let binding = &score
        .outputs()
        .iter()
        .find(|port| port.name == output)
        .expect("validated arrangement output")
        .binding;
    let (source, gain, clips, buses) = match binding {
        OutputBinding::Part(part) => (
            &output,
            1.0,
            vec![clip(&part.part, &output, start, start, end, 1.0)],
            Vec::new(),
        ),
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
            let mut used = BTreeSet::from([source]);
            for bus in body.bus_order().iter().rev() {
                if used.contains(bus) {
                    used.extend(
                        body.routes
                            .iter()
                            .filter(|r| r.destination == *bus)
                            .map(|r| &r.source),
                    );
                }
            }
            let clips = body
                .clips
                .iter()
                .filter_map(|placement| {
                    if !used.contains(&placement.track) {
                        return None;
                    }
                    let first = start.max(placement.timeline_start);
                    let last = end.min(
                        placement.timeline_start + (placement.source_end - placement.source_start),
                    );
                    (first < last).then(|| {
                        clip(
                            &placement.source.part,
                            &placement.track,
                            placement.source_start + (first - placement.timeline_start),
                            first,
                            last,
                            placement.gain,
                        )
                    })
                })
                .collect();
            let buses = body
                .bus_order()
                .iter()
                .filter(|name| used.contains(name))
                .map(|name| {
                    let bus = body
                        .buses
                        .iter()
                        .find(|bus| bus.name == *name)
                        .expect("validated bus");
                    let routes = body
                        .routes
                        .iter()
                        .filter(|route| route.destination == *name)
                        .collect::<Vec<_>>();
                    json!({"name": name, "gain": bus.gain, "routes": routes})
                })
                .collect();
            (source, mix.gain, clips, buses)
        }
    };
    Ok(json!({
        "sample_rate": sample_rate,
        "channels": stream.channels,
        "start": start,
        "end": end,
        "output": source,
        "gain": gain,
        "instances": instances,
        "clips": clips,
        "buses": buses,
    })
    .to_string())
}

fn clip(
    part: &Identifier,
    track: &Identifier,
    source: i64,
    start: i64,
    end: i64,
    gain: f64,
) -> Value {
    json!({
        "part": format!("root/{}", part.as_str()),
        "track": track,
        "source_start": source,
        "start": start,
        "end": end,
        "gain": gain,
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
