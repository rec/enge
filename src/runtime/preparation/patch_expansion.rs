//! Materialize the host bindings and event connections for authored Patches.
use super::bindings::Context;
use super::invalid;
use pyo3::prelude::*;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use ufor::control::{Polarity, Scope};
use ufor::envelfo::{self, Body, EventAction, PatchNode, PreparationLimits, SignalOperation};
use ufor::identifier::Identifier;
use ufor::modulation::{Modulation, Source, SourceScope};
use ufor::samples::processing::{Binding, GeneratorBinding, ReleaseTiming};

pub(super) fn expand(
    context: &mut Context,
    binding_order: &[String],
    maximum: usize,
) -> PyResult<()> {
    let authored = context.bindings.clone();
    let original_connections = context.connections.len();
    let authored_names: BTreeSet<_> = authored.iter().map(Binding::name).collect();
    let mut sources = context.modulation.sources().to_vec();
    let mut extra = Vec::new();
    let mut additions = BTreeMap::new();
    let mut order = Vec::new();
    let mut expanded = BTreeSet::new();
    let mut children = BTreeSet::new();
    for (i, binding) in authored.iter().enumerate() {
        let Binding::Generator(binding) = binding else {
            continue;
        };
        let Body::Patch(parent) = context.generators[binding.reference()].body() else {
            continue;
        };
        if expanded.insert(binding.reference()) {
            for (child, _) in parent.envelfos() {
                let name = child_name(binding.reference(), child.as_str())?;
                if context.generators.contains_key(&name) || !children.insert(name.clone()) {
                    return Err(invalid(format!(
                        "Patch child Envelfo name collides: {}",
                        name.as_str()
                    )));
                }
            }
        }
        let output = binding.output().expect("validated Patch output selection");
        let child = &parent
            .outputs()
            .iter()
            .find(|(name, _)| name == output)
            .expect("validated Patch output")
            .1;
        let name = child_name(binding.reference(), child.as_str())?;
        let node = &parent
            .envelfos()
            .iter()
            .find(|(n, _)| n == child)
            .expect("validated Patch child")
            .1;
        let PatchNode::Generator(generator) = node else {
            continue;
        };
        if parent.envelfos().iter().any(|(_, n)| matches!(n, PatchNode::Signal(s)
            if matches!(s.operation(), SignalOperation::Latch | SignalOperation::Threshold { .. } | SignalOperation::Slew { .. })))
        {
            continue;
        }
        if !additions.contains_key(&name) {
            order.push(name.clone());
            additions.insert(name.clone(), (**generator).clone());
        }
        context.bindings[i] = Binding::Generator(GeneratorBinding::new(
            binding.name().clone(),
            name,
            None,
            binding.release_timing(),
        ));
    }
    let mut referenced: BTreeSet<_> = context
        .bindings
        .iter()
        .filter_map(|b| match b {
            Binding::Generator(binding) => Some(binding.reference().clone()),
            _ => None,
        })
        .collect();
    let mut parents = Vec::new();
    for parent_name in &context.order {
        let root = &context.generators[parent_name];
        let Body::Patch(parent) = root.body() else {
            continue;
        };
        let selections: Vec<_> = authored
            .iter()
            .filter_map(|binding| match binding {
                Binding::Generator(binding) if binding.reference() == parent_name => {
                    Some(binding.output().expect("validated Patch output selection"))
                }
                _ => None,
            })
            .collect();
        if selections.is_empty() {
            continue;
        }
        parents.push(parent_name);
        let nodes: BTreeMap<_, _> = parent
            .envelfos()
            .iter()
            .map(|(name, node)| (name, node))
            .collect();
        for child in parent
            .generator_dependencies(&selections)
            .map_err(invalid)?
        {
            let name = child_name(parent_name, child.as_str())?;
            let PatchNode::Generator(generator) = nodes[child] else {
                unreachable!("literal Patch dependency");
            };
            if !additions.contains_key(&name) {
                order.push(name.clone());
                additions.insert(name.clone(), (**generator).clone());
            }
            if !referenced.insert(name.clone()) {
                continue;
            }
            if authored_names.contains(&name) {
                return Err(invalid(format!(
                    "Patch child binding name collides: {}",
                    name.as_str()
                )));
            }
            let release = authored
                .iter()
                .find_map(|binding| match binding {
                    Binding::Generator(binding)
                        if binding.reference() == parent_name
                            && parent.outputs().iter().any(|(output, node)| {
                                Some(output) == binding.output() && node == child
                            }) =>
                    {
                        Some(binding.release_timing())
                    }
                    _ => None,
                })
                .unwrap_or(ReleaseTiming::Event);
            let scope = match root.settings().scope() {
                Scope::Voice => SourceScope::Voice,
                Scope::Part => SourceScope::Part,
                Scope::Instrument => SourceScope::Instrument,
            };
            let minimum = if matches!(generator.body(), Body::Envelope(e) if e.polarity() == Polarity::Unipolar)
            {
                0.0
            } else {
                -1.0
            };
            let source = Source::new(name.clone(), scope, minimum, 1.0).map_err(invalid)?;
            extra.push((
                Binding::Generator(GeneratorBinding::new(name.clone(), name, None, release)),
                source,
            ));
        }
    }
    // Native snapshots address event-only slots by their prepared binding order.
    let binding_order: BTreeMap<_, _> = binding_order
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    extra.sort_by_key(|(binding, _)| binding_order.get(binding.name().as_str()).copied());
    for (binding, source) in extra {
        context.bindings.push(binding);
        sources.push(source);
    }
    let by_name: BTreeMap<_, _> = authored
        .iter()
        .map(|binding| (binding.name(), binding))
        .collect();
    let mut by_reference = BTreeMap::new();
    for binding in &context.bindings {
        if let Binding::Generator(binding) = binding {
            by_reference
                .entry(binding.reference())
                .or_insert(binding.name());
        }
    }
    for connection in &mut context.connections {
        let Binding::Generator(binding) = by_name[connection.source()] else {
            continue;
        };
        let Body::Patch(parent) = context.generators[binding.reference()].body() else {
            continue;
        };
        let (child, port) = parent
            .event_output_source(connection.port())
            .map_err(invalid)?;
        if !parent
            .envelfos()
            .iter()
            .any(|(name, node)| name.as_str() == child && matches!(node, PatchNode::Generator(_)))
        {
            continue;
        }
        let source = child_name(binding.reference(), child)?;
        let source = by_reference
            .get(&source)
            .ok_or_else(|| invalid("Missing Patch event source binding"))?;
        let mut value = serde_json::to_value(&*connection).map_err(invalid)?;
        value["source"] = json!(source);
        value["port"] = json!(port);
        *connection = serde_json::from_value(value).map_err(invalid)?;
    }
    for parent_name in parents {
        let Body::Patch(parent) = context.generators[parent_name].body() else {
            unreachable!()
        };
        for event in parent.events() {
            let (child, port) = event.source_endpoint();
            if event.action() != EventAction::Cue
                || !parent.envelfos().iter().any(|(name, node)| {
                    name.as_str() == child && matches!(node, PatchNode::Generator(_))
                })
            {
                continue;
            }
            let source = child_name(parent_name, child)?;
            let target = child_name(parent_name, event.target().as_str())?;
            let source = by_reference
                .get(&source)
                .ok_or_else(|| invalid("Missing Patch cue source binding"))?;
            let target = by_reference
                .get(&target)
                .ok_or_else(|| invalid("Missing Patch cue target binding"))?;
            context.connections.push(serde_json::from_value(json!({
                "source": source, "port": port, "destination": target, "cue": event.cue(),
                "every": event.every(), "offset": event.offset(), "probability": event.probability(),
                "delay": event.delay().to_string(),
            })).map_err(invalid)?);
        }
    }
    if additions.is_empty() {
        return Ok(());
    }
    let limits = PreparationLimits::new(maximum).map_err(invalid)?;
    let extra_records = (context.bindings.len() - authored.len())
        .checked_mul(2)
        .and_then(|n| n.checked_add(context.connections.len() - original_connections))
        .and_then(|n| n.checked_add(context.records))
        .ok_or_else(|| invalid("Preparation size overflow"))?;
    context.records = extra_records;
    for generator in additions.values() {
        let value = serde_json::to_value(generator).map_err(invalid)?;
        context.records = context
            .records
            .checked_add(envelfo::preparation_records(&value, limits).map_err(invalid)?)
            .ok_or_else(|| invalid("Preparation size overflow"))?;
    }
    limits.check_records(context.records).map_err(invalid)?;
    context.generators.extend(additions);
    context.order.extend(order);
    let modulation = json!({
        "sources": sources, "parameters": context.modulation.parameters(), "routes": context.modulation.routes(),
    });
    context.modulation = Modulation::decode(modulation, maximum).map_err(invalid)?;
    Ok(())
}

fn child_name(parent: &Identifier, child: &str) -> PyResult<Identifier> {
    Identifier::new(format!("patch-{}-{child}", parent.as_str())).map_err(invalid)
}
