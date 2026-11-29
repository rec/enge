//! Compile effect control tables from authored modulation declarations.
mod slots;

use super::runtime::controls::Definitions;
use numpy::{IntoPyArray, PyArray2, ndarray::Array2};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use ufor::codec::{self, Format};
use ufor::control::Scope;
use ufor::effects::actions::PreparedAction;
use ufor::effects::topology::Topology;
use ufor::envelfo::{PreparationLimits, preparation_records};
use ufor::identifier::Identifier;
use ufor::modulation::{Interpolation, Modulation, Operation};

type GraphTopology = (
    Vec<String>,
    BTreeMap<String, Vec<String>>,
    Vec<String>,
    BTreeMap<String, i64>,
);

#[pyclass(frozen)]
pub(crate) struct PreparedEffectGraph {
    topology: Topology,
    nodes: BTreeMap<Identifier, usize>,
    inputs: BTreeMap<String, usize>,
    slots: BTreeMap<String, BTreeMap<String, usize>>,
}

#[pymethods]
impl PreparedEffectGraph {
    #[new]
    #[pyo3(signature = (document, *, max_records=10000))]
    fn new(document: &str, max_records: usize) -> PyResult<Self> {
        let limits = PreparationLimits::new(max_records).map_err(invalid)?;
        let data = codec::parse_value(document, Format::Json).map_err(invalid)?;
        let slots = data["processors"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|p| Some((p["name"].as_str()?.to_owned(), slots::parameters(p))))
            .collect();
        let inputs = data["inputs"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
            .filter_map(|(index, input)| Some((input["name"].as_str()?.to_owned(), index)))
            .collect();
        let topology = Topology::decode(data, limits).map_err(invalid)?;
        let nodes = topology
            .order()
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, name)| (name, index))
            .collect();
        Ok(Self {
            topology,
            nodes,
            inputs,
            slots,
        })
    }

    fn parameter_slots(&self) -> BTreeMap<String, BTreeMap<String, usize>> {
        self.slots.clone()
    }

    fn topology(&self, sample_rate: i64) -> PyResult<GraphTopology> {
        let topology = &self.topology;
        let latencies = topology.latencies(sample_rate).map_err(invalid)?;
        let channel_names = |channels: &[Identifier]| {
            channels
                .iter()
                .map(|name| name.as_str().to_owned())
                .collect()
        };
        Ok((
            channel_names(topology.order()),
            topology
                .layouts()
                .iter()
                .map(|(name, channels)| (name.as_str().to_owned(), channel_names(channels)))
                .collect(),
            channel_names(topology.output_channels()),
            latencies
                .into_iter()
                .map(|(name, frames)| (name.into(), frames))
                .collect(),
        ))
    }

    fn validate_actions(&self, documents: Vec<String>) -> PyResult<()> {
        for document in documents {
            let action = codec::parse_effect_action(&document, Format::Json).map_err(invalid)?;
            self.topology.validate_action(&action).map_err(invalid)?;
        }
        Ok(())
    }

    fn encode_actions<'py>(
        &self,
        py: Python<'py>,
        documents: Vec<String>,
        start: i64,
        end: i64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        if end <= start {
            return Err(PyIndexError::new_err(
                "Native live effect interval must be nonempty",
            ));
        }
        let mut actions = documents
            .iter()
            .map(|text| codec::parse_effect_action(text, Format::Json).map_err(invalid))
            .collect::<PyResult<Vec<_>>>()?;
        if actions
            .iter()
            .any(|action| !(start..end).contains(&action.tick()))
        {
            return Err(PyIndexError::new_err(
                "Effect action is outside the native live interval",
            ));
        }
        actions.sort_by_key(|action| (action.tick(), action.ordinal()));
        let count = actions.len();
        let mut rows = Vec::with_capacity(count * 6);
        for action in actions {
            let offset = action
                .tick()
                .checked_sub(start)
                .ok_or_else(|| invalid("effect action frame offset exceeds its range"))?
                as f64;
            let row = match self.topology.prepare_action(&action).map_err(invalid)? {
                PreparedAction::Parameter {
                    processor,
                    parameter,
                    value,
                    duration_frames,
                } => {
                    let slot = self
                        .slots
                        .get(processor.as_str())
                        .and_then(|slots| slots.get(parameter.as_str()))
                        .ok_or_else(|| {
                            invalid(format!(
                                "no native slot for {}.{}",
                                processor.as_str(),
                                parameter.as_str()
                            ))
                        })?;
                    [
                        offset,
                        0.0,
                        self.nodes[processor] as f64,
                        *slot as f64,
                        value,
                        duration_frames as f64,
                    ]
                }
                PreparedAction::Bypass {
                    processor,
                    bypassed,
                    duration_frames,
                } => [
                    offset,
                    0.0,
                    self.nodes[processor] as f64,
                    2.0,
                    f64::from(u8::from(!bypassed)),
                    duration_frames as f64,
                ],
                PreparedAction::Freeze { processor, frozen } => [
                    offset,
                    1.0,
                    self.nodes[processor] as f64,
                    0.0,
                    f64::from(u8::from(frozen)),
                    0.0,
                ],
                PreparedAction::InputEnd { input } => {
                    let index = self
                        .inputs
                        .get(input.as_str())
                        .ok_or_else(|| invalid("no native slot for effect input"))?;
                    [offset, 2.0, *index as f64, 0.0, 0.0, 0.0]
                }
                PreparedAction::Stop => [offset, 3.0, 0.0, 0.0, 0.0, 0.0],
                PreparedAction::Capture { processor, release } => [
                    offset,
                    if release { 5.0 } else { 4.0 },
                    self.nodes[processor] as f64,
                    0.0,
                    0.0,
                    0.0,
                ],
            };
            rows.extend_from_slice(&row);
        }
        Array2::from_shape_vec((count, 6), rows)
            .map(|rows| rows.into_pyarray(py))
            .map_err(invalid)
    }
}

#[pyfunction]
#[pyo3(signature = (document, processors, slots, followers, *, max_records=10000))]
pub(crate) fn prepare_effect_controls(
    document: &str,
    processors: Vec<(usize, String)>,
    slots: Vec<(usize, usize)>,
    followers: Vec<(String, usize)>,
    max_records: usize,
) -> PyResult<Definitions> {
    let limits = PreparationLimits::new(max_records).map_err(invalid)?;
    let mut records = slots
        .len()
        .checked_add(followers.len())
        .and_then(|n| n.checked_add(processors.len()))
        .ok_or_else(|| invalid("effect preparation record overflow"))?;
    limits.check_records(records).map_err(invalid)?;
    let characters = std::iter::once(document)
        .chain(processors.iter().map(|(_, text)| text.as_str()))
        .flat_map(str::chars)
        .take(codec::MAX_SCORE_CHARACTERS + 1)
        .count();
    if characters > codec::MAX_SCORE_CHARACTERS {
        return Err(invalid(
            "effect preparation exceeds document character limit",
        ));
    }
    let data = codec::parse_value(document, Format::Json).map_err(invalid)?;
    let remaining = PreparationLimits::new(max_records - records).map_err(invalid)?;
    records += preparation_records(&data, remaining).map_err(invalid)?;
    let modulation = Modulation::decode(data, max_records).map_err(invalid)?;
    if slots.len() != modulation.parameters().len() {
        return Err(invalid("effect slots must match modulation parameters"));
    }
    let mut definitions = BTreeMap::new();
    let mut names = BTreeSet::new();
    for (node, text) in processors {
        let available = PreparationLimits::new(max_records - records).map_err(invalid)?;
        let definition =
            codec::parse_effect_processor(&text, Format::Json, available).map_err(invalid)?;
        let data = serde_json::to_value(&definition).map_err(invalid)?;
        records += preparation_records(&data, available).map_err(invalid)?;
        if !names.insert(definition.name().clone())
            || definitions.insert(node, definition).is_some()
        {
            return Err(invalid("duplicate effect processor slot or name"));
        }
    }
    let mut addresses = BTreeMap::new();
    let mut targets = Vec::with_capacity(slots.len());
    let mut parameters_by_node = BTreeMap::<_, Vec<_>>::new();
    for (parameter, (node, field)) in modulation.parameters().iter().zip(slots) {
        if parameter.scope() != Scope::Voice {
            return Err(invalid("effect parameters belong to one graph instance"));
        }
        if !definitions.contains_key(&node) {
            return Err(invalid("effect target node does not match processor"));
        }
        parameters_by_node.entry(node).or_default().push(parameter);
        addresses.insert(parameter.target(), targets.len());
        targets.push((node, field, parameter.minimum(), parameter.maximum()));
    }
    for (node, parameters) in parameters_by_node {
        definitions[&node]
            .validate_parameters(parameters)
            .map_err(invalid)?;
    }
    let sources: BTreeMap<_, _> = modulation
        .sources()
        .iter()
        .map(|source| (source.name(), source))
        .collect();
    let mut follower_nodes = BTreeMap::new();
    for (name, node) in followers {
        let name = Identifier::new(name).map_err(invalid)?;
        if !sources.contains_key(&name)
            || follower_nodes
                .insert(name, i64::try_from(node).map_err(invalid)?)
                .is_some()
        {
            return Err(invalid("unknown or duplicate effect follower source"));
        }
    }
    let mut routes: Vec<_> = modulation.routes().iter().collect();
    routes.sort_by(|a, b| a.source().cmp(b.source()).then(a.name().cmp(b.name())));
    let routes = routes
        .into_iter()
        .map(|route| {
            let source = sources[route.source()];
            (
                addresses[route.target()],
                follower_nodes.get(route.source()).copied().unwrap_or(-1),
                u8::from(route.operation() == Operation::Multiply),
                match route.interpolation() {
                    Interpolation::Linear => 0,
                    Interpolation::Step => 1,
                    Interpolation::Exponential => 2,
                },
                route
                    .points()
                    .iter()
                    .map(|point| (point.input(), point.amount()))
                    .collect(),
                source.minimum(),
                source.maximum(),
                route.name().as_str().to_owned(),
            )
        })
        .collect();
    Ok((targets, routes))
}

fn invalid(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("Effect control preparation: {error}"))
}
