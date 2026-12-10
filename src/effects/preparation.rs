//! Compile effect control tables from authored modulation declarations.
mod slots;

use super::runtime::controls::Definitions;
use numpy::{IntoPyArray, PyArray2, ndarray::Array2};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use std::collections::BTreeMap;
use ufor::codec::{self, Format};
use ufor::effects::actions::{LooperCommand, PreparedAction};
use ufor::effects::topology::Topology;
use ufor::envelfo::PreparationLimits;
use ufor::identifier::Identifier;
use ufor::modulation::{Interpolation, Modulation, Operation};
use ufor::samples::processing::Binding;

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

    pub(crate) fn encode_actions<'py>(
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
                    let slot = self.parameter_slot(processor, parameter)?;
                    [
                        offset,
                        0.0,
                        self.nodes[processor] as f64,
                        slot as f64,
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
                PreparedAction::Looper { processor, command } => [
                    offset,
                    6.0,
                    self.nodes[processor] as f64,
                    match command {
                        LooperCommand::Record => 0.0,
                        LooperCommand::Play => 1.0,
                        LooperCommand::Stop => 2.0,
                    },
                    0.0,
                    0.0,
                ],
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

    fn control_plan(&self) -> PyResult<Definitions> {
        let modulation = self.topology.modulation();
        let mut addresses = BTreeMap::new();
        let mut targets = Vec::with_capacity(modulation.parameters().len());
        for parameter in modulation.parameters() {
            let target = parameter.target();
            let node = self.nodes[target.name()];
            let field = self.parameter_slot(target.name(), target.parameter())?;
            addresses.insert(target, targets.len());
            targets.push((node, field, parameter.minimum(), parameter.maximum()));
        }
        let sources: BTreeMap<_, _> = modulation
            .sources()
            .iter()
            .map(|source| (source.name(), source))
            .collect();
        let follower_nodes = self
            .topology
            .bindings()
            .iter()
            .filter_map(|binding| {
                let Binding::Follower(binding) = binding else {
                    return None;
                };
                Some(
                    i64::try_from(self.nodes[binding.processor()])
                        .map(|node| (binding.name(), node))
                        .map_err(invalid),
                )
            })
            .collect::<PyResult<BTreeMap<_, _>>>()?;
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
}

impl PreparedEffectGraph {
    pub(crate) fn modulation(&self) -> &Modulation {
        self.topology.modulation()
    }

    fn parameter_slot(&self, processor: &Identifier, parameter: &Identifier) -> PyResult<usize> {
        self.slots
            .get(processor.as_str())
            .and_then(|slots| slots.get(parameter.as_str()))
            .copied()
            .ok_or_else(|| {
                invalid(format!(
                    "no native slot for {}.{}",
                    processor.as_str(),
                    parameter.as_str()
                ))
            })
    }
}

fn invalid(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("Effect control preparation: {error}"))
}
