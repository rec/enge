//! Compile canonical declarations into the host's existing indexed route tables.
use super::bindings::Context;
use super::fm::PreparedFm;
use super::patch::PatchDeclarations;
use super::{ValidatedGenerator, exact, invalid};
use crate::amplitude::frame_time;
use crate::effects::preparation::PreparedEffectGraph;
use crate::runtime::controls::CallbackControlInput;
use crate::runtime::core_error;
use numpy::IntoPyArray;
use numpy::ndarray::Array2;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySet, PyTuple};
use std::collections::{BTreeMap, BTreeSet};
use ufor::codec::{self, Format};
use ufor::control::{Polarity, Scope};
use ufor::envelfo::{self, Body, Initial, PreparationLimits};
use ufor::identifier::Identifier;
use ufor::modulation::{Interpolation, Operation, SourceScope, Target};
use ufor::samples::processing::{
    Binding, EventKind, FilterBoundary, GeneratorBinding, ReleaseTiming, SoundSettings,
    TargetResolution, route_depth_name,
};
use ufor::voice_start::envelfo_stream_key;

pub(super) type TargetInput = (String, String, usize, Option<f64>, f64, f64);
type RouteMaps = Vec<Vec<(usize, Vec<(f64, f64)>)>>;
type StageConnection = (
    usize,
    String,
    usize,
    String,
    usize,
    usize,
    u64,
    u64,
    (i64, i64),
);

/// Resolve authored defaults before applying renderer profile bounds and indices.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (sample_rate, context, generators, targets, *, sound_settings=None, sampler_settings=false, fm=None, effect_graph=None, patch_binding_order=None, max_records=10000))]
pub(crate) fn prepare_modulation(
    py: Python<'_>,
    sample_rate: f64,
    context: String,
    generators: Vec<(String, String)>,
    mut targets: Vec<TargetInput>,
    sound_settings: Option<&str>,
    sampler_settings: bool,
    fm: Option<&PreparedFm>,
    effect_graph: Option<&PreparedEffectGraph>,
    patch_binding_order: Option<Vec<String>>,
    max_records: usize,
) -> PyResult<Py<PyTuple>> {
    let rate = frame_time(sample_rate)?;
    if sample_rate <= 0.0 {
        return Err(invalid("Invalid modulation host metadata"));
    }
    if effect_graph.is_some() && (!targets.is_empty() || sound_settings.is_some() || fm.is_some()) {
        return Err(invalid(
            "Effect generator targets come from the prepared effect graph",
        ));
    }
    if sampler_settings && (sound_settings.is_none() || fm.is_some() || effect_graph.is_some()) {
        return Err(invalid("Sampler sound settings require sampler modulation"));
    }
    let limits = PreparationLimits::new(max_records).map_err(invalid)?;
    let engine_target = |target: &Target| fm.and_then(|graph| graph.graph.resolve_target(target));
    let mut records = fm.map_or(0, |graph| graph.records);
    if let Some(graph) = fm {
        if graph.rate != sample_rate
            || sound_settings.is_none()
            || targets.len() != 2
            || !targets
                .iter()
                .zip(["amplitude", "tuning_cents"])
                .enumerate()
                .all(|(index, ((name, parameter, slot, default, _, _), field))| {
                    name == "processing"
                        && parameter == field
                        && *slot == index
                        && default.is_none()
                })
        {
            return Err(invalid(
                "FM requires its prepared sample rate and processing slots",
            ));
        }
        targets.extend(graph.targets.iter().cloned());
    }
    let sound = if let Some(text) = sound_settings {
        let length = generators
            .iter()
            .map(|(_, document)| document.as_str())
            .chain([context.as_str(), text])
            .flat_map(str::chars)
            .take(codec::MAX_SCORE_CHARACTERS + 1)
            .count();
        if length > codec::MAX_SCORE_CHARACTERS - fm.map_or(0, |graph| graph.characters) {
            return Err(invalid("Preparation exceeds document character limit"));
        }
        let settings = if sampler_settings {
            codec::parse_sampler_sound_settings(text, Format::Json, limits)
        } else {
            codec::parse_sound_settings_with_targets(text, Format::Json, limits, engine_target)
        }
        .map_err(invalid)?;
        records = records
            .checked_add(
                envelfo::preparation_records(
                    &serde_json::to_value(&settings).map_err(invalid)?,
                    limits,
                )
                .map_err(invalid)?,
            )
            .ok_or_else(|| invalid("Preparation size overflow"))?;
        Some(settings)
    } else {
        None
    };
    let first_filter = targets.len();
    let filters = match &sound {
        Some(settings) => prepare_filters(settings, sample_rate, &mut targets)?,
        None => Array2::zeros((0, 7)),
    };
    let metadata = targets
        .len()
        .checked_add(filters.nrows())
        .and_then(|n| n.checked_add(records))
        .ok_or_else(|| invalid("Preparation size overflow"))?;
    let remaining = max_records
        .checked_sub(metadata)
        .ok_or_else(|| invalid("Preparation exceeds record limit"))?;
    let declarations = Context::parse(
        &context,
        &generators,
        remaining,
        effect_graph.map(PreparedEffectGraph::modulation),
        patch_binding_order.as_deref(),
    )?;
    let metadata = if effect_graph.is_some() {
        targets.extend(declarations.modulation.parameters().iter().enumerate().map(
            |(index, p)| {
                (
                    p.target().name().as_str().to_owned(),
                    p.target().parameter().as_str().to_owned(),
                    index,
                    Some(p.default_value()),
                    p.minimum(),
                    p.maximum(),
                )
            },
        ));
        limits
            .check_records(
                declarations
                    .records
                    .checked_add(targets.len())
                    .ok_or_else(|| invalid("Preparation size overflow"))?,
            )
            .map_err(invalid)?;
        targets.len()
    } else {
        metadata
    };
    let mut values = vec![
        0.0;
        targets
            .len()
            .checked_mul(3)
            .ok_or_else(|| invalid("Parameter size overflow"))?
    ];
    let mut shared = vec![None; targets.len()];
    let mut indices = BTreeMap::new();
    let mut addresses = BTreeSet::new();
    for (name, parameter, index, host_default, minimum, maximum) in &targets {
        let target = Target::new(
            Identifier::new(name.clone()).map_err(invalid)?,
            Identifier::new(parameter.clone()).map_err(invalid)?,
        );
        if *index >= targets.len()
            || !addresses.insert(*index)
            || !minimum.is_finite()
            || !maximum.is_finite()
            || minimum > maximum
        {
            return Err(invalid("Invalid modulation target metadata"));
        }
        let default = match host_default {
            Some(_) if sound.is_some() && (name == "processing" || name.starts_with("filter-")) => {
                return Err(invalid(
                    "Shared modulation target defaults come from SoundSettings",
                ));
            }
            Some(default) => *default,
            None => {
                let settings = sound
                    .as_ref()
                    .ok_or_else(|| invalid("Missing SoundSettings for shared modulation target"))?;
                let TargetResolution::Resolved(facts) = settings
                    .resolve_target_with(&target, engine_target)
                    .map_err(invalid)?
                else {
                    return Err(invalid("Unresolved SoundSettings target"));
                };
                shared[*index] = Some(facts);
                if *index >= first_filter && parameter == "cutoff_hz" {
                    facts.default_value.clamp(*minimum, *maximum)
                } else {
                    facts.default_value
                }
            }
        };
        if !default.is_finite()
            || default < *minimum
            || default > *maximum
            || indices.insert(target, *index).is_some()
        {
            return Err(invalid("Invalid modulation target metadata"));
        }
        values[3 * index..3 * index + 3].copy_from_slice(&[default, *minimum, *maximum]);
    }
    for parameter in declarations.modulation.parameters() {
        let index = indices
            .get(parameter.target())
            .ok_or_else(|| invalid("Persistent runtime has an unsupported modulation target"))?;
        if let Some(facts) = shared[*index] {
            facts.validate_parameter(parameter).map_err(invalid)?;
        }
        values[3 * index..3 * index + 3].copy_from_slice(&[
            parameter.default_value(),
            parameter.minimum(),
            parameter.maximum(),
        ]);
    }
    let sources: BTreeMap<_, _> = declarations
        .modulation
        .sources()
        .iter()
        .map(|s| (s.name(), s))
        .collect();
    let bindings: BTreeMap<_, _> = declarations
        .bindings
        .iter()
        .map(|b| (b.name(), b))
        .collect();
    let mut events: BTreeSet<Identifier> = declarations
        .connections
        .iter()
        .flat_map(|c| [c.source().clone(), c.destination().clone()])
        .collect();
    let mut routes: Vec<_> = declarations.modulation.routes().iter().collect();
    routes.sort_by_key(|r| (r.source(), r.name()));
    let routed: BTreeSet<_> = routes.iter().map(|r| r.source()).collect();
    let mut patch_outputs: BTreeMap<&Identifier, Vec<&Identifier>> = BTreeMap::new();
    let mut projected = BTreeSet::new();
    for binding in &declarations.bindings {
        let Binding::Generator(binding) = binding else {
            continue;
        };
        if let Some(output) = binding.output() {
            patch_outputs
                .entry(binding.reference())
                .or_default()
                .push(output);
        } else {
            projected.insert(binding.reference().as_str());
        }
    }
    let mut children = BTreeSet::new();
    for (name, generator) in &declarations.generators {
        let Body::Patch(parent) = generator.body() else {
            continue;
        };
        let mut outputs = patch_outputs.remove(name).unwrap_or_default();
        // Direct outputs can arrive as bindings to the projected literal child.
        outputs.extend(parent.outputs().iter().filter_map(|(output, child)| {
            projected
                .contains(format!("patch-{}-{}", name.as_str(), child.as_str()).as_str())
                .then_some(output)
        }));
        if outputs.is_empty() {
            continue;
        }
        for child in parent.generator_dependencies(&outputs).map_err(invalid)? {
            children.insert(format!("patch-{}-{}", name.as_str(), child.as_str()));
        }
    }
    for binding in &declarations.bindings {
        if let Binding::Generator(binding) = binding {
            if children.contains(binding.reference().as_str()) {
                events.insert(binding.name().clone());
            }
        }
    }
    if sources
        .keys()
        .filter(|n| !routed.contains(**n))
        .copied()
        .collect::<BTreeSet<_>>()
        != events.iter().filter(|n| !routed.contains(n)).collect()
    {
        return Err(invalid(
            "Persistent synth requires routes for modulation sources",
        ));
    }
    let documents: BTreeMap<_, _> = generators
        .iter()
        .map(|(n, t)| (n.as_str(), t.as_str()))
        .collect();
    let route_depths: BTreeMap<_, _> = declarations
        .modulation
        .parameters()
        .iter()
        .filter_map(|p| route_depth_name(p.target()).map(|name| (name, indices[p.target()])))
        .collect();
    let mut prepared = Prepared::new(declarations.records + metadata, limits);
    let mut patch_routes = 0;
    for route in routes {
        let source = sources
            .get(route.source())
            .ok_or_else(|| invalid("Unresolved modulation source"))?;
        let binding = bindings
            .get(route.source())
            .ok_or_else(|| invalid("Unresolved modulation binding"))?;
        let parameter = *indices
            .get(route.target())
            .ok_or_else(|| invalid("Unresolved modulation target"))?;
        let operation = usize::from(route.operation() == Operation::Multiply);
        let mapping = (
            match route.interpolation() {
                Interpolation::Linear => 0,
                Interpolation::Step => 1,
                Interpolation::Exponential => 2,
            },
            route
                .points()
                .iter()
                .map(|p| (p.input(), p.amount()))
                .collect(),
        );
        let scope = scope_name(source.scope());
        match binding {
            Binding::Event(binding) => {
                prepared.scopes.insert(scope.to_owned());
                prepared.event_bindings.insert(
                    prepared.controls.len(),
                    match binding.kind() {
                        EventKind::Key => "key".to_owned(),
                        EventKind::Velocity => "velocity".to_owned(),
                        EventKind::NoteVelocity if sampler_settings => "note_velocity".to_owned(),
                        EventKind::NoteVelocity => {
                            return Err(invalid("Note velocity bindings require a sampler"));
                        }
                    },
                );
                prepared.controls.push([
                    source.minimum(),
                    3.0,
                    parameter as f64,
                    operation as f64,
                    source.minimum(),
                    source.maximum(),
                ]);
                prepared.smoothing.push((0, 1));
                prepared.control_scopes.push("voice".to_owned());
                prepared.source_controls.push(String::new());
                prepared.push_map(0, mapping);
            }
            Binding::Control(binding) => {
                let control = &declarations.controls[binding.control()];
                let callback = binding.callback();
                if callback.is_none()
                    && (source.minimum()
                        > if control.polarity() == Polarity::Bipolar {
                            -1.0
                        } else {
                            0.0
                        }
                        || source.maximum() < 1.0)
                {
                    return Err(invalid(
                        "Persistent synth source must cover its control declaration",
                    ));
                }
                let key_pressure_group = callback.and_then(|r| r.key_pressure_group());
                // The live sampler resolves the requesting key before rendering.
                // Every voice in the part then reads the same callback lane.
                let scope_index = match source.scope() {
                    SourceScope::Instrument => 0,
                    SourceScope::Part => 1,
                    SourceScope::Trigger if key_pressure_group.is_some() => 1,
                    SourceScope::Trigger => 2,
                    SourceScope::Voice => return Err(invalid("Control cannot have voice scope")),
                };
                let smoothing = if let Some(response) = callback {
                    if control.polarity() != Polarity::Unipolar || !matches!(scope_index, 1 | 2) {
                        return Err(invalid(
                            "Callback depth requires a unipolar part or key control",
                        ));
                    }
                    let duration = binding.smoothing();
                    prepared.callback_controls.push((
                        prepared.controls.len(),
                        binding.control().as_str().to_owned(),
                        response.points().to_vec(),
                        response.step() as f32,
                        (duration.numerator() as f64 / duration.denominator() as f64) as f32,
                        response.initial().map(|value| value as f32),
                        key_pressure_group.map(|_| binding.name().as_str().to_owned()),
                    ));
                    (0, 1)
                } else {
                    let duration = exact(binding.smoothing())?
                        .checked_mul(rate)
                        .map_err(core_error)?;
                    (duration.numerator() as u64, duration.denominator() as u64)
                };
                prepared
                    .control_sources
                    .insert(binding.control(), prepared.controls.len());
                prepared.controls.push([
                    control.default_value(),
                    scope_index as f64,
                    parameter as f64,
                    operation as f64,
                    if callback.is_some() {
                        0.0
                    } else {
                        source.minimum()
                    },
                    if callback.is_some() {
                        1.0
                    } else {
                        source.maximum()
                    },
                ]);
                prepared.smoothing.push(smoothing);
                let context_scope = if key_pressure_group.is_some() {
                    "part"
                } else {
                    scope
                };
                prepared.scopes.insert(context_scope.to_owned());
                prepared.control_scopes.push(context_scope.to_owned());
                prepared
                    .source_controls
                    .push(binding.control().as_str().to_owned());
                prepared.push_map(0, mapping);
            }
            Binding::Generator(binding) => {
                prepared.scopes.insert(scope.to_owned());
                if let Some(kind) = prepared.generator(
                    &declarations,
                    &documents,
                    binding,
                    Some(parameter),
                    operation,
                    true,
                )? {
                    if let Some(&parameter) = route_depths.get(route.name().as_str()) {
                        prepared
                            .route_depths
                            .push((kind, prepared.maps[kind].len(), parameter));
                    }
                    prepared.push_map(kind, mapping);
                } else {
                    // Patch outputs are mapped separately, in the same route order.
                    if let Some(&parameter) = route_depths.get(route.name().as_str()) {
                        prepared.route_depths.push((4, patch_routes, parameter));
                    }
                    prepared.route_order.push((4, patch_routes));
                    patch_routes += 1;
                }
            }
            Binding::Follower(_) => {
                return Err(invalid("Persistent runtime has an unsupported binding"));
            }
        }
    }
    for binding in &declarations.bindings {
        if !events.contains(binding.name()) || routed.contains(binding.name()) {
            continue;
        }
        let Binding::Generator(binding) = binding else {
            return Err(invalid("Event source requires a generator binding"));
        };
        prepared.generator(&declarations, &documents, binding, None, 1, false)?;
    }
    for (order, connection) in declarations.connections.iter().enumerate() {
        let Binding::Generator(source) = bindings[connection.source()] else {
            continue;
        };
        if !matches!(
            declarations.generators[source.reference()].body(),
            Body::Stages(_)
        ) {
            continue;
        }
        let Binding::Generator(destination) = bindings[connection.destination()] else {
            return Err(invalid("Stage event destination requires a generator"));
        };
        let source = prepared
            .stage_bindings
            .get(connection.source())
            .copied()
            .ok_or_else(|| invalid("Missing event source stage slot"))?;
        let target = prepared
            .stage_bindings
            .get(connection.destination())
            .copied()
            .ok_or_else(|| invalid("Missing event destination stage slot"))?;
        let delay = exact(connection.delay())?
            .checked_mul(rate)
            .map_err(core_error)?;
        prepared.connections.push((
            source,
            connection.port().to_owned(),
            target,
            connection.cue().as_str().to_owned(),
            usize::try_from(connection.every()).map_err(invalid)?,
            usize::try_from(connection.offset()).map_err(invalid)?,
            (connection.probability() * (1_u64 << 53) as f64) as u64,
            envelfo_stream_key(
                0,
                &format!("{}:cue-{order}", destination.reference().as_str()),
            ),
            (delay.numerator(), delay.denominator()),
        ));
    }
    for (mappings, count) in prepared.maps.iter_mut().zip([
        prepared.controls.len(),
        prepared.lfos.len(),
        prepared.envelopes.len(),
        prepared.stages.len(),
    ]) {
        mappings.resize_with(count, || (0, vec![(0.0, 1.0)]));
    }
    prepared.into_python(
        py,
        values,
        filters,
        PatchDeclarations {
            context: declarations,
            targets: indices,
            maximum: max_records,
        },
    )
}

// Enge assigns runtime slots and response codes.
fn prepare_filters(
    sound: &SoundSettings,
    sample_rate: f64,
    targets: &mut Vec<TargetInput>,
) -> PyResult<Array2<f64>> {
    let filters = sound.processing().filters();
    let mut rows = Vec::new();
    for filter in filters {
        let (minimum, maximum) = filter.cutoff_bounds(sample_rate).map_err(invalid)?;
        let cutoff = targets.len();
        let q = cutoff + 1;
        let name = format!("filter-{}", filter.name().as_str());
        targets.push((
            name.clone(),
            "cutoff_hz".into(),
            cutoff,
            None,
            minimum,
            maximum,
        ));
        targets.push((name, "q".into(), q, None, f64::MIN_POSITIVE, 1e300));
        let response = f64::from(crate::filters::response_code(filter.response()));
        let boundary = match filter.boundary() {
            FilterBoundary::Error => 0.0,
            FilterBoundary::Clamp => 1.0,
        };
        rows.extend([
            response,
            f64::from(filter.stages()),
            boundary,
            minimum,
            maximum,
            cutoff as f64,
            q as f64,
        ]);
    }
    Array2::from_shape_vec((filters.len(), 7), rows).map_err(invalid)
}

#[derive(Default)]
struct SourceMap {
    order: Vec<String>,
    indices: BTreeMap<String, Vec<usize>>,
}
impl SourceMap {
    fn insert(&mut self, name: &Identifier, index: usize) {
        let name = name.as_str();
        if !self.indices.contains_key(name) {
            self.order.push(name.to_owned());
        }
        self.indices.entry(name.to_owned()).or_default().push(index);
    }
    fn into_owner_slots<'py>(
        self,
        py: Python<'py>,
        owners: &mut [usize],
    ) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new(py);
        for name in self.order {
            let (&owner, routes) = self.indices[&name]
                .split_first()
                .expect("source map contains a route");
            for &route in routes {
                owners[route] = owner;
            }
            result.set_item(name, owner)?;
        }
        Ok(result)
    }
    fn into_python(self, py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
        let result = PyDict::new(py);
        for name in self.order {
            result.set_item(&name, &self.indices[&name])?;
        }
        Ok(result)
    }
}

struct Prepared {
    controls: Vec<[f64; 6]>,
    smoothing: Vec<(u64, u64)>,
    control_sources: SourceMap,
    control_scopes: Vec<String>,
    source_controls: Vec<String>,
    callback_controls: Vec<CallbackControlInput>,
    lfos: Vec<[f64; 4]>,
    lfo_documents: Vec<Identifier>,
    lfo_sources: SourceMap,
    voice_lfo_sources: SourceMap,
    route_depths: Vec<(usize, usize, usize)>,
    envelopes: Vec<Identifier>,
    envelope_parameters: Vec<super::EnvelopeRoute>,
    named_sources: SourceMap,
    scopes: BTreeSet<String>,
    stages: Vec<(Identifier, Option<usize>, usize)>,
    stage_sources: SourceMap,
    stage_bindings: BTreeMap<Identifier, usize>,
    connections: Vec<StageConnection>,
    maps: RouteMaps,
    route_order: Vec<(usize, usize)>,
    event_bindings: BTreeMap<usize, String>,
    generator_sizes: BTreeMap<Identifier, (usize, usize)>,
    records: usize,
    characters: usize,
    limits: PreparationLimits,
}
impl Prepared {
    fn new(records: usize, limits: PreparationLimits) -> Self {
        Self {
            controls: Vec::new(),
            smoothing: Vec::new(),
            control_sources: SourceMap::default(),
            control_scopes: Vec::new(),
            source_controls: Vec::new(),
            callback_controls: Vec::new(),
            lfos: Vec::new(),
            lfo_documents: Vec::new(),
            lfo_sources: SourceMap::default(),
            voice_lfo_sources: SourceMap::default(),
            route_depths: Vec::new(),
            envelopes: Vec::new(),
            envelope_parameters: Vec::new(),
            named_sources: SourceMap::default(),
            scopes: BTreeSet::new(),
            stages: Vec::new(),
            stage_sources: SourceMap::default(),
            stage_bindings: BTreeMap::new(),
            connections: Vec::new(),
            maps: vec![Vec::new(); 4],
            route_order: Vec::new(),
            event_bindings: BTreeMap::new(),
            generator_sizes: BTreeMap::new(),
            records,
            characters: 0,
            limits,
        }
    }

    fn push_map(&mut self, kind: usize, mapping: (usize, Vec<(f64, f64)>)) {
        self.route_order.push((kind, self.maps[kind].len()));
        self.maps[kind].push(mapping);
    }

    fn generator(
        &mut self,
        context: &Context,
        documents: &BTreeMap<&str, &str>,
        binding: &GeneratorBinding,
        parameter: Option<usize>,
        operation: usize,
        routed: bool,
    ) -> PyResult<Option<usize>> {
        let generator = &context.generators[binding.reference()];
        if matches!(generator.body(), Body::Patch(_)) {
            return Ok(None);
        }
        let (records, characters) = match self.generator_sizes.entry(binding.reference().clone()) {
            std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
            std::collections::btree_map::Entry::Vacant(entry) => *entry.insert((
                envelfo::preparation_records(
                    &serde_json::to_value(generator).map_err(invalid)?,
                    self.limits,
                )
                .map_err(invalid)?,
                match documents.get(binding.reference().as_str()) {
                    Some(text) => text.chars().count(),
                    None => codec::generator_text(generator, Format::Json)
                        .map_err(invalid)?
                        .chars()
                        .count(),
                },
            )),
        };
        self.records = self
            .records
            .checked_add(1 + records)
            .ok_or_else(|| invalid("Preparation size overflow"))?;
        self.limits.check_records(self.records).map_err(invalid)?;
        self.characters = self
            .characters
            .checked_add(characters)
            .ok_or_else(|| invalid("Preparation text overflow"))?;
        if self.characters > codec::MAX_SCORE_CHARACTERS {
            return Err(invalid(
                "Prepared generators exceed document character limit",
            ));
        }
        let index = parameter.unwrap_or(0);
        let scope = generator.settings().scope();
        match generator.body() {
            Body::Lfo(body) => {
                if !routed {
                    self.scopes.insert(generator_scope(scope).to_owned());
                }
                if scope == Scope::Voice {
                    self.voice_lfo_sources
                        .insert(binding.reference(), self.lfos.len());
                } else if scope == Scope::Instrument || !routed {
                    self.lfo_sources
                        .insert(binding.reference(), self.lfos.len());
                }
                self.lfos.push([
                    index as f64,
                    operation as f64,
                    if routed { body.center() } else { 1.0 },
                    if routed { body.depth() } else { 0.0 },
                ]);
                self.lfo_documents.push(binding.reference().clone());
                Ok(Some(1))
            }
            Body::Envelope(body) => {
                if scope != Scope::Voice || !matches!(body.initial(), Initial::Number(_)) {
                    return Err(invalid(
                        "Persistent named envelopes require numeric initial and voice scope",
                    ));
                }
                self.named_sources
                    .insert(binding.reference(), self.envelopes.len());
                self.envelopes.push(binding.reference().clone());
                self.envelope_parameters.push((
                    index,
                    operation,
                    binding.release_timing() == ReleaseTiming::Voice,
                    None,
                ));
                Ok(Some(2))
            }
            Body::SampleHold(_) => {
                self.named_sources
                    .insert(binding.reference(), self.envelopes.len());
                self.envelopes.push(binding.reference().clone());
                let identity = format!("{}:sample-hold", binding.reference().as_str());
                self.envelope_parameters.push((
                    index,
                    operation,
                    false,
                    Some(envelfo_stream_key(0, &identity)),
                ));
                Ok(Some(2))
            }
            Body::Stages(_) => {
                if !routed {
                    self.scopes.insert(generator_scope(scope).to_owned());
                }
                self.stage_bindings
                    .entry(binding.name().clone())
                    .or_insert(self.stages.len());
                self.stage_sources
                    .insert(binding.reference(), self.stages.len());
                self.stages.push((
                    binding.reference().clone(),
                    parameter,
                    if routed { operation } else { 0 },
                ));
                Ok(Some(3))
            }
            Body::Patch(_) | Body::Reference(_) => Err(invalid("Unresolved generator body")),
        }
    }

    fn into_python(
        self,
        py: Python<'_>,
        values: Vec<f64>,
        filters: Array2<f64>,
        patches: PatchDeclarations,
    ) -> PyResult<Py<PyTuple>> {
        let mut lfo_owners: Vec<_> = (0..self.lfos.len()).collect();
        let mut envelope_owners: Vec<_> = (0..self.envelopes.len()).collect();
        let mut stage_owners: Vec<_> = (0..self.stages.len()).collect();
        let generators = self
            .generator_sizes
            .into_iter()
            .map(|(name, (records, characters))| {
                let definition = Py::new(
                    py,
                    ValidatedGenerator {
                        generator: patches.context.generators[&name].clone(),
                        records,
                        characters,
                    },
                )?;
                Ok((name, definition))
            })
            .collect::<PyResult<BTreeMap<_, _>>>()?;
        let definition = |name: Identifier| generators[&name].clone_ref(py);

        let mut fields: Vec<Py<PyAny>> = Vec::with_capacity(25);
        macro_rules! field {
            ($value:expr) => {
                fields.push($value.into_pyobject(py)?.into_any().unbind());
            };
        }
        field!(
            Array2::from_shape_vec(
                (self.controls.len(), 6),
                self.controls.into_iter().flatten().collect()
            )
            .map_err(invalid)?
            .into_pyarray(py)
        );
        field!(self.smoothing);
        field!(values);
        field!(self.control_sources.into_python(py)?);
        field!(self.control_scopes);
        field!(self.source_controls);
        field!(
            Array2::from_shape_vec(
                (self.lfos.len(), 4),
                self.lfos.into_iter().flatten().collect()
            )
            .map_err(invalid)?
            .into_pyarray(py)
        );
        field!(
            self.lfo_documents
                .into_iter()
                .map(definition)
                .collect::<Vec<_>>()
        );
        field!(self.lfo_sources.into_owner_slots(py, &mut lfo_owners)?);
        field!(
            self.voice_lfo_sources
                .into_owner_slots(py, &mut lfo_owners)?
        );
        field!(
            self.envelopes
                .into_iter()
                .map(definition)
                .collect::<Vec<_>>()
        );
        field!(self.envelope_parameters);
        field!(
            self.named_sources
                .into_owner_slots(py, &mut envelope_owners)?
        );
        field!(PySet::new(py, self.scopes)?);
        field!(filters.into_pyarray(py));
        field!(
            self.stages
                .into_iter()
                .map(|(name, parameter, operation)| (definition(name), parameter, operation))
                .collect::<Vec<_>>()
        );
        field!(self.stage_sources.into_owner_slots(py, &mut stage_owners)?);
        field!(self.connections);
        field!(self.maps);
        field!(self.event_bindings);
        field!(Py::new(py, patches)?);
        field!((lfo_owners, envelope_owners, stage_owners));
        field!(self.route_depths);
        field!(self.route_order);
        field!(self.callback_controls);
        Ok(PyTuple::new(py, fields)?.unbind())
    }
}

fn scope_name(scope: SourceScope) -> &'static str {
    match scope {
        SourceScope::Voice => "voice",
        SourceScope::Instrument => "instrument",
        SourceScope::Part => "part",
        SourceScope::Trigger => "trigger",
    }
}
fn generator_scope(scope: Scope) -> &'static str {
    match scope {
        Scope::Voice => "voice",
        Scope::Instrument => "instrument",
        Scope::Part => "part",
    }
}
