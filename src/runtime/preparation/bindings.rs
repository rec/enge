//! Validate real shared declarations without claiming processor-target validity.

use super::invalid;
use pyo3::prelude::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use ufor::codec::{self, Format};
use ufor::envelfo::{self, Body, Generator, PreparationLimits};
use ufor::identifier::Identifier;
use ufor::modulation::{Modulation, Operation, Source};
use ufor::samples::controls::ControlDeclaration;
use ufor::samples::processing::{Binding, EnvelfoEventConnection};

pub(super) struct Context {
    pub(super) modulation: Modulation,
    pub(super) bindings: Vec<Binding>,
    pub(super) connections: Vec<EnvelfoEventConnection>,
    pub(super) generators: BTreeMap<Identifier, Generator>,
    pub(super) order: Vec<Identifier>,
    pub(super) controls: BTreeMap<Identifier, ControlDeclaration>,
    pub(super) records: usize,
}

impl Context {
    pub(super) fn parse(
        text: &str,
        documents: &[(String, String)],
        maximum: usize,
        effect: Option<&Modulation>,
        patch_binding_order: Option<&[String]>,
    ) -> PyResult<Self> {
        let limits = PreparationLimits::new(maximum).map_err(invalid)?;
        let characters = documents
            .iter()
            .try_fold(text.chars().count(), |n, (_, t)| {
                n.checked_add(t.chars().count())
                    .ok_or_else(|| invalid("Preparation text overflow"))
            })?;
        if characters > codec::MAX_SCORE_CHARACTERS {
            return Err(invalid("Preparation exceeds document character limit"));
        }
        let mut document = codec::parse_value(text, Format::Json).map_err(invalid)?;
        if let Some(effect) = effect {
            project_effect_routes(&mut document, effect)?;
        }
        let mut records = envelfo::preparation_records(&document, limits).map_err(invalid)?;
        let Value::Object(mut fields) = document else {
            return Err(invalid("Binding declarations require an object"));
        };
        let modulation = Modulation::decode(
            fields
                .remove("modulation")
                .ok_or_else(|| invalid("Missing modulation declarations"))?,
            maximum,
        )
        .map_err(invalid)?;
        let bindings: Vec<Binding> = serde_json::from_value(
            fields
                .remove("bindings")
                .ok_or_else(|| invalid("Missing binding declarations"))?,
        )
        .map_err(invalid)?;
        let controls: BTreeMap<Identifier, ControlDeclaration> = serde_json::from_value(
            fields
                .remove("controls")
                .ok_or_else(|| invalid("Missing control declarations"))?,
        )
        .map_err(invalid)?;
        let connections: Vec<EnvelfoEventConnection> = serde_json::from_value(
            fields
                .remove("event_connections")
                .ok_or_else(|| invalid("Missing event connections"))?,
        )
        .map_err(invalid)?;
        if !fields.is_empty() {
            return Err(invalid("Unknown binding declaration field"));
        }
        let mut generators = BTreeMap::new();
        let mut order = Vec::with_capacity(documents.len());
        for (name, text) in documents {
            let name = Identifier::new(name.clone()).map_err(invalid)?;
            let remaining = maximum
                .checked_sub(records)
                .ok_or_else(|| invalid("Preparation exceeds record limit"))?;
            let generator = codec::parse_generator(
                text,
                Format::Json,
                PreparationLimits::new(remaining).map_err(invalid)?,
            )
            .map_err(invalid)?;
            records += envelfo::preparation_records(
                &serde_json::to_value(&generator).map_err(invalid)?,
                limits,
            )
            .map_err(invalid)?;
            if matches!(generator.body(), Body::Reference(_)) {
                return Err(invalid(
                    "Generator references must be materialized before preparation",
                ));
            }
            order.push(name.clone());
            if generators.insert(name, generator).is_some() {
                return Err(invalid("Duplicate generator declaration"));
            }
        }
        let mut context = Self {
            modulation,
            bindings,
            connections,
            generators,
            order,
            controls,
            records,
        };
        context.validate(limits)?;
        if let Some(binding_order) = patch_binding_order {
            super::patch_expansion::expand(&mut context, binding_order, maximum)?;
            context.validate(limits)?;
        }
        Ok(context)
    }

    fn validate(&self, limits: PreparationLimits) -> PyResult<()> {
        let checks = ufor::samples::bindings::validate_generator_bindings(
            &self.modulation,
            &self.bindings,
            &self.controls,
            &self.generators,
            &self.connections,
            limits,
        )
        .map_err(invalid)?;
        if !checks.unresolved_bindings().is_empty() || !checks.unresolved_connections().is_empty() {
            return Err(invalid(
                "Unresolved generator, follower or event requirements",
            ));
        }
        Ok(())
    }
}

fn project_effect_routes(context: &mut Value, effect: &Modulation) -> PyResult<()> {
    let fields = context
        .as_object_mut()
        .ok_or_else(|| invalid("Binding declarations require an object"))?;
    let bindings: Vec<Binding> = serde_json::from_value(
        fields
            .get("bindings")
            .cloned()
            .ok_or_else(|| invalid("Missing binding declarations"))?,
    )
    .map_err(invalid)?;
    let names = bindings
        .iter()
        .filter_map(|binding| match binding {
            Binding::Generator(binding) => Some(binding.name()),
            _ => None,
        })
        .collect::<BTreeSet<_>>();
    let mut sources: Vec<Source> = serde_json::from_value(
        fields
            .get_mut("modulation")
            .and_then(|value| value.get_mut("sources"))
            .ok_or_else(|| invalid("Missing effect generator sources"))?
            .take(),
    )
    .map_err(invalid)?;
    sources.retain(|source| names.contains(source.name()));
    let mut routes = effect
        .routes()
        .iter()
        .filter(|route| names.contains(route.source()))
        .collect::<Vec<_>>();
    routes.sort_by_key(|route| (route.source(), route.name()));
    let mut parameters = Vec::with_capacity(routes.len());
    let mut projected = Vec::with_capacity(routes.len());
    for route in routes {
        let target = json!({"name": route.name(), "parameter": "value"});
        parameters.push(json!({
            "target": target, "scope": "voice", "unit": "ratio",
            "default": if route.operation() == Operation::Add { 0.0 } else { 1.0 },
            "minimum": -f64::MAX, "maximum": f64::MAX,
        }));
        projected.push(json!({
            "name": route.name(), "source": route.source(), "target": target,
            "operation": route.operation(), "unit": "ratio", "points": route.points(),
            "interpolation": route.interpolation(),
        }));
    }
    fields.insert(
        "modulation".to_owned(),
        json!({
            "sources": sources, "parameters": parameters, "routes": projected,
        }),
    );
    Ok(())
}
