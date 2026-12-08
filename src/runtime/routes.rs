//! Ordered native modulation routes. Only preparation allocates.

use super::{controls::ControlBank, generators::GeneratorBank};
use crate::error::{NativeError, NativeResult};
use pyo3::{PyResult, exceptions::PyValueError};
use std::collections::{BTreeMap, BTreeSet};
use ufor::modulation::{
    Operation,
    math::{Accumulation, Mapping, weighted_amount},
};

#[derive(Clone, Default, PartialEq)]
pub(crate) struct RoutePlan(Vec<Vec<Route>>);

#[derive(Clone, Copy, PartialEq)]
struct Route {
    position: (usize, usize),
    operation: Operation,
    depth_parameter: Option<usize>,
}

impl RoutePlan {
    pub(crate) fn has_generators(&self, parameter: usize) -> bool {
        self.0[parameter].iter().any(|route| route.position.0 != 0)
    }

    pub(crate) fn prepare(
        parameters: usize,
        order: Option<&[(usize, usize)]>,
        maps: &[Vec<Mapping>],
        controls: &ControlBank,
        generators: Option<&GeneratorBank>,
    ) -> PyResult<Self> {
        let invalid = || PyValueError::new_err("Invalid modulation route order");
        let mut routes = vec![Vec::new(); parameters];
        let default_order;
        let positions = if let Some(order) = order {
            order
        } else {
            default_order = maps
                .iter()
                .enumerate()
                .flat_map(|(kind, maps)| (0..maps.len()).map(move |index| (kind, index)))
                .collect::<Vec<_>>();
            &default_order
        };
        let mut seen = BTreeSet::new();
        for &(kind, index) in positions {
            let position = (kind, index);
            if !seen.insert(position) || maps.get(kind).and_then(|m| m.get(index)).is_none() {
                return Err(invalid());
            }
            let target = if kind == 0 {
                controls
                    .control_definitions
                    .get(index)
                    .map(|route| (route.parameter, route.operation))
            } else {
                generators.and_then(|bank| bank.route_target(kind, index))
            };
            let Some((parameter, operation)) = target else {
                if order.is_none() && kind == 3 {
                    continue; // Unrouted stage used only for events.
                }
                return Err(invalid());
            };
            let operation = if operation == 0 {
                Operation::Add
            } else {
                Operation::Multiply
            };
            routes.get_mut(parameter).ok_or_else(invalid)?.push(Route {
                position,
                operation,
                depth_parameter: None,
            });
        }
        Ok(Self(routes))
    }

    pub(crate) fn set_depths(&mut self, depths: &[(usize, usize, usize)]) -> PyResult<()> {
        let invalid = || PyValueError::new_err("Invalid live sample route depth");
        let mut pending = BTreeMap::new();
        for &(kind, index, parameter) in depths {
            if kind == 0 || pending.insert((kind, index), parameter).is_some() {
                return Err(invalid());
            }
        }
        for route in self.0.iter_mut().flatten() {
            route.depth_parameter = pending.remove(&route.position);
        }
        if !pending.is_empty() {
            return Err(invalid());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate(
        &self,
        parameter: usize,
        base: f64,
        voice: usize,
        frame: usize,
        controls: &ControlBank,
        generators: Option<&GeneratorBank>,
        depth_values: &[f64],
        maps: &[Vec<Mapping>],
        partials: &mut [f64],
    ) -> NativeResult<f64> {
        let mut sum = Accumulation::new(partials);
        for route in self.0.get(parameter).into_iter().flatten() {
            let (kind, index) = route.position;
            let (signal, weight) = if kind == 0 {
                (controls.value(voice, index)?, 1.0)
            } else {
                generators
                    .ok_or(NativeError::Message("Missing modulation generators"))?
                    .route_signal(voice, route.position, frame, controls)?
            };
            let signal = route
                .depth_parameter
                .map_or(signal, |p| signal * depth_values[p]);
            let mapped = maps[kind][index].value(signal)?;
            sum.push(
                route.operation,
                weighted_amount(route.operation, mapped, weight)?,
            )?;
        }
        Ok(sum.finish(base)?)
    }
}
