//! Aligned route contributions resolved in audio/control dependency order.

use crate::error::{NativeError, NativeResult};
use crate::runtime::route_map;
use numpy::ndarray::{Array2, ArrayView2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use ufor::modulation::{
    Operation,
    math::{Accumulation, Mapping, weighted_amount},
};

pub(crate) type Definitions = (
    Vec<(usize, usize, f64, f64)>,
    Vec<(usize, i64, u8, usize, Vec<(f64, f64)>, f64, f64, String)>,
);

#[derive(Clone)]
pub(super) struct Delay {
    pub(super) history: Vec<f64>,
    pub(super) write: usize,
    pub(super) remaining: usize,
}

impl Delay {
    fn new(frames: usize, value: f64) -> Option<Self> {
        (frames > 0).then(|| Self {
            history: vec![value; frames],
            write: 0,
            remaining: frames,
        })
    }

    fn advance(&mut self, value: f64) -> f64 {
        let old = self.history[self.write];
        self.history[self.write] = value;
        self.write = (self.write + 1) % self.history.len();
        old
    }
}

#[derive(Clone)]
pub(super) struct Target {
    pub(super) node: usize,
    pub(super) parameter: usize,
    minimum: f64,
    maximum: f64,
    pub(super) base: Option<Delay>,
}

#[derive(Clone)]
pub(super) struct Route {
    pub(super) target: usize,
    source: Option<usize>,
    multiply: bool,
    mapping: Mapping,
    minimum: f64,
    maximum: f64,
    pub(super) name: String,
    pub(super) delay: Option<Delay>,
}

#[derive(Clone)]
pub(crate) struct Controls {
    pub(crate) definitions: Definitions,
    pub(super) targets: Vec<Target>,
    pub(super) routes: Vec<Route>,
    pub(super) signals: Vec<f64>,
    partials: Vec<f64>,
}

impl Controls {
    pub(super) fn new(
        definitions: Definitions,
        kinds: &[u8],
        latencies: &[usize],
        inputs: usize,
        parameters: ArrayView2<'_, f64>,
    ) -> PyResult<Self> {
        let mut targets = Vec::new();
        for (node, parameter, minimum, maximum) in &definitions.0 {
            if *node >= kinds.len()
                || kinds.get(*node).is_some_and(|k| *k == 19)
                || kinds.get(*node) == Some(&45)
                || (kinds.get(*node) == Some(&4) && *parameter > 4)
                || (kinds.get(*node) == Some(&14) && !matches!(*parameter, 0 | 3))
                || (kinds.get(*node) == Some(&20) && *parameter > 3)
                || (kinds.get(*node) == Some(&21) && *parameter > 4)
                || (kinds.get(*node) == Some(&22) && *parameter > 3)
                || (kinds.get(*node) == Some(&23) && *parameter > 3)
                || (kinds.get(*node) == Some(&24) && !(7..25).contains(parameter))
                || (kinds.get(*node) == Some(&25) && *parameter > 9)
                || (matches!(kinds.get(*node), Some(40 | 41 | 43 | 44)) && *parameter != 1)
                || (kinds.get(*node) == Some(&42) && *parameter > 1)
                || (kinds.get(*node) == Some(&39) && !matches!(*parameter, 0 | 1 | 3))
                || (kinds.get(*node) == Some(&27)
                    && (*parameter > 2 || (*parameter == 0 && parameters[[*node, 3]] != 1.0)))
                || *parameter >= parameters.ncols()
                || !minimum.is_finite()
                || !maximum.is_finite()
                || minimum > maximum
                || targets
                    .iter()
                    .any(|t: &Target| t.node == *node && t.parameter == *parameter)
            {
                return Err(PyValueError::new_err("Invalid effect control target"));
            }
            let arrival = latencies[inputs + node]
                - super::intrinsic_latency(kinds[*node], parameters.row(*node));
            targets.push(Target {
                node: *node,
                parameter: *parameter,
                minimum: *minimum,
                maximum: *maximum,
                base: Delay::new(arrival, parameters[[*node, *parameter]]),
            });
        }
        let mut routes = Vec::new();
        for (target, source, operation, interpolation, points, minimum, maximum, name) in
            &definitions.1
        {
            let Some(destination) = targets.get(*target) else {
                return Err(PyValueError::new_err("Unknown effect control target"));
            };
            if *source < -1
                || *operation > 1
                || !minimum.is_finite()
                || !maximum.is_finite()
                || minimum > maximum
                || name.is_empty()
                || routes.iter().any(|r: &Route| r.name == *name)
                || (*source >= 0
                    && (*source as usize >= destination.node
                        || !matches!(kinds[*source as usize], 14 | 45)))
            {
                return Err(PyValueError::new_err("Invalid effect control route"));
            }
            let origin = (*source >= 0).then_some(*source as usize);
            let arrival = latencies[inputs + destination.node]
                - super::intrinsic_latency(
                    kinds[destination.node],
                    parameters.row(destination.node),
                );
            let frames = arrival - origin.map_or(0, |s| latencies[inputs + s]);
            routes.push(Route {
                target: *target,
                source: origin,
                multiply: *operation == 1,
                mapping: route_map(*interpolation, points.clone())?,
                minimum: *minimum,
                maximum: *maximum,
                name: name.clone(),
                delay: Delay::new(frames, f64::from(*operation)),
            });
        }
        let capacity = routes.len();
        Ok(Self {
            definitions,
            targets,
            routes,
            signals: vec![0.0; capacity],
            partials: vec![0.0; capacity],
        })
    }

    pub(super) fn resolve(
        &mut self,
        node: usize,
        resolved: &mut Array2<f64>,
        values: &Array2<f64>,
        ended: &[bool],
        inputs: usize,
    ) -> NativeResult<bool> {
        let mut all_ended = true;
        for (index, target) in self.targets.iter_mut().enumerate() {
            if target.node != node {
                continue;
            }
            let mut base = resolved[[node, target.parameter]];
            if let Some(delay) = &mut target.base {
                base = delay.advance(base);
            }
            let mut sum = Accumulation::new(&mut self.partials);
            for (route_index, route) in self.routes.iter_mut().enumerate() {
                if route.target != index {
                    continue;
                }
                let mut route_ended = true;
                let operation = if route.multiply {
                    Operation::Multiply
                } else {
                    Operation::Add
                };
                let mut amount = if let Some(source) = route.source {
                    let value = values[[inputs + source, 0]];
                    if value < route.minimum || value > route.maximum || !value.is_finite() {
                        return Err(NativeError::Message(
                            "Follower source value is outside its domain",
                        ));
                    }
                    route_ended = ended[inputs + source];
                    weighted_amount(operation, route.mapping.value(value)?, 1.0)?
                } else {
                    self.signals[route_index]
                };
                if let Some(delay) = &mut route.delay {
                    amount = delay.advance(amount);
                    if route.source.is_some() {
                        let aligned = route_ended && delay.remaining == 0;
                        delay.remaining = if route_ended {
                            delay.remaining.saturating_sub(1)
                        } else {
                            delay.history.len()
                        };
                        route_ended = aligned;
                    }
                }
                all_ended &= route_ended;
                sum.push(operation, amount)?;
            }
            let value = sum.finish(base)?;
            if value < target.minimum || value > target.maximum {
                return Err(NativeError::Message(
                    "Modulated effect parameter is outside its domain",
                ));
            }
            resolved[[node, target.parameter]] = value;
        }
        Ok(all_ended)
    }
}
