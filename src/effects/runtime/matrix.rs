//! Stateless routing with one compensated partial per authored input channel.

use crate::error::{NativeError, NativeResult};
use numpy::ndarray::{Array2, ArrayView1};
use ufor::effects::mix::{MixError, weighted_sum};

#[derive(Clone)]
pub(super) struct RoutingMatrix {
    coefficients: Array2<f64>,
    partials: Vec<f64>,
}

impl RoutingMatrix {
    pub(super) fn same_coefficients(&self, other: &Self) -> bool {
        self.coefficients == other.coefficients
    }

    pub(super) fn new(coefficients: Array2<f64>) -> Self {
        Self {
            partials: vec![0.0; coefficients.ncols()],
            coefficients,
        }
    }

    pub(super) fn matches_parameters(&self, parameters: ArrayView1<'_, f64>) -> bool {
        parameters.len() >= self.coefficients.len() + 3
            && parameters[1] == 1.0
            && parameters[2] == 1.0
            && self
                .coefficients
                .iter()
                .zip(parameters.iter().skip(3))
                .all(|(a, b)| a == b)
    }

    pub(super) fn process(
        &mut self,
        input: ArrayView1<'_, f64>,
        output: &mut [f64],
    ) -> NativeResult<()> {
        for (row, target) in self.coefficients.rows().into_iter().zip(output) {
            *target = weighted_sum(
                row.iter().copied().zip(input.iter().copied()),
                &mut self.partials,
            )
            .map_err(|error| {
                NativeError::Message(match error {
                    MixError::Product => "Non-finite routing matrix product",
                    MixError::Sum(_) => "Non-finite routing matrix sum",
                })
            })?;
        }
        Ok(())
    }
}
