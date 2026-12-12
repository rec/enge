//! Prepared action rows owned exclusively by the submitting and rendering runtime.
//! Each row is [frame offset, opcode, target, payload A, payload B, payload C].
//! The receiving instrument or effect determines the opcode and payload layout.

use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

pub(crate) const BATCH_ACTIONS: usize = 64;
const WIDTH: usize = 6;

pub(crate) fn scratch_length(shape: &[usize]) -> PyResult<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, &axis| n.checked_mul(axis))
        .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
        .ok_or_else(|| PyValueError::new_err("Scratch capacity overflow"))
}

fn scratch(shape: &[usize]) -> PyResult<Vec<f64>> {
    let count = scratch_length(shape)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| PyMemoryError::new_err("Cannot allocate callback scratch"))?;
    values.resize(count, 0.0);
    Ok(values)
}

pub(crate) fn zeros<S: numpy::ndarray::IntoDimension>(
    shape: S,
) -> PyResult<numpy::ndarray::Array<f64, S::Dim>> {
    use numpy::ndarray::Dimension;
    let shape = shape.into_dimension();
    let values = scratch(shape.slice())?;
    numpy::ndarray::Array::from_shape_vec(shape, values)
        .map_err(|_| PyValueError::new_err("Invalid scratch dimensions"))
}

pub(crate) struct ActionBuffer {
    rows: Vec<f64>,
    batches: usize,
    batch_capacity: usize,
    action_capacity: usize,
}

impl ActionBuffer {
    pub(crate) fn new(action_capacity: usize, batch_capacity: usize) -> PyResult<Self> {
        let mut rows = Vec::new();
        rows.try_reserve_exact(scratch_length(&[action_capacity, WIDTH])?)
            .map_err(|_| PyMemoryError::new_err("Cannot allocate action scratch"))?;
        Ok(Self {
            rows,
            batches: 0,
            batch_capacity,
            action_capacity,
        })
    }

    pub(crate) fn validate(
        &self,
        actions: &PyReadonlyArray2<'_, f64>,
        failed: bool,
        subject: &str,
    ) -> PyResult<()> {
        if failed {
            return Err(PyValueError::new_err(
                "Restore failed live runtime before submission",
            ));
        }
        if actions.shape()[1] != WIDTH
            || actions.shape()[0] == 0
            || actions.strides()[1] != size_of::<f64>() as isize
            || actions.as_array().iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err(format!(
                "Invalid live {subject} action batch"
            )));
        }
        if actions.shape()[0] > self.action_capacity - self.rows.len() / WIDTH {
            return Err(PyValueError::new_err(format!(
                "Live {subject} actions exceed callback capacity"
            )));
        }
        if actions.shape()[0].div_ceil(BATCH_ACTIONS) > self.batch_capacity - self.batches {
            return Err(PyValueError::new_err(format!(
                "Live {subject} action queue is full"
            )));
        }
        Ok(())
    }

    pub(crate) fn publish(&mut self, actions: &PyReadonlyArray2<'_, f64>) {
        self.rows.extend(actions.as_array().iter().copied());
        self.batches += actions.shape()[0].div_ceil(BATCH_ACTIONS);
    }

    pub(crate) fn load_offline(&mut self, actions: &PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        self.clear();
        self.rows
            .try_reserve_exact(actions.len())
            .map_err(|_| PyMemoryError::new_err("Cannot allocate offline action scratch"))?;
        self.publish(actions);
        Ok(())
    }

    pub(crate) fn rows(&self) -> &[f64] {
        &self.rows
    }

    pub(crate) fn clear(&mut self) {
        self.rows.clear();
        self.batches = 0;
    }
}
