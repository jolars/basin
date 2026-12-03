use std::cell::Cell;

use basin::{CostFunction, DenseMatrix};
use numpy::{
    PyArray1, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods,
    PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyTuple};

pub(crate) struct Function {
    callable: Py<PyAny>,
    args: Py<PyTuple>,
    calls: Cell<u64>,
}

impl Function {
    pub(crate) fn new(callable: Py<PyAny>, args: Py<PyTuple>) -> Self {
        Self {
            callable,
            args,
            calls: Cell::new(0),
        }
    }

    pub(crate) fn calls(&self) -> u64 {
        self.calls.get()
    }

    fn call<'py>(
        &self,
        point: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = point.py();
        py.check_signals()?;
        let args = self.args.bind(py);
        let callable = self.callable.bind(py);
        self.calls.set(self.calls.get() + 1);
        if args.is_empty() {
            callable.call1((point,))
        } else {
            let mut arguments = Vec::with_capacity(args.len() + 1);
            arguments.push(point);
            arguments.extend(args.iter());
            callable.call1(PyTuple::new(py, arguments)?)
        }
    }

    pub(crate) fn scalar(&self, x: f64) -> PyResult<f64> {
        Python::attach(|py| {
            scalar_value(self.call(PyFloat::new(py, x).into_any())?)
        })
    }

    pub(crate) fn vector(&self, x: &[f64], name: &str) -> PyResult<Vec<f64>> {
        Python::attach(|py| {
            let result = self.call(PyArray1::from_slice(py, x).into_any())?;
            let array = real_array(&result, name)?;
            if array.ndim() != 1 {
                return Err(PyValueError::new_err(format!(
                    "{name} must return a one-dimensional array"
                )));
            }
            if array.is_empty() {
                return Ok(Vec::new());
            }
            Ok(array.as_array().iter().copied().collect())
        })
    }

    pub(crate) fn jacobian(
        &self,
        x: &[f64],
        rows: usize,
    ) -> PyResult<DenseMatrix> {
        Python::attach(|py| {
            let result = self.call(PyArray1::from_slice(py, x).into_any())?;
            let array = real_array(&result, "jac")?;
            if array.shape() != [rows, x.len()] {
                return Err(PyValueError::new_err(format!(
                    "jac must return an array with shape ({rows}, {})",
                    x.len()
                )));
            }
            let values: Vec<_> = array.as_array().iter().copied().collect();
            Ok(DenseMatrix::from_row_slice(rows, x.len(), &values))
        })
    }
}

impl CostFunction for Function {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = PyErr;

    fn cost(&self, x: &Vec<f64>) -> PyResult<f64> {
        Python::attach(|py| {
            scalar_value(self.call(PyArray1::from_slice(py, x).into_any())?)
        })
    }
}

fn scalar_value(value: Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(value) = value.cast::<PyFloat>() {
        return Ok(value.value());
    }
    let array = real_array(&value, "fun")?;
    if array.ndim() != 0 {
        return Err(PyValueError::new_err("fun must return a scalar"));
    }
    Ok(array.as_array()[[]])
}

fn real_array<'py>(
    value: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<PyReadonlyArrayDyn<'py, f64>> {
    let py = value.py();
    let array = if let Ok(array) = value.cast::<PyUntypedArray>() {
        array.clone()
    } else {
        py.import("numpy")?
            .call_method1("asarray", (value,))?
            .cast_into()?
    };
    if array.dtype().kind() == b'c' {
        return Err(PyTypeError::new_err(format!(
            "{name} must return real values"
        )));
    }
    if array.is_aligned() {
        if let Ok(array) = array.cast::<PyArrayDyn<f64>>() {
            return Ok(array.try_readonly()?);
        }
    }
    // Rust array views require aligned elements, including when a callback
    // returns a view into an unaligned buffer.
    let array = py
        .import("numpy")?
        .call_method1("require", (array, "float64", ("A",)))?
        .cast_into::<PyArrayDyn<f64>>()?;
    if !array.is_aligned() {
        return Err(PyValueError::new_err(format!(
            "{name} returned an unaligned array"
        )));
    }
    Ok(array.try_readonly()?)
}
