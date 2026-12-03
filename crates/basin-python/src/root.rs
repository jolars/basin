use basin::{BrentRoot, BrentRootError};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::callback::Function;

type RootSolution = (f64, f64, (f64, f64), bool, u64, u64);

#[pyfunction]
#[pyo3(signature = (fun, args, bracket, xtol, rtol, maxiter))]
pub(crate) fn root_scalar(
    py: Python<'_>,
    fun: Py<PyAny>,
    args: Py<PyTuple>,
    bracket: (f64, f64),
    xtol: Option<f64>,
    rtol: Option<f64>,
    maxiter: Option<u64>,
) -> PyResult<RootSolution> {
    let (lower, upper) = bracket;
    let mut solver = BrentRoot::new(lower, upper);
    if let Some(xtol) = xtol {
        if !xtol.is_finite() || xtol <= 0.0 {
            return Err(PyValueError::new_err(
                "xtol must be finite and positive",
            ));
        }
        solver = solver.with_absolute_position_tolerance(xtol);
    }
    if let Some(rtol) = rtol {
        if !rtol.is_finite() || rtol < 4.0 * f64::EPSILON {
            return Err(PyValueError::new_err(
                "rtol must be finite and at least four times machine epsilon",
            ));
        }
        solver = solver.with_relative_position_tolerance(rtol);
    }
    if let Some(maxiter) = maxiter {
        solver = solver.with_max_iter(maxiter);
    }

    py.detach(move || {
        let function = Function::new(fun, args);
        let result =
            solver.solve(|x| function.scalar(x)).map_err(
                |error| match error {
                    BrentRootError::Evaluation(error) => error,
                    _ => PyValueError::new_err(error.to_string()),
                },
            )?;
        Ok((
            result.root(),
            result.value(),
            result.bracket(),
            result.converged(),
            result.iterations(),
            result.function_evals(),
        ))
    })
}
