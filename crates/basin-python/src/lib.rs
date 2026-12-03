use basin::{
    ConstraintError, ConstraintSolveError, NumericalFailure,
    OptimizationResult, Stall, State, Termination, TerminationCode,
};
use numpy::{PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

mod callback;
mod least_squares;
mod minimize;
mod root;

#[pymodule(gil_used = true)]
fn _basin(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(minimize::minimize, module)?)?;
    module.add_function(wrap_pyfunction!(
        least_squares::least_squares,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(root::root_scalar, module)?)?;
    Ok(())
}

type Bounds = (Vec<f64>, Vec<f64>);

fn initial_point(x0: PyReadonlyArray1<'_, f64>) -> PyResult<Vec<f64>> {
    if !x0.is_aligned() {
        return Err(PyValueError::new_err("x0 must be aligned"));
    }
    if x0.is_empty() || x0.as_array().iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err("x0 must be nonempty and finite"));
    }
    Ok(x0.as_array().iter().copied().collect())
}

fn check_bounds((lower, upper): &Bounds, dimension: usize) -> PyResult<()> {
    if lower.len() != dimension || upper.len() != dimension {
        return Err(PyValueError::new_err(
            "bounds must match the length of x0",
        ));
    }
    for (index, (&lo, &hi)) in lower.iter().zip(upper).enumerate() {
        if lo.is_nan()
            || hi.is_nan()
            || lo > hi
            || lo == f64::INFINITY
            || hi == f64::NEG_INFINITY
        {
            return Err(PyValueError::new_err(format!(
                "invalid bounds at coordinate {index}"
            )));
        }
    }
    Ok(())
}

fn check_tolerance(name: &str, value: Option<f64>) -> PyResult<()> {
    if value.is_some_and(|tol| !tol.is_finite() || tol < 0.0) {
        return Err(PyValueError::new_err(format!(
            "{name} must be finite and nonnegative"
        )));
    }
    Ok(())
}

fn invalid_bounds(error: ConstraintError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn constraint_error(error: ConstraintSolveError<PyErr>) -> PyErr {
    match error {
        ConstraintSolveError::Evaluation(error) => error,
        ConstraintSolveError::InvalidConstraints(error) => {
            invalid_bounds(error)
        }
        _ => PyRuntimeError::new_err(error.to_string()),
    }
}

#[pyclass(frozen, get_all, module = "basin._basin")]
struct RunInfo {
    success: bool,
    status: u8,
    message: String,
    nit: u64,
    nfev: u64,
    njev: u64,
}

impl RunInfo {
    fn new<S: State<Float = f64>>(
        result: &OptimizationResult<S>,
        nfev: u64,
        njev: u64,
    ) -> Self {
        let code = result.report.code();
        let termination = &result.report.termination;
        let message = match termination {
            Termination::Failed(NumericalFailure::Solver {
                message, ..
            })
            | Termination::Stalled(Stall::Numerical { message, .. }) => {
                message.clone()
            }
            Termination::Converged(_) => "Converged.".into(),
            Termination::Limit(_) if code == TerminationCode::MaxIter => {
                "Maximum number of iterations reached.".into()
            }
            Termination::Limit(_) => "An execution limit was reached.".into(),
            Termination::Stalled(_) => {
                "The solver stopped making progress.".into()
            }
            Termination::Failed(_) => {
                "The solver encountered a numerical failure.".into()
            }
            _ => "The solver stopped.".into(),
        };
        Self {
            success: termination.is_converged(),
            status: code.as_u8(),
            message,
            nit: result.iter(),
            nfev,
            njev,
        }
    }
}
