use basin::{
    Bfgs, BoundedFiniteDiff, BoxBounds, Constrained, ConstraintSet,
    CostFunction, CountsMirror, Executor, FiniteDiff, FirstOrderState,
    Gradient, Lbfgsb, NelderMead, OptimizationResult, SimplexProgress, Solver,
    State,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::callback::Function;
use crate::{
    Bounds, RunInfo, check_bounds, check_tolerance, constraint_error,
    initial_point, invalid_bounds,
};

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
pub(crate) struct MinimizeSettings {
    method: String,
    bounds: Option<Bounds>,
    maxiter: Option<u64>,
    gtol: Option<f64>,
    xatol: Option<f64>,
    fatol: Option<f64>,
}

type Minimum = (Vec<f64>, f64, RunInfo);

#[pyfunction]
#[pyo3(signature = (fun, x0, args, jac, settings))]
pub(crate) fn minimize(
    py: Python<'_>,
    fun: Py<PyAny>,
    x0: PyReadonlyArray1<'_, f64>,
    args: Py<PyTuple>,
    jac: Option<Py<PyAny>>,
    settings: MinimizeSettings,
) -> PyResult<(Py<PyArray1<f64>>, f64, RunInfo)> {
    let x = initial_point(x0)?;
    let MinimizeSettings {
        method,
        bounds,
        maxiter,
        gtol,
        xatol,
        fatol,
    } = settings;
    if let Some(bounds) = &bounds {
        check_bounds(bounds, x.len())?;
    }
    check_tolerance("gtol", gtol)?;
    check_tolerance("xatol", xatol)?;
    check_tolerance("fatol", fatol)?;

    let derivative = jac.map(|jac| Function::new(jac, args.clone_ref(py)));
    let (x, value, info) = py.detach(move || {
        let objective = Function::new(fun, args);
        match method.as_str() {
            "bfgs" => {
                let result = if let Some(jac) = derivative {
                    bfgs(
                        AnalyticGradient {
                            objective: &objective,
                            jac,
                        },
                        x,
                        maxiter,
                        gtol,
                    )?
                } else {
                    bfgs(FiniteDiff::new(&objective), x, maxiter, gtol)?
                };
                minimum(result, objective.calls())
            }
            "l-bfgs-b" => {
                let (lower, upper) = bounds.unwrap_or_else(|| {
                    (
                        vec![f64::NEG_INFINITY; x.len()],
                        vec![f64::INFINITY; x.len()],
                    )
                });
                let result = if let Some(jac) = derivative {
                    lbfgsb(
                        AnalyticGradient {
                            objective: &objective,
                            jac,
                        },
                        x,
                        (lower, upper),
                        maxiter,
                        gtol,
                    )?
                } else {
                    let problem = BoundedFiniteDiff::try_new(
                        &objective,
                        lower.clone(),
                        upper.clone(),
                    )
                    .map_err(invalid_bounds)?;
                    lbfgsb(problem, x, (lower, upper), maxiter, gtol)?
                };
                minimum(result, objective.calls())
            }
            "nelder-mead" => {
                let mut solver = NelderMead::new();
                if let Some(xatol) = xatol {
                    solver = solver.with_absolute_simplex_size_tolerance(xatol);
                }
                if let Some(fatol) = fatol {
                    solver = solver.with_absolute_simplex_cost_tolerance(fatol);
                }
                let result =
                    run(&objective, solver, SimplexProgress::new(x), maxiter)?;
                minimum(result, objective.calls())
            }
            _ => {
                Err(PyValueError::new_err(format!("unknown method {method:?}")))
            }
        }
    })?;
    Ok((x.into_pyarray(py).unbind(), value, info))
}

struct AnalyticGradient<'a> {
    objective: &'a Function,
    jac: Function,
}

impl CostFunction for AnalyticGradient<'_> {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = PyErr;

    fn cost(&self, x: &Vec<f64>) -> PyResult<f64> {
        self.objective.cost(x)
    }
}

impl Gradient for AnalyticGradient<'_> {
    type Gradient = Vec<f64>;

    fn gradient(&self, x: &Vec<f64>) -> PyResult<Vec<f64>> {
        let gradient = self.jac.vector(x, "jac")?;
        if gradient.len() != x.len() {
            return Err(PyValueError::new_err(
                "jac must return a gradient with the same length as x0",
            ));
        }
        Ok(gradient)
    }
}

fn bfgs<P>(
    problem: P,
    x: Vec<f64>,
    maxiter: Option<u64>,
    gtol: Option<f64>,
) -> PyResult<OptimizationResult<FirstOrderState<Vec<f64>>>>
where
    P: Gradient<
            Param = Vec<f64>,
            Output = f64,
            Error = PyErr,
            Gradient = Vec<f64>,
        >,
{
    let solver = Bfgs::new();
    let state = FirstOrderState::new(x);
    if let Some(gtol) = gtol {
        run(
            problem,
            solver.with_absolute_gradient_infinity_tolerance(gtol),
            state,
            maxiter,
        )
    } else {
        run(problem, solver, state, maxiter)
    }
}

fn lbfgsb<P>(
    problem: P,
    x: Vec<f64>,
    (lower, upper): Bounds,
    maxiter: Option<u64>,
    gtol: Option<f64>,
) -> PyResult<OptimizationResult<FirstOrderState<Vec<f64>>>>
where
    P: Gradient<
            Param = Vec<f64>,
            Output = f64,
            Error = PyErr,
            Gradient = Vec<f64>,
        >,
{
    let mut solver = Lbfgsb::new();
    if let Some(gtol) = gtol {
        solver = solver.with_absolute_projected_gradient_tolerance(gtol);
    }
    let constraints = ConstraintSet::new()
        .with_bounds(BoxBounds::new(Some(lower), Some(upper)));
    run(
        Constrained::new(problem, constraints),
        solver,
        FirstOrderState::new(x),
        maxiter,
    )
    .map_err(constraint_error)
}

fn run<P, S, So>(
    problem: P,
    solver: So,
    state: S,
    maxiter: Option<u64>,
) -> Result<OptimizationResult<S>, So::Error>
where
    S: State + CountsMirror,
    So: Solver<P, S>,
{
    let mut executor = Executor::new(problem, solver, state);
    if let Some(maxiter) = maxiter {
        executor = executor.max_iter(maxiter);
    }
    executor.run()
}

fn minimum<S: State<Param = Vec<f64>, Float = f64>>(
    result: OptimizationResult<S>,
    nfev: u64,
) -> PyResult<Minimum> {
    let record = result.current_record().ok_or_else(|| {
        PyRuntimeError::new_err("The solver did not publish an iterate.")
    })?;
    let value = record.cost.ok_or_else(|| {
        PyRuntimeError::new_err(
            "The solver did not publish an objective value.",
        )
    })?;
    let info = RunInfo::new(&result, nfev, result.counts.gradient_evals);
    Ok((record.param.clone(), value, info))
}
