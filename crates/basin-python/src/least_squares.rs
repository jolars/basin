use std::cell::{Cell, RefCell};
use std::rc::Rc;

use basin::{
    BoundedFiniteDiff, BoxBounds, Constrained, ConstraintSet, DenseMatrix,
    Executor, Jacobian, Method, ObserverMode, PointState, Residual, State,
    TrustRegionReflective,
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
pub(crate) struct FitSettings {
    bounds: Bounds,
    gtol: Option<f64>,
    maxiter: Option<u64>,
}

type Fit = (Vec<f64>, Option<Vec<f64>>, f64, RunInfo);
type FitOutput = (Py<PyArray1<f64>>, Option<Py<PyArray1<f64>>>, f64, RunInfo);

#[pyfunction]
#[pyo3(signature = (fun, x0, args, jac, settings))]
pub(crate) fn least_squares(
    py: Python<'_>,
    fun: Py<PyAny>,
    x0: PyReadonlyArray1<'_, f64>,
    args: Py<PyTuple>,
    jac: Option<Py<PyAny>>,
    settings: FitSettings,
) -> PyResult<FitOutput> {
    let x = initial_point(x0)?;
    let FitSettings {
        bounds,
        gtol,
        maxiter,
    } = settings;
    check_bounds(&bounds, x.len())?;
    if x.iter()
        .zip(&bounds.0)
        .zip(&bounds.1)
        .any(|((&x, &lo), &hi)| x < lo || x > hi)
    {
        return Err(PyValueError::new_err("x0 must lie inside the bounds"));
    }
    check_tolerance("gtol", gtol)?;

    let derivative = jac.map(|jac| Function::new(jac, args.clone_ref(py)));
    let (x, residual, cost, info) = py.detach(move || {
        let callback = Function::new(fun, args);
        let problem = ResidualCallback {
            function: &callback,
            len: Cell::new(None),
        };
        if let Some(jac) = derivative {
            fit(
                AnalyticJacobian {
                    problem: &problem,
                    jac,
                },
                x,
                bounds,
                gtol,
                maxiter,
                &callback,
            )
        } else {
            let numerical = BoundedFiniteDiff::try_new(
                &problem,
                bounds.0.clone(),
                bounds.1.clone(),
            )
            .map_err(invalid_bounds)?
            // TRF can start just inside a bound near zero. Scale the probe
            // with max(|x|, 1) so the residual change survives rounding.
            .jacobian_method(Method::Central);
            fit(numerical, x, bounds, gtol, maxiter, &callback)
        }
    })?;
    Ok((
        x.into_pyarray(py).unbind(),
        residual.map(|r| r.into_pyarray(py).unbind()),
        cost,
        info,
    ))
}

struct ResidualCallback<'a> {
    function: &'a Function,
    len: Cell<Option<usize>>,
}

impl Residual for ResidualCallback<'_> {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Error = PyErr;

    fn residual(&self, x: &Vec<f64>) -> PyResult<Vec<f64>> {
        let values = self.function.vector(x, "fun")?;
        if values.is_empty() {
            return Err(PyValueError::new_err(
                "fun must return at least one residual",
            ));
        }
        if self.len.get().is_some_and(|len| len != values.len()) {
            return Err(PyValueError::new_err(
                "fun changed the number of residuals",
            ));
        }
        self.len.set(Some(values.len()));
        Ok(values)
    }
}

struct AnalyticJacobian<'a> {
    problem: &'a ResidualCallback<'a>,
    jac: Function,
}

impl Residual for AnalyticJacobian<'_> {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Error = PyErr;

    fn residual(&self, x: &Vec<f64>) -> PyResult<Vec<f64>> {
        self.problem.residual(x)
    }
}

impl Jacobian for AnalyticJacobian<'_> {
    type Jacobian = DenseMatrix;

    fn jacobian(&self, x: &Vec<f64>) -> PyResult<DenseMatrix> {
        let rows = self.problem.len.get().ok_or_else(|| {
            PyRuntimeError::new_err(
                "The solver requested a Jacobian before the first residual.",
            )
        })?;
        self.jac.jacobian(x, rows)
    }
}

fn fit<P>(
    problem: P,
    x: Vec<f64>,
    (lower, upper): Bounds,
    gtol: Option<f64>,
    maxiter: Option<u64>,
    callback: &Function,
) -> PyResult<Fit>
where
    P: Jacobian<
            Param = Vec<f64>,
            Output = Vec<f64>,
            Error = PyErr,
            Jacobian = DenseMatrix,
        >,
{
    let history = Rc::new(RefCell::new(ResidualHistory::default()));
    let problem = CaptureResidual {
        problem,
        history: Rc::clone(&history),
    };
    let constraints = ConstraintSet::new()
        .with_bounds(BoxBounds::new(Some(lower), Some(upper)));
    let mut solver = TrustRegionReflective::new();
    if let Some(gtol) = gtol {
        solver = solver.with_absolute_scaled_gradient_tolerance(gtol);
    }
    let observed = Rc::clone(&history);
    let mut executor = Executor::new(
        Constrained::new(problem, constraints),
        solver,
        PointState::new(x),
    )
    .into_local()
    .observe_solver(
        move |state, _, _| observed.borrow_mut().publish(state.param()),
        ObserverMode::Always,
    );
    if let Some(maxiter) = maxiter {
        executor = executor.max_iter(maxiter);
    }
    let result = executor.run().map_err(constraint_error)?;
    let record = result.current_record().ok_or_else(|| {
        PyRuntimeError::new_err("The solver did not publish an iterate.")
    })?;
    let cost = record.cost.ok_or_else(|| {
        PyRuntimeError::new_err(
            "The solver did not publish a least-squares cost.",
        )
    })?;
    let residual = history.borrow_mut().published.take();
    let info =
        RunInfo::new(&result, callback.calls(), result.counts.jacobian_evals);
    Ok((record.param.clone(), residual, cost, info))
}

#[derive(Default)]
struct ResidualHistory {
    pending: Option<(Vec<f64>, Vec<f64>)>,
    published: Option<Vec<f64>>,
}

impl ResidualHistory {
    fn publish(&mut self, x: &[f64]) {
        if let Some((point, residual)) = self.pending.take() {
            if point == x {
                self.published = Some(residual);
            }
        }
    }
}

// Capture residuals requested by the solver. Probes inside the numerical
// Jacobian use the wrapped problem and bypass this adapter.
struct CaptureResidual<P> {
    problem: P,
    history: Rc<RefCell<ResidualHistory>>,
}

impl<P> CaptureResidual<P> {
    fn stage(&self, x: &[f64], residual: &[f64]) {
        self.history.borrow_mut().pending =
            Some((x.to_vec(), residual.to_vec()));
    }
}

impl<P> Residual for CaptureResidual<P>
where
    P: Residual<Param = Vec<f64>, Output = Vec<f64>>,
{
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Error = P::Error;

    fn residual(&self, x: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
        let residual = self.problem.residual(x)?;
        self.stage(x, &residual);
        Ok(residual)
    }

    fn residual_into(
        &self,
        x: &Vec<f64>,
        out: &mut Vec<f64>,
    ) -> Result<(), Self::Error> {
        self.problem.residual_into(x, out)?;
        self.stage(x, out);
        Ok(())
    }
}

impl<P> Jacobian for CaptureResidual<P>
where
    P: Jacobian<Param = Vec<f64>, Output = Vec<f64>>,
{
    type Jacobian = P::Jacobian;

    fn jacobian(&self, x: &Vec<f64>) -> Result<Self::Jacobian, Self::Error> {
        self.problem.jacobian(x)
    }

    fn jacobian_into(
        &self,
        x: &Vec<f64>,
        out: &mut Self::Jacobian,
    ) -> Result<(), Self::Error> {
        self.problem.jacobian_into(x, out)
    }

    fn residual_and_jacobian(
        &self,
        x: &Vec<f64>,
    ) -> Result<(Vec<f64>, Self::Jacobian), Self::Error> {
        let (residual, jacobian) = self.problem.residual_and_jacobian(x)?;
        self.stage(x, &residual);
        Ok((residual, jacobian))
    }

    fn residual_and_jacobian_into(
        &self,
        x: &Vec<f64>,
        residual: &mut Vec<f64>,
        jacobian: &mut Self::Jacobian,
    ) -> Result<(), Self::Error> {
        self.problem
            .residual_and_jacobian_into(x, residual, jacobian)?;
        self.stage(x, residual);
        Ok(())
    }
}
