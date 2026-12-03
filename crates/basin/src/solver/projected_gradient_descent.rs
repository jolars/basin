use crate::VectorIndex;
use crate::core::constraint::evaluation::BoxProblem;
use crate::core::convergence::{
    check_absolute_projected_gradient, default_gradient_infinity_tolerance,
};
use crate::core::inner::InitialState;
use crate::core::math::{
    ClampInPlace, NegInPlace, Scalar, ScaledAdd, VectorLen,
};
use crate::core::problem::{CostFunction, Gradient, Problem};
use crate::core::solver::Solver;
use crate::core::state::{FirstOrderState, State};
use crate::core::termination::Termination;
use crate::line_search::{Constant, LineSearchResult, ProjectedArmijo};

/// Projected gradient descent for box-constrained problems.
///
/// Declare the box through [`Constraints`](crate::Constraints) with a
/// box-only [`BoxBounds`](crate::BoxBounds) set. Equal bounds pin a coordinate.
/// Initialization projects the seed into the box before the first callback.
///
/// # Algorithm
///
/// Each step follows the negative gradient. With [`Self::new`], the solver
/// projects the fixed step into the box and evaluates the resulting point.
/// Use [`Self::with_line_search`] with [`ProjectedArmijo`] to choose the step
/// by sufficient decrease. Every trial is projected before evaluation, and
/// sufficient decrease uses the actual displacement from the current point.
/// The accepted trial supplies the next iterate, cost, and gradient.
///
/// # Convergence
///
/// Before each step, including at the projected starting point, the solver
/// checks the infinity norm of `x - projection(x - gradient)` against `1e-8`
/// for `f64` or `1e-6` for `f32`.
/// Use [`with_absolute_projected_gradient_tolerance`](Self::with_absolute_projected_gradient_tolerance)
/// to change the threshold. `None` disables the check and zero tests exact
/// stationarity. Optional step and cost checks combine with this test using OR.
/// Execution budgets belong on the executor.
///
/// Progress uses [`FirstOrderState<V, F>`]. Fresh initialization clears
/// counters and incumbents and reevaluates the projected seed. An exhausted
/// Armijo search stops with a numerical failure and retains the current
/// progress. The scalar parameter on
/// `ProjectedGradientDescent<S, F>` lets [`crate::Executor::from_start`] infer
/// first-order progress for either scalar type.
///
/// # Backends
///
/// Supports `[F; N]`, `Vec<F>`, `nalgebra::DVector<F>` (feature `nalgebra`),
/// `ndarray::Array1<F>` (feature `ndarray`), and `faer::Col<F>` (feature
/// `faer`) for both `f32` and `f64`. The fixed step uses [`ScaledAdd`] and
/// [`ClampInPlace`]. Projected Armijo uses [`VectorIndex`] for coordinate access.
///
/// # Examples
///
/// Box-constrained gradient descent. The bounds live on the problem via
/// [`BoxBounds`](crate::BoxBounds); the projection keeps every iterate feasible. Here
/// the unconstrained minimum of the shifted sphere is at `(2, 2)`, but the
/// box caps it at `(1, 1)`:
///
/// ```
/// use basin::{FirstOrderState, CostFunction, Executor, Gradient, ProjectedGradientDescent};
///
/// struct ShiftedSphere {
///     lower: Vec<f64>,
///     upper: Vec<f64>,
/// }
/// impl basin::Constraints for ShiftedSphere  {
///     type Set = basin::ConstraintSet<basin::BoxBounds<Vec<f64>>>;
///     fn constraints(&self) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> { basin::ConstraintSet::new().with_bounds(basin::BoxBounds::new(Some(&self.lower), Some(&self.upper))) }
/// }
/// impl CostFunction for ShiftedSphere {
///     type Param = Vec<f64>;
///     type Output = f64;
///     type Error = std::convert::Infallible;
///     fn cost(&self, x: &Vec<f64>) -> Result<f64, Self::Error> {
///         Ok((x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2))
///     }
/// }
/// impl Gradient for ShiftedSphere {
///     type Gradient = Vec<f64>;
///     fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
///         Ok(vec![2.0 * (x[0] - 2.0), 2.0 * (x[1] - 2.0)])
///     }
/// }
///
///
/// let problem = ShiftedSphere { lower: vec![-1.0, -1.0], upper: vec![1.0, 1.0] };
/// let result = Executor::new(
///     problem,
///     ProjectedGradientDescent::new(0.1),
///     FirstOrderState::new(vec![0.0, 0.0]),
/// )
/// .max_iter(1_000)
/// .run()
/// .unwrap();
/// assert!((result.param()[0] - 1.0).abs() < 1e-6);
/// assert!((result.param()[1] - 1.0).abs() < 1e-6);
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ProjectedGradientDescent<S, F: Scalar = f64> {
    scalar: core::marker::PhantomData<F>,
    line_search: S,
}

impl<F: Scalar> ProjectedGradientDescent<Constant<F>, F> {
    /// Projected gradient descent with a fixed step size `alpha`.
    pub fn new(alpha: F) -> Self {
        Self {
            line_search: Constant(alpha),
            scalar: core::marker::PhantomData,
        }
    }
}

impl<F: Scalar> ProjectedGradientDescent<ProjectedArmijo<F>, F> {
    /// Projected gradient descent with Armijo backtracking on feasible trials.
    pub fn with_line_search(line_search: ProjectedArmijo<F>) -> Self {
        Self {
            line_search,
            scalar: core::marker::PhantomData,
        }
    }
}

impl<S, V, F: Scalar> InitialState<V> for ProjectedGradientDescent<S, F>
where
    V: Clone,
{
    type State = FirstOrderState<V, F>;
    fn seed(&self, x: &V) -> Self::State {
        FirstOrderState::new(x.clone())
    }
}

impl<P, V, F, S> Solver<P, FirstOrderState<V, F>>
    for ProjectedGradientDescent<S, F>
where
    F: Scalar,
    P: CostFunction<Param = V, Output = F>
        + Gradient<Gradient = V>
        + BoxProblem<Param = V>,
    V: ClampInPlace + VectorLen + Clone + std::ops::Index<usize, Output = F>,
    S: ProjectedStep<P, V, F>,
{
    type Error = crate::ConstraintSolveError<P::Error>;

    fn init(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut FirstOrderState<V, F>,
    ) -> Result<crate::SolverInit<F>, Self::Error> {
        crate::core::constraint::evaluation::validate_box_problem(
            problem.inner(),
            Some(state.param().vec_len()),
            false,
        )
        .map_err(crate::core::constraint::evaluation::invalid)?;
        state.reset();
        // Project an infeasible start once so iter-0 termination checks
        // see a feasible iterate. Subsequent iterations preserve
        // feasibility by construction.
        state
            .seed_param_mut()
            .clamp_in_place(problem.inner().lower(), problem.inner().upper());
        let (cost, grad) =
            problem.cost_and_gradient_reusing(state.param(), None)?;
        state
            .set_evaluation(cost, grad)
            .expect("gradient dimension differs from parameter");
        Ok(crate::SolverInit::Ready)
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut FirstOrderState<V, F>,
    ) -> Result<crate::SolverStep<F>, Self::Error> {
        Ok(self.line_search.advance(problem, state)?)
    }

    fn check_convergence(
        &mut self,
        problem: &Problem<P>,
        state: &FirstOrderState<V, F>,
    ) -> Option<Termination<F>> {
        check_absolute_projected_gradient(
            problem,
            state,
            default_gradient_infinity_tolerance(),
        )
    }

    fn check_convergence_with_gradient_override(
        &mut self,
        _: &Problem<P>,
        _: &FirstOrderState<V, F>,
    ) -> Option<Termination<F>> {
        None
    }
}

trait ProjectedStep<P: CostFunction, V, F: Scalar> {
    fn advance(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut FirstOrderState<V, F>,
    ) -> Result<crate::SolverStep<F>, P::Error>;
}

impl<P, V, F> ProjectedStep<P, V, F> for Constant<F>
where
    F: Scalar,
    P: CostFunction<Param = V, Output = F>
        + Gradient<Gradient = V>
        + BoxProblem<Param = V>,
    V: ScaledAdd<F> + NegInPlace + ClampInPlace + Clone + VectorLen,
{
    fn advance(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut FirstOrderState<V, F>,
    ) -> Result<crate::SolverStep<F>, P::Error> {
        let (_, mut grad) =
            state.take_evaluation().expect("initialized progress");
        let mut direction = grad.clone();
        direction.neg_in_place();
        let (lower, upper) =
            problem.inner().box_bounds().expect("validated box bounds");
        let next = state.seed_param_mut();
        next.scaled_add(self.0, &direction);
        next.clamp_in_place(lower, upper);
        let cost = problem.cost_and_gradient_into(next, &mut grad)?;
        state
            .set_evaluation(cost, grad)
            .expect("gradient dimension differs from parameter");
        Ok(crate::SolverStep::completed())
    }
}

impl<P, V, F> ProjectedStep<P, V, F> for ProjectedArmijo<F>
where
    F: Scalar,
    P: CostFunction<Param = V, Output = F>
        + Gradient<Gradient = V>
        + BoxProblem<Param = V>,
    V: NegInPlace + Clone + VectorLen + VectorIndex<F>,
{
    fn advance(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut FirstOrderState<V, F>,
    ) -> Result<crate::SolverStep<F>, P::Error> {
        let (x, cost, gradient) =
            state.current().expect("initialized progress");
        let mut direction = gradient.clone();
        direction.neg_in_place();
        let result = self.search_indexed(
            problem, x, cost, gradient, &direction, &mut None,
        )?;
        let LineSearchResult::Accepted {
            param,
            cost,
            gradient: Some(gradient),
            ..
        } = result
        else {
            return Ok(crate::SolverStep::stopped(
                Termination::numerical_failure(
                    "Projected Armijo line search failed.",
                ),
            ));
        };
        state
            .replace(param, cost, gradient)
            .expect("gradient dimension differs from parameter");
        Ok(crate::SolverStep::completed())
    }
}

#[cfg(test)]
mod line_search_tests;
