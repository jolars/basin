// Index-based loops mirror Powell's exposition (COBYLA, Powell 1994) and the
// dense index arithmetic of the simplex / active-set algebra; blanket-allowed.
#![allow(clippy::needless_range_loop)]

//! COBYLA (Powell 1994): Constrained Optimization BY Linear Approximations.
//!
//! Derivative-free solver for nonlinearly-constrained optimization. Unlike the
//! quadratic-model Powell trio (NEWUOA/BOBYQA/LINCOA), COBYLA builds **linear**
//! models by interpolation at the `n+1` vertices of a simplex and steers by an
//! L-infinity exact-penalty merit function, so it is the only Powell-family
//! solver that handles general nonlinear inequality constraints `c(x) ≤ 0`.
//!
//! Ported from [PRIMA](https://github.com/libprima/prima)'s modern COBYLA
//! (`cobylb`/`trstlp`/`geostep`/`update`), anchored to Powell's 1994 paper.
//! PRIMA is BSD 3-Clause licensed; its required notice is retained in the
//! crate's `COPYRIGHT` file.

pub(crate) mod driver;
pub(crate) mod filter;
pub(crate) mod geometry;
pub(crate) mod init;
pub(crate) mod linalg;
pub(crate) mod model;
pub(crate) mod trstlp;
pub(crate) mod update;

#[cfg(test)]
mod parity;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod regression;

use crate::core::constraint::evaluation::{CobylaSet, SetLayout, invalid};
use crate::core::constraint::{ConstraintError, ConstraintSolveError};
use crate::core::inner::InitialState;
use crate::core::math::{Scalar, VectorLen};
use crate::core::problem::{CostFunction, Problem};
use crate::core::solver::Solver;
use crate::core::state::{SelectedState, State};
use crate::core::termination::Termination;
use crate::{ViolationMeasure, ViolationReport, ViolationTransformation};

use driver::{CobylaWork, Transition};
use filter::default_constraint_tolerance;

/// COBYLA (Powell 1994): derivative-free optimization with general nonlinear
/// inequality constraints.
///
/// COBYLA minimizes a smooth-or-not objective `F(x)` subject to `c(x) ≤ 0` for
/// an arbitrary vector-valued constraint function `c`, using only objective and
/// constraint *values*, no derivatives. Each iteration interpolates linear
/// models of `F` and `c` at the vertices of a simplex, takes a trust-region step
/// under those linear models, and ranks points by the L-infinity merit
/// `Φ = F + μ·[maxᵢ cᵢ]₊`. The trust-region resolution `ρ` shrinks from `ρ_beg`
/// to `ρ_end`.
///
/// Drive it with an [`Executor`](crate::Executor) over a [`SelectedState`] on a
/// problem implementing [`CostFunction`] and declaring nonlinear inequalities:
///
/// ```
/// use basin::{
///     Cobyla, SelectedState, CostFunction, Executor};
///
/// // min x0·x1  s.t.  x0² + x1² ≤ 1   (optimum F* = −1/2 on the unit circle).
/// struct Disk;
/// impl basin::Constraints for Disk  {
///     type Set = basin::ConstraintSet<basin::NoBounds, basin::NoLinearConstraints, basin::NonlinearBlocks<basin::NoNonlinearBlock, basin::NonlinearBlock>>;
///     fn constraints(&self) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> { basin::ConstraintSet::new().with_nonlinear_inequalities(1) }
/// }
/// impl CostFunction for Disk {
///     type Param = Vec<f64>;
///     type Output = f64;
///     type Error = std::convert::Infallible;
///     fn cost(&self, x: &Vec<f64>) -> Result<f64, std::convert::Infallible> {
///         Ok(x[0] * x[1])
///     }
/// }
/// impl basin::NonlinearInequalityValues for Disk  {
///     type Param = Vec<f64>; type Values = Vec<f64>; type Error = std::convert::Infallible;
///     fn nonlinear_inequalities(&self, x: &Self::Param) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>> {
///         (|| -> Result<Vec<f64>, std::convert::Infallible> { Ok(vec![x[0] * x[0] + x[1] * x[1] - 1.0]) })().map_err(basin::ConstraintSolveError::Evaluation)
///     }
/// }
///
///
/// let solver = Cobyla::new()
///     .with_initial_radius(0.5)
///     .with_final_radius(1e-6);
/// let state = SelectedState::new(vec![1.0, 1.0]);
/// let result = Executor::new(Disk, solver, state)
///     .max_evaluations(basin::EvaluationKind::Cost, 500)
///     .run()
///     .unwrap();
/// let incumbent = result.selected_record().expect("expected an incumbent");
/// assert!((incumbent.cost.unwrap() - (-0.5)).abs() < 1e-3);
/// ```
///
/// # Configuration
///
/// - [`with_initial_radius`](Self::with_initial_radius): initial trust-region radius `ρ_beg`
///   (a reasonable coarse change to the variables; default `1.0`).
/// - [`with_final_radius`](Self::with_final_radius): final radius `ρ_end`, ~ the required
///   accuracy (default `1e-6`); must satisfy `ρ_beg > ρ_end > 0`.
///
/// # ConstraintSet
///
/// Declare the complete set through [`Constraints`](crate::Constraints)
/// and [`ConstraintSet`](crate::ConstraintSet), then pass the problem directly to
/// the executor. Implement [`NonlinearInequalityValues`](crate::NonlinearInequalityValues)
/// or [`NonlinearEqualityValues`](crate::NonlinearEqualityValues) for each
/// declared nonlinear block. Values may use a different backend from parameters.
/// Linear equalities, linear inequalities, and bounds remain separate blocks.
/// The solver folds equalities into paired residuals of opposite signs;
/// rows are neither normalized nor relaxed. Absent blocks require no callback
/// or matrix type. Zero-count nonlinear blocks skip callbacks.
///
/// The start point need not be feasible, and callbacks may be evaluated outside
/// every supplied constraint, including box bounds. Folding retains COBYLA's
/// interpolation of all constraint models; it does not select PRIMA's separate
/// exact-linear-model path.
///
/// # Termination
///
/// Natural convergence is `ρ` reaching `ρ_end`, signalled as
/// [`crate::TerminationCode::SolverConverged`]; this does not certify feasibility.
/// Add
/// [`max_evaluations`](crate::Executor::max_evaluations) to cap the budget (each evaluated point
/// counts once) or [`with_absolute_radius_tolerance`](crate::Cobyla::with_absolute_radius_tolerance) to stop at a coarser
/// `ρ`.
///
/// # Progress and continuation
///
/// Construct [`SelectedState::new`] or use [`crate::Executor::from_start`].
/// `current()` and `best()` report the filter-selected point, objective, and
/// [`crate::ViolationReport`] with [`ViolationMeasure::LInf`], unscaled and
/// with [`ViolationTransformation::PrimaModeration`]. Its `value` is the maximum
/// positive violation across bounds, linear blocks, and nonlinear blocks;
/// equalities enter as paired residuals of opposite signs.
/// [`crate::ConstraintViolationState`] borrows current and incumbent reports
/// without evaluations. Selection uses COBYLA's feasibility
/// and merit rules, so a new incumbent may have a higher objective. Unchanged
/// records keep their original publication metadata. Objective-only executor
/// targets and stalls are unavailable through [`crate::ObjectiveIncumbentState`].
/// Use [`best_feasible_trial`](Self::best_feasible_trial) to find the lowest-cost
/// trial within a configurable constraint tolerance.
/// As in PRIMA, the model and published filter values moderate non-finite or
/// extreme callback values to the interval `[-2^100, 2^100]`; NaN becomes the
/// positive endpoint. Radius convergence does not certify feasibility.
///
/// [`Cobyla<V, F>`] owns its evaluation buffer, simplex models, filter, and radius
/// schedule. [`rho`](Self::rho) is `None` before initialization; inspect it via
/// [`crate::Executor::run_with_solver`] or [`crate::Stepper::solver`]. Fresh
/// initialization clears progress and rebuilds all machinery, including when
/// reusing a populated state or changing problem dimensions. Retain an
/// [`crate::Checkpoint`] for continuation that skips initialization.
/// With `serde`, checkpoints retain the data needed to continue the search.
/// Legacy `CobylaState` payloads are incompatible; use their parameters for a
/// fresh run.
///
/// Use [`crate::Executor::max_evaluations`] with
/// [`crate::EvaluationKind::ConstraintValues`] to budget nonlinear constraint
/// calls. Each attempted equality or inequality block callback counts once,
/// including callbacks that return an error. Empty blocks are skipped.
///
/// # Backends
///
/// Backend-generic: the parameter vector needs only [`Clone`], [`VectorLen`],
/// and indexing; COBYLA's models are pure-Rust `Vec<F>` scratch (no backend
/// matrix, no linear solve). `Vec<F>`, nalgebra `DVector<F>`, ndarray `Array1<F>`,
/// and faer `Col<F>` work for every supported backend release, and it is wasm-clean.
/// Present linear blocks additionally require [`MatrixShape`](crate::MatrixShape),
/// [`MatrixFinite`](crate::MatrixFinite), and [`MatVecInto`](crate::MatVecInto).
/// Each linear block may use its own matrix and right-hand-side representation.
/// Every dense backend provides these operations in pure Rust with `f32` and `f64`.
/// Nonlinear-only input needs no matrix capabilities.
///
/// # Benchmarks
///
/// [COBYLA benchmarks](https://basin.rs/guide/solvers/derivative-free/cobyla/#benchmarks)
///
/// # References
///
/// M. J. D. Powell, *A direct search optimization method that models the
/// objective and constraint functions by linear interpolation*, in *Advances in
/// Optimization and Numerical Analysis* (eds. Gomez & Hennart), Kluwer (1994),
/// pp. 51–67. Ported from [PRIMA](https://github.com/libprima/prima).
///
/// [`CostFunction`]: crate::core::problem::CostFunction
/// [`crate::TerminationCode::SolverConverged`]: crate::TerminationCode::SolverConverged
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cobyla<V, F: Scalar = f64> {
    radius_tolerance: Option<F>,
    rho_beg: F,
    rho_end: F,
    /// Built in [`Solver::init`]; the resumable simplex + schedule + filter.
    work: Option<CobylaWork<F>>,
    evaluation_param: Option<V>,
    layout: Option<SetLayout>,
    #[cfg_attr(
        feature = "serde",
        serde(skip, default = "FeasibleTrialTracker::default")
    )]
    feasible_trials: FeasibleTrialTracker<V, F>,
}

impl<V, F: Scalar> Cobyla<V, F> {
    /// Current trust-region resolution, or `None` before initialization.
    ///
    /// Use [`Executor::stop_when_solver`](crate::Executor::stop_when_solver)
    /// to read this resolution alongside published progress. To sample progress
    /// only when the resolution changes, keep the previous value in the closure.
    pub fn rho(&self) -> Option<F> {
        self.work.as_ref().map(|work| work.rho())
    }

    /// Return the lowest-cost qualifying trial as (parameter, cost, violation).
    ///
    /// All complete evaluations are eligible, including the initial simplex and
    /// geometry repairs. The point, cost, and constraint values must be finite.
    /// The report gives the unscaled maximum violation before PRIMA moderation.
    /// Equal costs retain the first qualifying trial.
    ///
    /// Returns `None` until a trial satisfies the
    /// [configured tolerance](Self::with_feasible_trial_tolerance). Fresh runs
    /// clear the record. In-memory checkpoints retain it. Serde checkpoints omit
    /// the record and its tolerance, so deserialization starts with an empty
    /// record and the default tolerance.
    ///
    /// Read this diagnostic alongside [`rho`](Self::rho) in
    /// [`Executor::stop_when_solver`](crate::Executor::stop_when_solver) or after
    /// [`Executor::run_with_solver`](crate::Executor::run_with_solver).
    pub fn best_feasible_trial(&self) -> Option<(&V, F, &ViolationReport<F>)> {
        self.feasible_trials
            .best
            .as_ref()
            .map(|trial| (&trial.param, trial.cost, &trial.violation))
    }

    /// Set the maximum violation allowed by [`Self::best_feasible_trial`].
    ///
    /// Defaults to the square root of machine epsilon. Zero requires exact
    /// feasibility. Setting the tolerance clears the record. COBYLA's model,
    /// filter selection, and convergence use their own criteria.
    ///
    /// # Panics
    ///
    /// Panics if the tolerance is negative or nonfinite.
    pub fn with_feasible_trial_tolerance(mut self, tolerance: F) -> Self {
        assert!(
            tolerance.is_finite() && tolerance >= F::zero(),
            "tolerance must be finite and nonnegative"
        );
        self.feasible_trials = FeasibleTrialTracker {
            tolerance,
            best: None,
        };
        self
    }

    /// Copy the current linear-model simplex and penalty scale.
    ///
    /// Returns the trust radius, final resolution, absolute simplex points,
    /// stored model costs, and penalty parameter. Model costs include the
    /// native safeguards for non-finite objective values. This snapshot performs no
    /// callbacks and changes no model, filter, or radius schedule.
    /// Returns `None` before successful initialization.
    #[allow(clippy::type_complexity)]
    pub fn geometry_diagnostics(
        &self,
    ) -> Option<(F, F, Vec<Vec<F>>, Vec<F>, F)> {
        self.work.as_ref().map(|work| work.geometry_diagnostics())
    }

    /// Stop when the observed radius or step size is <= the tolerance.
    ///
    /// Disabled by default. `None` disables the test and zero requests an
    /// exact-zero threshold. The tolerance must be finite and nonnegative.
    /// Checked at initialized iteration boundaries. This observation does not
    /// change the algorithm's radius or step-size update schedule.
    pub fn with_absolute_radius_tolerance(
        mut self,
        value: impl Into<Option<F>>,
    ) -> Self {
        self.radius_tolerance =
            crate::core::convergence::optional_tolerance(value);
        self
    }

    /// A COBYLA solver with the default schedule (`ρ_beg = 1`, `ρ_end = 1e-6`).
    pub fn new() -> Self {
        Self {
            rho_beg: F::from_f64(1.0).expect("1.0 representable"),
            radius_tolerance: None,
            rho_end: F::from_f64(1e-6).expect("1e-6 representable"),
            work: None,
            evaluation_param: None,
            layout: None,
            feasible_trials: FeasibleTrialTracker::default(),
        }
    }

    /// Configure the initial radius.
    /// Retains the algorithm's existing formula, validation, and default.
    pub fn with_initial_radius(mut self, rho_beg: F) -> Self {
        self.rho_beg = rho_beg;
        self
    }

    /// Configure the final radius.
    /// Retains the algorithm's existing formula, validation, and default.
    pub fn with_final_radius(mut self, rho_end: F) -> Self {
        self.rho_end = rho_end;
        self
    }
}

impl<V, F: Scalar> Default for Cobyla<V, F> {
    fn default() -> Self {
        Self::new()
    }
}

struct FeasibleTrial<V, F: Scalar> {
    param: V,
    cost: F,
    violation: ViolationReport<F>,
}

struct FeasibleTrialTracker<V, F: Scalar> {
    tolerance: F,
    best: Option<FeasibleTrial<V, F>>,
}

impl<V, F: Scalar> Default for FeasibleTrialTracker<V, F> {
    fn default() -> Self {
        Self {
            tolerance: default_constraint_tolerance(),
            best: None,
        }
    }
}

impl<V, F> FeasibleTrialTracker<V, F>
where
    F: Scalar,
    V: Clone,
{
    fn consider(&mut self, param: &V, x: &[F], cost: F, constraints: &[F]) {
        if !cost.is_finite()
            || self.best.as_ref().is_some_and(|best| cost >= best.cost)
        {
            return;
        }

        let mut violation = F::zero();
        for &value in constraints {
            if !value.is_finite() || value > self.tolerance {
                return;
            }
            violation = violation.max(value);
        }
        if x.iter().any(|value| !value.is_finite()) {
            return;
        }

        let violation = ViolationReport::new(violation, ViolationMeasure::LInf);
        if let Some(best) = &mut self.best {
            best.param.clone_from(param);
            best.cost = cost;
            best.violation = violation;
        } else {
            self.best = Some(FeasibleTrial {
                param: param.clone(),
                cost,
                violation,
            });
        }
    }
}

/// Reuse the backend parameter buffer across callbacks and incumbent updates.
fn fill_into<V, F>(v: &mut V, slice: &[F])
where
    V: std::ops::IndexMut<usize, Output = F>,
    F: Copy,
{
    for (i, &x) in slice.iter().enumerate() {
        v[i] = x;
    }
}

fn evaluate_trial<P, V, F>(
    problem: &mut Problem<P>,
    param: &mut V,
    x: &[F],
    layout: &SetLayout,
    count: usize,
    feasible_trials: &mut FeasibleTrialTracker<V, F>,
) -> Result<(F, Vec<F>), ConstraintSolveError<P::Error>>
where
    F: Scalar,
    P: CostFunction<Param = V, Output = F> + crate::Constraints,
    P::Set: CobylaSet<P, V, F>,
    V: Clone + std::ops::IndexMut<usize, Output = F>,
{
    fill_into(param, x);
    let cost = problem.cost(param)?;
    let constraints = P::Set::values(problem, param, layout)?;
    if constraints.len() != count {
        return Err(invalid(ConstraintError::LayoutChanged));
    }
    feasible_trials.consider(param, x, cost, &constraints);
    Ok((cost, constraints))
}

fn publish<V, F>(
    work: &CobylaWork<F>,
    param: &mut V,
    state: &mut SelectedState<V, F>,
) where
    V: Clone + VectorLen + std::ops::IndexMut<usize, Output = F>,
    F: Scalar,
{
    let (x, cost, violation) = work.best_record_ref();
    let changed = state.current().is_none_or(|(previous, f, v)| {
        f != cost
            || v.value != violation
            || (0..x.len()).any(|i| previous[i] != x[i])
    });
    fill_into(param, x);
    state.replace_from(
        param,
        cost,
        ViolationReport::new(violation, ViolationMeasure::LInf)
            .with_transformation(ViolationTransformation::PrimaModeration),
    );
    if changed {
        state.select_current();
    }
}

impl<V, F> InitialState<V> for Cobyla<V, F>
where
    F: Scalar,
    V: Clone,
{
    type State = SelectedState<V, F>;
    fn seed(&self, x: &V) -> Self::State {
        SelectedState::new(x.clone())
    }
}

type CobylaStep<F, E> = Result<crate::SolverStep<F>, E>;

impl<V, F: Scalar> Cobyla<V, F> {
    fn init_with_layout<P>(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut SelectedState<V, F>,
        layout: &SetLayout,
        m: usize,
    ) -> Result<(), ConstraintSolveError<P::Error>>
    where
        P: CostFunction<Param = V, Output = F> + crate::Constraints,
        P::Set: CobylaSet<P, V, F>,
        V: Clone + VectorLen + std::ops::IndexMut<usize, Output = F>,
    {
        state.reset();
        self.work = None;
        self.evaluation_param = None;
        let n = state.param().vec_len();
        let mut param = state.param().clone();
        assert!(n >= 1, "Cobyla requires a non-empty start point");
        let x0: Vec<F> = (0..n).map(|i| state.param()[i]).collect();

        let (work, _, _) = {
            let feasible_trials = &mut self.feasible_trials;
            let mut eval = |x: &[F]| {
                evaluate_trial(
                    problem,
                    &mut param,
                    x,
                    layout,
                    m,
                    feasible_trials,
                )
            };
            CobylaWork::try_init(x0, m, self.rho_beg, self.rho_end, &mut eval)?
        };

        publish(&work, &mut param, state);
        self.evaluation_param = Some(param);
        self.work = Some(work);
        Ok(())
    }

    fn next_iter_with<P>(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut SelectedState<V, F>,
    ) -> CobylaStep<F, ConstraintSolveError<P::Error>>
    where
        P: CostFunction<Param = V, Output = F> + crate::Constraints,
        P::Set: CobylaSet<P, V, F>,
        V: Clone + VectorLen + std::ops::IndexMut<usize, Output = F>,
    {
        let layout = self
            .layout
            .as_ref()
            .expect("Cobyla::init prepares the constraint layout");
        let work = self
            .work
            .as_mut()
            .expect("Cobyla::init must run before next_iter");
        let m = work.num_constraints();
        let param = self
            .evaluation_param
            .as_mut()
            .expect("Cobyla::init seeds the evaluation buffer");

        let transition = {
            let feasible_trials = &mut self.feasible_trials;
            let mut eval = |x: &[F]| {
                evaluate_trial(problem, param, x, layout, m, feasible_trials)
            };
            work.step(&mut eval)?
        };
        publish(work, param, state);

        let reason = match transition {
            Transition::Converged => Some(Termination::custom(
                "cobyla.final_radius",
                "The algorithm completed its final trust-radius stage; this does not certify feasibility.",
                vec![crate::Measurement {
                    name: "final_radius".into(),
                    value: self.rho_end,
                }],
            )),
            Transition::Failed => Some(Termination::numerical_failure(
                "COBYLA could not produce a valid interpolation step.",
            )),
            Transition::Continue | Transition::RhoReduced => None,
        };
        Ok(crate::SolverStep::new(reason.is_none(), reason))
    }

    fn radius_termination(&self) -> Option<Termination<F>> {
        let tolerance = self.radius_tolerance?;
        let metric = self.rho()?;
        (metric.is_finite() && metric <= tolerance).then(|| {
            Termination::upper_bound(
                crate::ConvergenceTest::Radius,
                metric,
                tolerance,
                tolerance,
                None,
            )
        })
    }
}

impl<P, V, F> Solver<P, SelectedState<V, F>> for Cobyla<V, F>
where
    F: Scalar,
    P: CostFunction<Param = V, Output = F>,
    P: crate::Constraints,
    P::Set: CobylaSet<P, V, F>,
    V: Clone + VectorLen + std::ops::IndexMut<usize, Output = F>,
{
    type Error = ConstraintSolveError<P::Error>;
    fn init(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut SelectedState<V, F>,
    ) -> Result<crate::SolverInit<F>, Self::Error> {
        self.layout = None;
        self.feasible_trials.best = None;
        let layout = P::Set::layout(
            problem.inner().constraints(),
            state.param().vec_len(),
        )
        .map_err(invalid)?;
        let count = layout.folded_count().map_err(invalid)?;
        let result = self.init_with_layout(problem, state, &layout, count);
        self.layout = Some(layout);
        result.map(|()| crate::SolverInit::Ready)
    }
    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut SelectedState<V, F>,
    ) -> Result<crate::SolverStep<F>, Self::Error> {
        self.next_iter_with(problem, state)
    }
    fn check_convergence(
        &mut self,
        _: &Problem<P>,
        _state: &SelectedState<V, F>,
    ) -> Option<Termination<F>> {
        self.radius_termination()
    }
}
