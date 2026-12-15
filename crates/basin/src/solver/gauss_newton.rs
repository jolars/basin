use super::least_squares_diagnostics::{
    LeastSquaresCheck, LeastSquaresDiagnostics, LeastSquaresObservation, Trace,
};
use crate::core::convergence::default_gradient_infinity_tolerance;
use crate::core::inner::InitialState;
use crate::core::least_squares::evaluation::{Evaluation, NllsStep};
use crate::core::math::{
    GramMatrix, LinearSolveSpd, MatTransposeVec, NegInPlace, NormInfinity,
    NormSquared, Scalar, ScaledAdd,
};
use crate::core::problem::Problem;
use crate::core::solver::Solver;
use crate::core::state::{PointState, State};
use crate::core::termination::Termination;
use crate::{VectorIndex, VectorLen};

/// Pure Gauss-Newton solver for nonlinear least-squares problems
/// `min ½‖r(x)‖²`.
///
/// Wrap the raw problem in [`RobustLeastSquares`](crate::RobustLeastSquares)
/// to minimize a robust loss.
/// The adapter supplies the safeguarded Gauss–Newton model, and reported
/// costs and convergence use the robust objective and its gradient.
///
/// Each iteration solves the normal equations `(JᵀJ) δ = −Jᵀr` via
/// Cholesky on the Gram matrix `JᵀJ` and takes the full step
/// `x ← x + δ`. No damping, no line search; that's what
/// Levenberg-Marquardt is for. See Madsen, Nielsen, Tingleff (2004),
/// *Methods for Non-Linear Least Squares Problems*, §3.1.
///
/// For trust-region dogleg steps with the same model, use
/// [`TrustRegion::least_squares_with`](crate::TrustRegion::least_squares_with)
/// with [`Dogleg`](crate::Dogleg).
///
/// Analytic Jacobians can use
/// [changing residual rows](crate::Residual#changing-residual-rows).
///
/// **Cholesky-on-`JᵀJ` vs QR-on-`J`.** Cholesky on the Gram is the
/// simple path and the only one the
/// [`linalg`](crate::core::math) tier exposes today. It squares the
/// condition number of `J` and fails noisily on rank-deficient `J`;
/// see the [`solve_spd` failure path](#failure-modes) below. QR-on-`J`
/// is more numerically robust but adds a second factorization to the
/// linalg surface; deferred until a solver actually needs it. Pure GN
/// is the right vehicle for Cholesky: when `J` is so ill-conditioned
/// that QR matters in practice, you wanted LM (or TRF) anyway.
///
/// # Failure modes
///
/// - **Rank-deficient `J`** (`JᵀJ` not positive definite) → the
///   Cholesky inside [`LinearSolveSpd`] returns
///   [`NotPositiveDefinite`](crate::core::math::LinearSolveError::NotPositiveDefinite),
///   and the solver returns [`crate::TerminationCode::SolverFailed`]. This
///   is the *correct* behavior for pure GN; Powell's singular
///   function is the canonical example. Reach for Levenberg-Marquardt
///   when this fires.
/// - **Divergence on highly nonlinear or poorly initialized problems.**
///   No safeguard here either; pure GN trusts the linear model. Catch
///   this with a finite [`max_iter`](crate::Executor::max_iter)
///   on the executor and inspect the returned state and stopping reason.
///
/// # Convergence
///
/// The native first-order test is `‖Jᵀr‖_∞ ≤ tolerance`, configured by
/// [`with_absolute_gradient_infinity_tolerance`](Self::with_absolute_gradient_infinity_tolerance).
/// It defaults to `1e-8` for `f64` and `1e-6` for `f32`. Use `None` to disable
/// it or zero to test exact stationarity.
/// It reports [`crate::TerminationCode::SolverConverged`] before computing a step.
/// Optional observed cost and step checks are disabled by default and combine
/// with this test using OR. Execution budgets belong on the executor.
///
/// The least-squares gradient is `Jᵀr`. It is computed inside the solver;
/// [`PointState`] does not expose a [`GradientState`](crate::GradientState).
///
/// # Backends
///
/// Native arrays support `[F; N]` parameters and `[F; M]` residuals with a
/// supplied row-major `[[F; N]; M]` Jacobian, for `f32` and `f64` without
/// optional features. Use [`Self::new_with_gram`] for a rectangular Jacobian.
///
/// Fixed-size nalgebra fits can use `SVector<F, N>` parameters and
/// `SVector<F, M>` residuals with an analytic `SMatrix<F, M, N>` or a
/// finite-difference Jacobian with dynamic rows and `N` fixed columns.
/// With `DVector<F>` residuals, use `OMatrix<F, Dyn, Const<N>>` for
/// either analytic or finite-difference Jacobians.
/// For distinct Jacobian and Gram matrix types, use
/// [`Self::new_with_gram`] with `G = SMatrix<F, N, N>`.
///
/// LA-heavy: the default `Vec<f64>` backend (over the hand-rolled
/// [`DenseMatrix<f64>`](crate::DenseMatrix), via a pure-Rust Cholesky),
/// nalgebra (`DVector<f64>`/`DMatrix<f64>`), faer (`Col<f64>` /
/// `Mat<f64>`), and ndarray (`Array1<f64>`/`Array2<f64>`), plus the
/// nalgebra-sparse and faer-sparse matrices.
/// All support `f32` and `f64`; use `GaussNewton::default()` for `f32`.
/// Robust objectives additionally require
/// [`ScaleRowsInPlace`](crate::ScaleRowsInPlace) on custom Jacobian types.
///
/// # State convention
///
/// For an ordinary residual problem, `state.cost` carries the LM convention
/// `½‖r‖²`, derived from the
/// residual the solver computes itself. The bound on `P` is
/// [`Residual`](crate::Residual) + [`Jacobian`](crate::Jacobian), not
/// [`CostFunction`](crate::core::problem::CostFunction);
/// problems whose user-facing `cost()` uses an unscaled `Σ rᵢ²` form
/// (e.g. Rosenbrock-as-residuals) will see `state.current_record().unwrap().cost.unwrap()` differ from
/// `problem.cost(state.param())` by a factor of two. Both go to zero
/// at the optimum, so cost-based termination criteria are unaffected.
///
/// # Benchmarks
///
/// [Gauss–Newton comparison against argmin](https://basin.rs/guide/solvers/nonlinear-least-squares/gauss-newton/#benchmarks)
///
/// [Sparse Gauss–Newton backend benchmark](https://basin.rs/guide/benchmarks/backends/#gaussnewton)
///
/// # Checkpoints
///
/// With `serde`, [exact checkpoints](crate::Checkpoint) preserve convergence
/// settings and the current residual and Jacobian caches. The scalar, residual,
/// Jacobian, and checkpoint state types must support Serde. Trial diagnostics
/// and reusable evaluation buffers are omitted.
///
/// # Examples
///
/// Identical setup to [`LevenbergMarquardt`](crate::LevenbergMarquardt):
/// implement `Residual` + `Jacobian`, then drive a `PointState` through
/// the `Executor`, swapping `LevenbergMarquardt::new()` for
/// `GaussNewton::new()`.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound(
        serialize = "F: serde::Serialize, R: serde::Serialize, M: serde::Serialize",
        deserialize = "F: serde::Deserialize<'de>, R: serde::Deserialize<'de>, M: serde::Deserialize<'de>"
    ))
)]
pub struct GaussNewton<V, M, F: Scalar = f64, R = V, G = M> {
    tol_grad: Option<F>,

    // Residual and Jacobian caches across iterations. `r_cache` is set
    // to `r(x_new)` after the full GN step and reused at the top of the
    // next iter. `j_cache` is set only by `init` (init's `J(x₀)` is
    // reused for iter 0); after a step `J` is at the old iterate and
    // is dropped.
    r_cache: Option<R>,
    j_cache: Option<M>,
    #[cfg_attr(feature = "serde", serde(skip))]
    jacobian_buffer: Option<M>,
    model_r_cache: Option<R>,
    #[cfg_attr(feature = "serde", serde(skip))]
    gram: std::marker::PhantomData<G>,
    failed: bool,
    #[cfg_attr(feature = "serde", serde(skip))]
    trace: Option<Trace<F>>,
    #[cfg_attr(feature = "serde", serde(skip))]
    trace_vector: Option<fn(&V) -> Vec<F>>,
}

impl<V, M: Clone, F: Scalar, R: Clone, G> Clone for GaussNewton<V, M, F, R, G> {
    fn clone(&self) -> Self {
        Self {
            tol_grad: self.tol_grad,
            r_cache: self.r_cache.clone(),
            j_cache: self.j_cache.clone(),
            jacobian_buffer: self.jacobian_buffer.clone(),
            model_r_cache: self.model_r_cache.clone(),
            gram: self.gram,
            failed: self.failed,
            trace: self.trace.clone(),
            trace_vector: self.trace_vector,
        }
    }
}

impl<V, M, F: Scalar, R, G> LeastSquaresDiagnostics<F>
    for GaussNewton<V, M, F, R, G>
{
    fn least_squares_observations(&self) -> &[LeastSquaresObservation<F>] {
        self.trace.as_ref().map_or(&[], |trace| &trace.observations)
    }
}

impl<V, M, F: Scalar, R> Default for GaussNewton<V, M, F, R> {
    fn default() -> Self {
        Self::new_with_gram()
    }
}

impl<V, M, F: Scalar, R, G> GaussNewton<V, M, F, R, G> {
    /// Construct the solver with an explicitly selected Gram matrix type `G`.
    ///
    /// Use this when the Jacobian and Gram matrix have different types.
    pub fn new_with_gram() -> Self {
        Self {
            tol_grad: Some(default_gradient_infinity_tolerance()),
            r_cache: None,
            j_cache: None,
            jacobian_buffer: None,
            model_r_cache: None,
            gram: std::marker::PhantomData,
            failed: false,
            trace: None,
            trace_vector: None,
        }
    }
}

impl<V, M, R> GaussNewton<V, M, f64, R> {
    /// Pure Gauss-Newton with the default first-order optimality
    /// tolerance.
    pub fn new() -> Self {
        Self::default()
    }
}

impl<V, M, F: Scalar, R, G> GaussNewton<V, M, F, R, G> {
    /// Enable native model, Cholesky, and full-step observations.
    ///
    /// Recording is disabled by default and performs no problem callbacks.
    /// Fresh initialization resets the sequence. In-memory checkpoints retain
    /// recording settings and observations. Deserializing a checkpoint disables
    /// recording.
    /// A full step has no decrease-based acceptance test. Its publication and
    /// independent quality must be checked separately from its dispatch.
    pub fn with_trial_diagnostics(mut self, enabled: bool) -> Self
    where
        V: VectorLen + VectorIndex<F>,
    {
        self.trace = enabled.then(Trace::default);
        self.trace_vector = enabled.then_some(|v: &V| {
            (0..v.vec_len()).map(|i| v.get_scalar(i)).collect()
        });
        self
    }

    /// Configure the infinity norm of J-transpose times residual.
    ///
    /// `None` disables the test; zero requests an exact-zero threshold.
    /// Values must be finite and nonnegative. Enabled tests combine with OR;
    /// each model-based test retains its internal conjunction and observation stage.
    /// Repeated calls replace this setting. Existing solver defaults are retained.
    pub fn with_absolute_gradient_infinity_tolerance(
        mut self,
        value: impl Into<Option<F>>,
    ) -> Self {
        self.tol_grad = crate::core::convergence::optional_tolerance(value);
        self
    }
}

impl<V, M, F, R, G> InitialState<V> for GaussNewton<V, M, F, R, G>
where
    F: Scalar,
    V: Clone,
{
    type State = PointState<V, F>;
    fn seed(&self, x: &V) -> Self::State {
        PointState::new(x.clone())
    }
}

impl<P, V, M, F, E, R, G> Solver<P, PointState<V, F>>
    for GaussNewton<V, M, F, R, G>
where
    F: Scalar,
    Problem<P>: Evaluation<V, M, F, R, Error = E>,
    V: ScaledAdd<F> + NormSquared<F> + NormInfinity<F> + NegInPlace + Clone,
    R: NormSquared<F> + Clone,
    M: GramMatrix<G> + MatTransposeVec<V, R>,
    G: LinearSolveSpd<V>,
{
    type Error = E;
    fn init(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut PointState<V, F>,
    ) -> Result<crate::SolverInit<F>, Self::Error> {
        self.init_evaluated(problem, state)
            .map(|()| crate::SolverInit::Ready)
    }
    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut PointState<V, F>,
    ) -> Result<crate::SolverStep<F>, Self::Error> {
        self.next_evaluated(problem, state)
    }
}

impl<V, M, F: Scalar, R, G> GaussNewton<V, M, F, R, G>
where
    V: ScaledAdd<F> + NormSquared<F> + NormInfinity<F> + NegInPlace + Clone,
    R: NormSquared<F> + Clone,
    M: GramMatrix<G> + MatTransposeVec<V, R>,
    G: LinearSolveSpd<V>,
{
    fn init_evaluated<E: Evaluation<V, M, F, R>>(
        &mut self,
        problem: &mut E,
        state: &mut PointState<V, F>,
    ) -> Result<(), E::Error> {
        state.reset();
        if let Some(trace) = &mut self.trace {
            trace.reset();
        }
        // Seed cost so iter-0 termination criteria see a populated
        // state. Both `r(x₀)` and `J(x₀)` are stashed so the first
        // `next_iter` doesn't re-evaluate them at the same point.
        self.failed = false;
        let residual = self.r_cache.take();
        let jacobian =
            self.j_cache.take().or_else(|| self.jacobian_buffer.take());
        self.model_r_cache = None;
        let (r, j) = problem.residual_and_jacobian_reusing(
            state.param(),
            residual,
            jacobian,
        )?;
        state.set_current_cost(
            problem.cost(&r, |r| F::from_f64(0.5).unwrap() * r.norm_squared()),
        );
        let Some((model_r, j)) = problem.model(&r, j) else {
            self.failed = true;
            if let Some(trace) = &mut self.trace {
                trace.event(
                    state.current_record().unwrap().cost.unwrap(),
                    "construction",
                    "invalid_model",
                );
            }
            return Ok(());
        };
        self.r_cache = Some(r);
        self.j_cache = Some(j);
        self.model_r_cache = model_r;
        Ok(())
    }

    fn next_evaluated<E: Evaluation<V, M, F, R>>(
        &mut self,
        problem: &mut E,
        state: &mut PointState<V, F>,
    ) -> NllsStep<F, E::Error> {
        if let Some(trace) = &mut self.trace {
            trace.clear();
        }
        if self.failed {
            if let Some(trace) = &mut self.trace {
                trace.event(
                    state.current_record().unwrap().cost.unwrap(),
                    "construction",
                    "invalid_model",
                );
            }
            return Ok(crate::SolverStep::stopped(
                Termination::numerical_failure(
                    "Gauss-Newton could not initialize a finite residual model.",
                ),
            ));
        }
        let r = match self.r_cache.take() {
            Some(r) => r,
            None => problem.residual(state.param())?,
        };
        let (model_r, j) = match self.j_cache.take() {
            Some(j) => (self.model_r_cache.take(), j),
            None => {
                let j = problem.jacobian_reusing(
                    state.param(),
                    self.jacobian_buffer.take(),
                )?;
                let Some(model) = problem.model(&r, j) else {
                    self.failed = true;
                    if let Some(trace) = &mut self.trace {
                        trace.event(
                            state.current_record().unwrap().cost.unwrap(),
                            "construction",
                            "invalid_model",
                        );
                    }
                    return Ok(crate::SolverStep::stopped(
                        Termination::numerical_failure(
                            "Gauss-Newton could not construct the residual model at the current point.",
                        ),
                    ));
                };
                model
            }
        };

        // The corrected model preserves the objective gradient, so the same
        // first-order optimality test applies to ordinary and robust losses.
        let g = j.mat_transpose_vec(model_r.as_ref().unwrap_or(&r));
        if !problem.valid_vector(&g) {
            self.failed = true;
            if let Some(trace) = &mut self.trace {
                let index = trace.event(
                    state.current_record().unwrap().cost.unwrap(),
                    "construction",
                    "invalid_gradient",
                );
                trace.observations[index].gradient =
                    self.trace_vector.unwrap()(&g);
            }
            return Ok(crate::SolverStep::stopped(
                Termination::numerical_failure(
                    "The Gauss-Newton model gradient is invalid.",
                ),
            ));
        }
        let gradient_check = self
            .tol_grad
            .map(|tolerance| (g.norm_infinity(), tolerance));
        let traced_gradient = self.trace_vector.map(|capture| capture(&g));
        if let Some(trace) = &mut self.trace {
            let mut row = LeastSquaresObservation::model(
                state.current_record().unwrap().cost.unwrap(),
            );
            row.gradient = traced_gradient.as_ref().unwrap().clone();
            row.checks.push(LeastSquaresCheck {
                name: "absolute_gradient",
                tolerance: self.tol_grad,
                passed: gradient_check
                    .map(|(norm, tolerance)| norm <= tolerance),
                evidence: gradient_check.map(|(value, tolerance)| {
                    crate::ConvergenceEvidence::UpperBound {
                        value,
                        bound: tolerance,
                        tolerance,
                        reference: None,
                    }
                }),
            });
            trace.push(row);
        }
        if let Some((gradient_norm, tolerance)) =
            gradient_check.filter(|(norm, tolerance)| norm <= tolerance)
        {
            self.r_cache = Some(r);
            self.j_cache = Some(j);
            self.model_r_cache = model_r;
            return Ok(crate::SolverStep::stopped(Termination::upper_bound(
                crate::ConvergenceTest::AbsoluteGradientInfinity,
                gradient_norm,
                tolerance,
                tolerance,
                None,
            )));
        }

        // Solve (JᵀJ) δ = −Jᵀr. Cholesky failure means JᵀJ is not
        // positive definite. The factorization can reuse the Gram matrix and
        // the right-hand side because this step needs each only once.
        let gram = j.gram();
        let mut neg_g = g;
        neg_g.neg_in_place();
        let solved = gram.solve_spd_owned(neg_g);
        if let Some(trace) = &mut self.trace {
            let mut row = LeastSquaresObservation::model(
                state.current_record().unwrap().cost.unwrap(),
            );
            row.event = "subproblem";
            row.outcome = Some(if solved.is_ok() {
                "solved"
            } else {
                "factorization_failed"
            });
            row.model_solves = 1;
            row.gradient = traced_gradient.as_ref().unwrap().clone();
            if let Ok(delta) = &solved {
                row.step = self.trace_vector.unwrap()(delta);
                row.step_norm = Some(delta.norm_squared().sqrt());
            }
            trace.push(row);
        }
        let delta = match solved {
            Ok(d) => d,
            Err(_) => {
                // State unchanged on Cholesky failure; restore caches
                // for any subsequent reuse (e.g. via `InnerExecutor`).
                self.r_cache = Some(r);
                self.j_cache = Some(j);
                self.model_r_cache = model_r;
                return Ok(crate::SolverStep::stopped(
                    Termination::numerical_failure(
                        "The Gauss-Newton normal-equation Cholesky solve failed.",
                    ),
                ));
            }
        };

        // Full GN step. Refresh state.cost from a fresh residual so the
        // post-iteration state is consistent (Solver contract); stash
        // that residual so the next iter reuses it without re-eval.
        // `J(x_new)` is not computed, so `j_cache` stays empty.
        let trial = self.trace.as_mut().map(|trace| {
            let mut row = LeastSquaresObservation::model(
                state.current_record().unwrap().cost.unwrap(),
            );
            row.event = "trial";
            row.outcome = Some("callback_pending");
            row.trial = true;
            row.step = self.trace_vector.unwrap()(&delta);
            row.gradient = traced_gradient.unwrap();
            row.step_norm = Some(delta.norm_squared().sqrt());
            row.predicted_reduction = Some(
                -row.gradient
                    .iter()
                    .zip(&row.step)
                    .fold(F::zero(), |sum, (g, d)| sum + *g * *d)
                    / F::from_f64(2.).unwrap(),
            );
            trace.push(row)
        });
        let mut param = delta;
        param.scaled_add(F::one(), state.param());
        let mut r_new = r;
        problem.residual_into(&param, &mut r_new).inspect_err(|_| {
            if let Some(index) = trial {
                self.trace.as_mut().unwrap().observations[index].outcome =
                    Some("callback_failed");
            }
        })?;
        let trial_cost = problem
            .cost(&r_new, |r| F::from_f64(0.5).unwrap() * r.norm_squared());
        if let Some(index) = trial {
            let row = &mut self.trace.as_mut().unwrap().observations[index];
            row.outcome = Some("unconditional_full_step");
            row.trial_cost = Some(trial_cost);
            row.actual_reduction = Some(row.base_cost - trial_cost);
            row.accepted = Some(true);
        }
        self.jacobian_buffer = Some(j);
        state.replace(param, trial_cost);
        self.r_cache = Some(r_new);
        self.j_cache = None;

        let failed = E::ROBUST
            && !state.current_record().unwrap().cost.unwrap().is_finite();
        self.failed = failed;
        Ok({
            let termination = failed.then(|| Termination::numerical_failure("Gauss-Newton trial produced a non-finite robust objective."));
            crate::SolverStep::new(termination.is_none(), termination)
        })
    }
}
