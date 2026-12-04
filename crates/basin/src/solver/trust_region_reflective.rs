//! Dense trust-region-reflective nonlinear least squares.
use super::least_squares_diagnostics::{
    LeastSquaresCheck, LeastSquaresDiagnostics, LeastSquaresObservation, Trace,
};
use crate::EvaluationBuffers;
use crate::core::convergence::default_gradient_infinity_tolerance;

#[cfg(test)]
mod accounting;
mod step;

use crate::core::constraint::evaluation::BoxProblem;
use crate::core::convergence::{
    NativeConvergenceDiagnostics, NativeConvergenceTest,
};
use crate::core::inner::InitialState;
use crate::core::least_squares::evaluation::{BoundedEvaluation, NllsStep};
use crate::core::math::dense_svd::{TrustRegionSubproblem, norm};
use crate::core::math::{MatrixIndex, Scalar, VectorIndex, VectorLen};
use crate::core::problem::{Jacobian, Problem, Residual};
use crate::core::solver::Solver;
use crate::core::state::{PointState, State};
use crate::core::termination::Termination;
use crate::{LossFunction, RobustLeastSquares, ScaleRowsInPlace};
use step::{Model, interior, number, update_radius};

/// Trust-region-reflective minimization of `½‖r(x)‖²` with box bounds.
///
/// This dense variant uses Coleman–Li scaling, an explicit trust-region
/// radius, a rank-aware SVD subproblem solve, and selection among a truncated
/// trust-region step, a first-boundary reflection, and a scaled-gradient step.
/// [`BoundedLevenbergMarquardt`](crate::BoundedLevenbergMarquardt) uses
/// bounded LM instead, with sparse and downstream-backend support.
///
/// Wrap the raw problem in [`RobustLeastSquares`] to minimize a robust loss.
/// The adapter supplies the safeguarded Gauss–Newton model. Reported costs,
/// actual reductions, and Coleman–Li scaling use the robust objective and
/// its gradient.
///
/// # Algorithm
///
/// For `g = Jᵀr`, let `v[i]` be the distance to the upper bound when `g[i] < 0`,
/// to the lower bound when `g[i] > 0`, and one when that side is unbounded or
/// the gradient is zero. With `d = sqrt(v)` and `c = g ⊙ dv`, solve
/// `min_h g_hᵀh + ½‖J diag(d) h‖² + ½∑ c[i] h[i]²`, `‖h‖ ≤ radius`,
/// where `g_h = d ⊙ g` and the original step is `d ⊙ h`.
///
/// A thin SVD solves the augmented model `[J diag(d); diag(sqrt(c))]`.
/// Faer matrices with at least four free coordinates use faer's thin SVD.
/// Nalgebra matrices with at least six free coordinates use nalgebra's
/// pure-Rust thin SVD.
/// With the corresponding `nalgebra_v0_XX-lapack` feature, Basin first tries
/// LAPACK's economy-size SVD when the augmented matrix has at least 32
/// columns and at least five rows per column.
/// With the corresponding `ndarray_v0_XX-blas` feature, Basin first tries
/// LAPACK's economy-size SVD for augmented matrices with at least 16 columns,
/// or at least eight columns and six rows per column.
/// On the portable path, augmented matrices with at least twelve free columns
/// and four rows per column first try Householder QR. The reflectors transform
/// the augmented residual, and a one-sided Jacobi SVD factors the triangular
/// matrix. Smaller models and failed or nearly rank-deficient reductions use
/// Jacobi SVD directly, with a limit of 100 sweeps. The default rank cutoff
/// uses the original augmented dimensions.
///
/// Portable and faer SVDs run serially by default. On native builds with
/// the `parallel` feature, call `with_parallel(true)` to use the active
/// Rayon pool for large portable SVDs and faer SVDs. A portable parallel
/// attempt that reaches the sweep limit restarts serially. Linked LAPACK
/// providers manage their own threads.
///
/// The minimum-norm Gauss–Newton step is used when it fits; otherwise a
/// safeguarded secular solve places the step on the trust-region boundary
/// (relative radius accuracy `0.01`). The factorization is reused on rejection.
/// Storage is `O(mn + n²)`; this is intended for small and medium dense problems.
/// No sparse, LSMR, or large-scale subspace path is provided.
///
/// Candidate selection and radius updates follow SciPy's dense TRF variant.
/// Finite objective decreases are accepted. The ratio uses ordinary actual
/// objective reduction and the Coleman–Li model prediction, unlike the
/// curvature-corrected actual reduction in the original paper and Basin's
/// `BoundedLevenbergMarquardt`. Ratios below `0.25` shrink the radius to one
/// quarter of the scaled step norm; ratios above `0.75` double it when the
/// step exceeds `0.95` of the old radius. The interior factor is
/// `max(0.995, 1 - ‖v ⊙ g‖∞)`.
///
/// # Bounds and failure behavior
///
/// Supply [`Residual`], [`Jacobian`], and [`BoxBounds`](crate::BoxBounds). The solver never
/// calls the raw problem's `CostFunction::cost`; state cost is `½‖r‖²` for an
/// ordinary residual problem, or the chosen robust objective. Use
/// [`crate::BoundedFiniteDiff`] when numerical Jacobians must respect bounds.
/// Residual dimensions and bounds must remain fixed during a solve.
///
/// Finite initial parameters are projected strictly inside each free interval.
/// Finite equal bounds fix a coordinate, which is eliminated internally.
/// All-fixed problems evaluate the residual once and finish without a Jacobian.
/// Signed infinite bounds are supported. Invalid shapes, reversed or NaN bounds,
/// non-finite initial parameters, and invalid settings panic.
///
/// Non-finite trial residuals cause rejection and radius contraction. Invalid
/// initial evaluations or derivatives, failed factorizations,
/// exhausted inner attempts, or other numerical breakdowns report
/// [`crate::TerminationCode::SolverFailed`]. After a finite equal-cost rejection,
/// a contracted trial that changes no parameter in floating-point arithmetic
/// reports [`crate::TerminationCode::NumericalNoProgress`] at the last accepted
/// point. This safeguard does not establish stationarity or solution accuracy.
/// A free interval without a representable interior fails before any callback.
/// User errors propagate unchanged.
///
/// # Convergence and lifecycle
///
/// The native test is `max |v ⊙ Jᵀr| ≤ tolerance` over free coordinates,
/// evaluated at the initial point and after accepted steps. The default is
/// `1e-8` for `f64` and `1e-6` for `f32`. Use `None` to disable it or zero
/// to require exact stationarity. Optional
/// observed cost and step tests are disabled by default and combine with OR.
/// Those tests inspect accepted iterates, not rejected inner trials. The
/// numerical no-progress safeguard operates independently of these tolerances.
///
/// The native gradient scaling accounts for bounds; its absolute threshold
/// is still sensitive to residual and parameter units. Tune it for the
/// problem's scale. [`with_relative_cost_change_tolerance`](Self::with_relative_cost_change_tolerance)
/// and [`with_relative_iterate_change_tolerance`](Self::with_relative_iterate_change_tolerance)
/// enable additional observed checks, without replacing the gradient check
/// or establishing solution accuracy when progress stalls.
///
/// Execution budgets belong on [`crate::Executor`]. All-fixed successful
/// termination is structural and does not depend on a tolerance.
/// Use [`Executor::run_with_solver`](crate::Executor::run_with_solver) and
/// [`OptimizationResultWithSolver::native_convergence_tests`](crate::OptimizationResultWithSolver::native_convergence_tests)
/// to distinguish scaled-gradient convergence from an all-fixed problem.
///
/// [`PointState`] publishes matching parameters and cost. Residuals, derivatives,
/// and the radius are solver-owned. Fresh runs reset them; exact solver/state
/// continuation retains them. Rejected trials reuse the current Jacobian, and
/// every accepted point has a freshly evaluated Jacobian before publication.
/// Trial evaluations use [`Residual::residual_into`], reusing a native backend
/// buffer within each iteration's rejection loop. Native buffer allocation
/// between iterations and the dense model's own allocations remain separate.
///
/// # Backends
///
/// Native arrays support `[F; N]` parameters and `[F; M]` residuals with
/// analytic `[[F; N]; M]` Jacobians or Jacobians from
/// [`FiniteDiff::with_array_jacobian`](crate::FiniteDiff::with_array_jacobian),
/// for both `f32` and `f64` without optional features.
///
/// Fixed-size nalgebra fits can use `SVector<F, N>` parameters and
/// `SVector<F, M>` residuals with an analytic `SMatrix<F, M, N>` or a
/// finite-difference Jacobian with dynamic rows and `N` fixed columns.
/// With `DVector<F>` residuals, use `OMatrix<F, Dyn, Const<N>>` for
/// either analytic or finite-difference Jacobians.
///
/// `Vec<F>`/`DenseMatrix<F>`, nalgebra `DVector<F>`/`DMatrix<F>`, ndarray
/// `Array1<F>`/`Array2<F>`, and faer `Col<F>`/`Mat<F>`, for `f32` and `f64`.
/// All use [`MatrixIndex`] to read the Jacobian. Faer's thin SVD is available
/// under each supported faer version feature. The default `Vec` path uses
/// the portable factorization without optional features.
/// For ndarray, `ndarray-blas` enables LAPACK SVD for the current supported
/// release. The versioned BLAS features enable it for their respective
/// releases and require a linked LP64 BLAS/LAPACK provider.
/// Sparse Jacobians are not supported. Custom dense types can implement
/// `MatrixIndex`, `VectorIndex`, and `VectorLen`.
/// Robust objectives additionally require [`ScaleRowsInPlace`] on custom
/// Jacobian types.
///
/// # References
///
/// - M. A. Branch, T. F. Coleman, and Y. Li (1999), "A Subspace, Interior, and
///   Conjugate Gradient Method for Large-Scale Bound-Constrained Minimization
///   Problems", *SIAM Journal on Scientific Computing* 21(1), 1–23.
///   <https://doi.org/10.1137/S1064827595289108>.
/// - J. J. Moré (1978), "The Levenberg-Marquardt Algorithm: Implementation and
///   Theory", *Numerical Analysis*, LN Mathematics 630, 105–116.
///   <https://doi.org/10.1007/BFb0067700>.
/// - Reference comparisons use [SciPy 1.16.2's dense TRF](https://github.com/scipy/scipy/blob/v1.16.2/scipy/optimize/_lsq/trf.py)
///   (BSD-3-Clause). Fixed-coordinate elimination and minimum-norm interior
///   steps for deficient rank are Basin extensions; trajectories need not agree.
///
/// # Examples
///
/// ```
/// use basin::{CostFunction, DenseMatrix, Executor, Jacobian,
///     Residual, TrustRegionReflective};
/// use std::convert::Infallible;
/// struct Fit { lower: Vec<f64>, upper: Vec<f64> }
/// impl basin::Constraints for Fit  {
///     type Set = basin::ConstraintSet<basin::BoxBounds<Vec<f64>>>;
///     fn constraints(&self) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> { basin::ConstraintSet::new().with_bounds(basin::BoxBounds::new(Some(&self.lower), Some(&self.upper))) }
/// }
/// impl CostFunction for Fit {
///     type Param = Vec<f64>;
///     type Output = f64;
///     type Error = Infallible;
///     fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
///         Ok(0.5 * (x[0] - 2.0).powi(2))
///     }
/// }
/// impl Residual for Fit {
///     type Param = Vec<f64>;
///     type Output = Vec<f64>;
///     type Error = Infallible;
///     fn residual(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
///         Ok(vec![x[0] - 2.0])
///     }
/// }
/// impl Jacobian for Fit {
///     type Jacobian = DenseMatrix;
///     fn jacobian(&self, _: &Vec<f64>) -> Result<DenseMatrix, Infallible> {
///         Ok(DenseMatrix::from_row_slice(1, 1, &[1.0]))
///     }
/// }
///
/// let problem = Fit { lower: vec![0.0], upper: vec![1.0] };
/// let result = Executor::from_start(problem, TrustRegionReflective::new(),
///     vec![0.5]).max_iter(100).run().unwrap();
/// assert!((result.param()[0] - 1.0).abs() < 1e-7);
/// ```
#[derive(Clone, Debug)]
pub struct TrustRegionReflective<
    F: Scalar = f64,
    R = Vec<F>,
    M = crate::DenseMatrix<F>,
> {
    gradient_tolerance: Option<F>,
    initial_radius: Option<F>,
    rank_tolerance: Option<F>,
    max_inner_attempts: usize,
    max_subproblem_iterations: usize,
    parallel: bool,
    work: Option<Work<F>>,
    native_convergence: Vec<NativeConvergenceTest>,
    trace: Option<Trace<F>>,
    workspace: EvaluationBuffers<R, M>,
}

impl<F: Scalar, R, M> NativeConvergenceDiagnostics
    for TrustRegionReflective<F, R, M>
{
    fn native_convergence_tests(&self) -> &[NativeConvergenceTest] {
        &self.native_convergence
    }
}

impl<F: Scalar, R, M> LeastSquaresDiagnostics<F>
    for TrustRegionReflective<F, R, M>
{
    fn least_squares_observations(&self) -> &[LeastSquaresObservation<F>] {
        self.trace.as_ref().map_or(&[], |trace| &trace.observations)
    }
}

impl<F: Scalar, R, M> Default for TrustRegionReflective<F, R, M> {
    fn default() -> Self {
        TrustRegionReflective::new()
    }
}

impl<F: Scalar> TrustRegionReflective<F> {
    /// Construct the dense reflective solver with automatic initial radius,
    /// automatic rank cutoff, default scaled gradient tolerance, and both limits 50.
    pub fn new<R, M>() -> TrustRegionReflective<F, R, M> {
        TrustRegionReflective {
            gradient_tolerance: Some(default_gradient_infinity_tolerance()),
            initial_radius: None,
            rank_tolerance: None,
            max_inner_attempts: 50,
            max_subproblem_iterations: 50,
            parallel: false,
            work: None,
            native_convergence: Vec::new(),
            trace: None,
            workspace: EvaluationBuffers::default(),
        }
    }
}

impl<F: Scalar, R, M> TrustRegionReflective<F, R, M> {
    /// Toggle Rayon parallelism for portable and faer SVDs (default `false`).
    ///
    /// Available on native builds with the `parallel` Cargo feature.
    /// Problem callbacks run on the calling thread.
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    pub fn with_parallel(mut self, enabled: bool) -> Self {
        self.parallel = enabled;
        self
    }

    /// Enable native model and trial observations (disabled by default).
    ///
    /// Recording adds allocations but no problem evaluations. Fresh runs reset
    /// observations; exact continuation preserves their sequence. Model checks
    /// occur at boundaries, and trial batches can include multiple rejections.
    pub fn with_trial_diagnostics(mut self, enabled: bool) -> Self {
        self.trace = enabled.then(Trace::default);
        self
    }

    /// Set `max |v ⊙ Jᵀr|` tolerance over free coordinates.
    /// `None` disables the test; zero means exact zero. Values must be finite
    /// and nonnegative. Enabled convergence checks combine with OR.
    pub fn with_absolute_scaled_gradient_tolerance(
        mut self,
        value: impl Into<Option<F>>,
    ) -> Self {
        self.gradient_tolerance =
            crate::core::convergence::optional_tolerance(value);
        self
    }

    /// Set a finite positive initial scaled radius. `None` restores automatic
    /// `‖x / sqrt(v)‖₂` initialization, with one substituted when it is zero.
    pub fn with_initial_radius(mut self, value: impl Into<Option<F>>) -> Self {
        let value = value.into();
        assert!(
            value.is_none_or(|r| r.is_finite() && r > F::zero()),
            "initial radius must be finite and positive"
        );
        self.initial_radius = value;
        self
    }

    /// Set the relative singular-value cutoff in `[0, 1)`. Zero discards only
    /// exact zeros. `None` uses `epsilon * max(rows, columns)` of the augmented
    /// free-coordinate matrix. This is a rank safeguard, not a stopping test.
    pub fn with_rank_tolerance(mut self, value: impl Into<Option<F>>) -> Self {
        let value = value.into();
        assert!(
            value.is_none_or(|r| r.is_finite()
                && r >= F::zero()
                && r < F::one()),
            "rank tolerance must be finite and in [0, 1)"
        );
        self.rank_tolerance = value;
        self
    }

    /// Set the positive maximum number of trial attempts per accepted step
    /// (default 50). Exhaustion reports `SolverFailed` at the unchanged point.
    pub fn with_max_inner_attempts(mut self, value: usize) -> Self {
        assert!(value > 0, "inner attempt limit must be positive");
        self.max_inner_attempts = value;
        self
    }

    /// Set the positive secular-equation iteration limit (default 50).
    /// Failure to reach relative radius accuracy `0.01` reports `SolverFailed`.
    pub fn with_max_subproblem_iterations(mut self, value: usize) -> Self {
        assert!(value > 0, "subproblem iteration limit must be positive");
        self.max_subproblem_iterations = value;
        self
    }
}

impl<V: Clone, F: Scalar, R, M> InitialState<V>
    for TrustRegionReflective<F, R, M>
{
    type State = PointState<V, F>;
    fn seed(&self, x: &V) -> Self::State {
        PointState::new(x.clone())
    }
}

#[derive(Clone, Debug)]
struct Work<F> {
    free: Vec<usize>,
    lower: Vec<F>,
    upper: Vec<F>,
    residual: Vec<F>,
    jacobian: Vec<F>,
    gradient: Vec<F>,
    optimality: F,
    radius: F,
    equal_cost_rejection: bool,
    failed: bool,
}

fn vector<V: VectorIndex<F> + VectorLen, F: Scalar>(v: &V) -> Vec<F> {
    (0..v.vec_len()).map(|i| v.get_scalar(i)).collect()
}

fn jacobian<M: MatrixIndex<F>, F: Scalar>(
    j: &M,
    rows: usize,
    cols: usize,
    free: &[usize],
) -> Option<Vec<F>> {
    assert_eq!(
        j.matrix_rows(),
        rows,
        "Jacobian row count must equal residual count"
    );
    assert_eq!(
        j.matrix_cols(),
        cols,
        "Jacobian column count must equal parameter count"
    );
    if (0..rows).any(|i| (0..cols).any(|k| !j.matrix_entry(i, k).is_finite())) {
        return None;
    }
    Some(
        (0..rows)
            .flat_map(|i| free.iter().map(move |&k| j.matrix_entry(i, k)))
            .collect(),
    )
}

fn cost<F: Scalar>(r: &[F]) -> F {
    let length = norm(r);
    number::<F>(0.5) * length * length
}

impl<F: Scalar> Work<F> {
    fn model<V: VectorIndex<F>>(&mut self, x: &V) -> Option<Model<F>> {
        let n = self.free.len();
        let mut model = Model {
            j: self.jacobian.clone(),
            g: vec![F::zero(); n],
            c: vec![F::zero(); n],
            d: vec![F::one(); n],
        };
        self.optimality = F::zero();
        for i in 0..n {
            let g = self.gradient[i];
            let x = x.get_scalar(self.free[i]);
            let v = if g < F::zero() && self.upper[i].is_finite() {
                self.upper[i] - x
            } else if g > F::zero() && self.lower[i].is_finite() {
                x - self.lower[i]
            } else {
                F::one()
            };
            model.c[i] = if (g < F::zero() && self.upper[i].is_finite())
                || (g > F::zero() && self.lower[i].is_finite())
            {
                g.abs()
            } else {
                F::zero()
            };
            model.d[i] = v.sqrt();
            model.g[i] = model.d[i] * g;
            let optimality = v * g.abs();
            if !v.is_finite() || v <= F::zero() || !optimality.is_finite() {
                return None;
            }
            self.optimality = self.optimality.max(optimality);
            for row in model.j.chunks_mut(n) {
                row[i] = row[i] * model.d[i];
            }
        }
        model
            .j
            .iter()
            .chain(&model.g)
            .all(|x| x.is_finite())
            .then_some(model)
    }

    fn update_gradient(&mut self) -> bool {
        let n = self.free.len();
        self.gradient = (0..n)
            .map(|i| {
                self.residual
                    .iter()
                    .enumerate()
                    .map(|(row, &r)| self.jacobian[row * n + i] * r)
                    .sum()
            })
            .collect();
        self.gradient.iter().all(|x| x.is_finite())
    }
}

impl<P, V, F, M, R> Solver<P, PointState<V, F>>
    for TrustRegionReflective<F, R, M>
where
    F: Scalar,
    P: Residual<Param = V, Output = R>
        + Jacobian<Jacobian = M>
        + BoxProblem<Param = V>,
    P::Jacobian: MatrixIndex<F>,
    V: Clone + VectorLen + VectorIndex<F>,
    R: Clone + VectorLen + VectorIndex<F>,
{
    type Error = crate::ConstraintSolveError<<P as Residual>::Error>;
    fn reset_convergence(&mut self) {
        self.native_convergence.clear();
        if let Some(trace) = &mut self.trace {
            trace.reset();
        }
    }
    fn check_convergence(
        &mut self,
        _problem: &Problem<P>,
        state: &PointState<V, F>,
    ) -> Option<Termination<F>> {
        self.check_native_convergence(
            state.current_record().unwrap().cost.unwrap(),
        )
    }
    fn init(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut PointState<V, F>,
    ) -> Result<crate::SolverInit<F>, Self::Error> {
        crate::core::constraint::evaluation::validate_coordinate_box_problem(
            problem.inner(),
            state.param().vec_len(),
            false,
        )
        .map_err(crate::core::constraint::evaluation::invalid)?;
        self.init_evaluated(problem, state)
            .map_err(crate::ConstraintSolveError::Evaluation)
            .map(|()| crate::SolverInit::Ready)
    }
    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut PointState<V, F>,
    ) -> Result<crate::SolverStep<F>, Self::Error> {
        self.next_evaluated(problem, state)
            .map_err(crate::ConstraintSolveError::Evaluation)
    }
}

impl<P, L, V, F, M, RW, R, const I: bool>
    Solver<RobustLeastSquares<P, L, F, RW, I>, PointState<V, F>>
    for TrustRegionReflective<F, R, M>
where
    F: Scalar,
    P: crate::Constraints<Set = crate::ConstraintSet<crate::BoxBounds<V>>>,
    P: Residual<Param = V, Output = R>
        + Jacobian<Jacobian = M>
        + BoxProblem<Param = V>,
    P::Jacobian: MatrixIndex<F>,
    V: Clone + VectorLen + VectorIndex<F>,
    R: Clone + VectorLen + VectorIndex<F>,
    L: LossFunction<F>,
    P::Jacobian: ScaleRowsInPlace<F>,
{
    type Error = crate::ConstraintSolveError<<P as Residual>::Error>;
    fn reset_convergence(&mut self) {
        self.native_convergence.clear();
        if let Some(trace) = &mut self.trace {
            trace.reset();
        }
    }
    fn check_convergence(
        &mut self,
        _problem: &Problem<RobustLeastSquares<P, L, F, RW, I>>,
        state: &PointState<V, F>,
    ) -> Option<Termination<F>> {
        self.check_native_convergence(
            state.current_record().unwrap().cost.unwrap(),
        )
    }
    fn init(
        &mut self,
        problem: &mut Problem<RobustLeastSquares<P, L, F, RW, I>>,
        state: &mut PointState<V, F>,
    ) -> Result<crate::SolverInit<F>, Self::Error> {
        crate::core::constraint::evaluation::validate_coordinate_box_problem(
            problem.inner(),
            state.param().vec_len(),
            false,
        )
        .map_err(crate::core::constraint::evaluation::invalid)?;
        self.init_evaluated(problem, state)
            .map_err(crate::ConstraintSolveError::Evaluation)
            .map(|()| crate::SolverInit::Ready)
    }
    fn next_iter(
        &mut self,
        problem: &mut Problem<RobustLeastSquares<P, L, F, RW, I>>,
        state: &mut PointState<V, F>,
    ) -> Result<crate::SolverStep<F>, Self::Error> {
        self.next_evaluated(problem, state)
            .map_err(crate::ConstraintSolveError::Evaluation)
    }
}

impl<F: Scalar, R, M> TrustRegionReflective<F, R, M> {
    fn init_evaluated<V, E>(
        &mut self,
        problem: &mut E,
        state: &mut PointState<V, F>,
    ) -> Result<(), E::Error>
    where
        V: Clone + VectorLen + VectorIndex<F>,
        R: Clone + VectorLen + VectorIndex<F>,
        M: MatrixIndex<F>,
        E: BoundedEvaluation<V, M, F, R>,
    {
        let mut workspace = std::mem::take(&mut self.workspace);
        workspace.vector = workspace.vector.take().or_else(R::residual_buffer);
        let result = self.init_model(
            problem,
            state,
            &mut workspace.vector,
            &mut workspace.matrix,
        );
        self.workspace = workspace;
        result
    }

    fn next_evaluated<V, E>(
        &mut self,
        problem: &mut E,
        state: &mut PointState<V, F>,
    ) -> NllsStep<F, E::Error>
    where
        V: Clone + VectorLen + VectorIndex<F>,
        R: Clone + VectorLen + VectorIndex<F>,
        M: MatrixIndex<F>,
        E: BoundedEvaluation<V, M, F, R>,
    {
        let mut workspace = std::mem::take(&mut self.workspace);
        workspace.vector = workspace.vector.take().or_else(R::residual_buffer);
        let result = self.next_model(
            problem,
            state,
            &mut workspace.vector,
            &mut workspace.matrix,
        );
        self.workspace = workspace;
        result
    }

    fn init_model<V, E>(
        &mut self,
        problem: &mut E,
        state: &mut PointState<V, F>,
        residual_buffer: &mut Option<R>,
        jacobian_buffer: &mut Option<M>,
    ) -> Result<(), E::Error>
    where
        V: Clone + VectorLen + VectorIndex<F>,
        R: Clone + VectorLen + VectorIndex<F>,
        M: MatrixIndex<F>,
        E: BoundedEvaluation<V, M, F, R>,
    {
        self.native_convergence.clear();
        if let Some(trace) = &mut self.trace {
            trace.reset();
        }
        self.work = None;
        state.reset();
        let mut param = state.param().clone();
        let n = param.vec_len();
        assert!(n > 0, "TRF requires at least one parameter");
        let (lo, hi) = (problem.lower(), problem.upper());
        assert_eq!(lo.vec_len(), n, "lower bound shape mismatch");
        assert_eq!(hi.vec_len(), n, "upper bound shape mismatch");
        let mut work = Work {
            free: Vec::new(),
            lower: Vec::new(),
            upper: Vec::new(),
            residual: Vec::new(),
            jacobian: Vec::new(),
            gradient: Vec::new(),
            optimality: F::infinity(),
            radius: F::one(),
            equal_cost_rejection: false,
            failed: false,
        };
        for i in 0..n {
            let (x, l, u) =
                (param.get_scalar(i), lo.get_scalar(i), hi.get_scalar(i));
            assert!(x.is_finite(), "initial parameters must be finite");
            assert!(
                !l.is_nan()
                    && !u.is_nan()
                    && l <= u
                    && l < F::infinity()
                    && u > F::neg_infinity(),
                "invalid box bounds"
            );
            if let Some(x) = interior(x, l, u, true) {
                param.set_scalar(i, x);
            } else {
                work.failed = true;
            }
            if l < u {
                work.free.push(i);
                work.lower.push(l);
                work.upper.push(u);
            }
        }
        let mut value = F::infinity();
        if !work.failed {
            if work.free.is_empty() {
                let r = if let Some(r) = residual_buffer {
                    problem.residual_into(&param, r)?;
                    r
                } else {
                    residual_buffer.insert(problem.residual(&param)?)
                };
                work.residual = vector(r);
                value = problem.cost(r, |_| cost(&work.residual));
                work.optimality = F::zero();
            } else {
                let (r, j) = problem.residual_and_jacobian_reusing(
                    &param,
                    residual_buffer.take(),
                    jacobian_buffer.take(),
                )?;
                work.residual = vector(&r);
                value = problem.cost(&r, |_| cost(&work.residual));
                if let Some((model_r, j)) = problem.model(&r, j) {
                    if let Some(model_r) = model_r {
                        work.residual = vector(&model_r);
                    }
                    if let Some(values) =
                        jacobian(&j, work.residual.len(), n, &work.free)
                    {
                        work.jacobian = values;
                    } else {
                        work.failed = true;
                    }
                    *jacobian_buffer = Some(j);
                } else {
                    work.failed = true;
                }
                *residual_buffer = Some(r);
            }
            assert!(
                !work.residual.is_empty(),
                "TRF requires at least one residual"
            );
            let f = value;
            value = if f.is_finite() { f } else { F::infinity() };
            work.failed |=
                !f.is_finite() || work.residual.iter().any(|x| !x.is_finite());
            if !work.failed && !work.free.is_empty() {
                work.failed = !work.update_gradient();
                if !work.failed {
                    if let Some(model) = work.model(&param) {
                        let scaled: Vec<F> = work
                            .free
                            .iter()
                            .zip(&model.d)
                            .map(|(&i, &d)| param.get_scalar(i) / d)
                            .collect();
                        let auto = norm(&scaled);
                        work.radius = self.initial_radius.unwrap_or(
                            if auto > F::zero() { auto } else { F::one() },
                        );
                        work.failed = !work.radius.is_finite();
                    } else {
                        work.failed = true;
                    }
                }
            }
        }
        self.work = Some(work);
        state.replace(param, value);
        Ok(())
    }

    fn next_model<V, E>(
        &mut self,
        problem: &mut E,
        state: &mut PointState<V, F>,
        residual_buffer: &mut Option<R>,
        jacobian_buffer: &mut Option<M>,
    ) -> NllsStep<F, E::Error>
    where
        V: Clone + VectorLen + VectorIndex<F>,
        R: Clone + VectorLen + VectorIndex<F>,
        M: MatrixIndex<F>,
        E: BoundedEvaluation<V, M, F, R>,
    {
        self.native_convergence.clear();
        let work = self.work.as_mut().expect("TRF must be initialized");
        let failed = || {
            Some(Termination::numerical_failure(
                "TRF could not construct or solve a finite feasible trust-region model.",
            ))
        };
        if work.failed {
            if let Some(trace) = &mut self.trace {
                let index = trace.event(
                    state.current_record().unwrap().cost.unwrap(),
                    "construction",
                    "invalid_initial_model",
                );
                trace.observations[index].gradient = work.gradient.clone();
                trace.observations[index].radius_before = Some(work.radius);
            }
            return Ok({
                let termination = failed();
                crate::SolverStep::new(termination.is_none(), termination)
            });
        }
        let Some(model) = work.model(state.param()) else {
            if let Some(trace) = &mut self.trace {
                let index = trace.event(
                    state.current_record().unwrap().cost.unwrap(),
                    "construction",
                    "invalid_scaling",
                );
                trace.observations[index].gradient = work.gradient.clone();
                trace.observations[index].radius_before = Some(work.radius);
            }
            work.failed = true;
            return Ok({
                let termination = failed();
                crate::SolverStep::new(termination.is_none(), termination)
            });
        };
        let n = work.free.len();
        let m = work.residual.len();
        let mut augmented = model.j.clone();
        augmented.resize((m + n) * n, F::zero());
        for i in 0..n {
            augmented[(m + i) * n + i] = model.c[i].sqrt();
        }
        let mut rhs = work.residual.clone();
        rhs.resize(m + n, F::zero());
        let native_svd = if self.parallel {
            M::parallel_thin_svd_kernel()
        } else {
            M::thin_svd_kernel()
        };
        let Some(subproblem) = TrustRegionSubproblem::factor(
            augmented,
            n,
            rhs,
            native_svd,
            self.rank_tolerance,
            self.parallel,
        ) else {
            if let Some(trace) = &mut self.trace {
                let index = trace.event(
                    state.current_record().unwrap().cost.unwrap(),
                    "construction",
                    "factorization_failed",
                );
                let row = &mut trace.observations[index];
                row.gradient = model.g.clone();
                row.curvature = model.c.clone();
                row.coordinate_scale = model.d.clone();
                row.free = work.free.clone();
                row.radius_before = Some(work.radius);
            }
            work.failed = true;
            return Ok({
                let termination = failed();
                crate::SolverStep::new(termination.is_none(), termination)
            });
        };
        let x: Vec<F> = work
            .free
            .iter()
            .map(|&i| state.param().get_scalar(i))
            .collect();
        let theta = number::<F>(0.995).max(F::one() - work.optimality);
        let old_cost = state.current_record().unwrap().cost.unwrap();
        for _ in 0..self.max_inner_attempts {
            let result = subproblem
                .trust_step(work.radius, self.max_subproblem_iterations);
            self.trace.as_mut().map(|trace| {
                let mut row = LeastSquaresObservation::model(old_cost);
                row.event = "subproblem";
                row.outcome =
                    Some(if result.is_some() { "solved" } else { "failed" });
                row.model_solves = 1;
                row.radius_before = Some(work.radius);
                row.radius_after = Some(work.radius);
                row.gradient = model.g.clone();
                row.curvature = model.c.clone();
                row.coordinate_scale = model.d.clone();
                row.free = work.free.clone();
                if let Some(p) = &result {
                    row.step = p.clone();
                    row.step_norm = Some(norm(p));
                }
                trace.push(row)
            });
            let Some(p) = result else {
                break;
            };
            let (mut h, _) = model.select(
                &x,
                &work.lower,
                &work.upper,
                &p,
                work.radius,
                theta,
            );
            let mut trial = state.param().clone();
            let mut feasible = true;
            let mut roundoff = F::zero();
            for i in 0..n {
                if let Some(value) = interior(
                    x[i] + model.d[i] * h[i],
                    work.lower[i],
                    work.upper[i],
                    false,
                ) {
                    trial.set_scalar(work.free[i], value);
                    h[i] = (value - x[i]) / model.d[i];
                    // Reconstructing a small step loses accuracy at the
                    // parameter scale, measured here in scaled coordinates.
                    roundoff = roundoff.hypot(
                        (F::epsilon() * x[i].abs().max(value.abs()))
                            / model.d[i],
                    );
                } else {
                    feasible = false;
                    break;
                }
            }
            let length = norm(&h);
            let predicted = -model.value(&h);
            let selection_record = self.trace.as_mut().map(|trace| {
                let mut row = LeastSquaresObservation::model(old_cost);
                row.event = "selection";
                row.outcome = Some("selected");
                row.radius_before = Some(work.radius);
                row.radius_after = Some(work.radius);
                row.step = h.clone();
                row.step_norm = Some(length);
                row.predicted_reduction = Some(predicted);
                row.gradient = model.g.clone();
                row.curvature = model.c.clone();
                row.coordinate_scale = model.d.clone();
                row.free = work.free.clone();
                row.arithmetic = vec![
                    ("coordinate_roundoff", roundoff),
                    ("feasible", if feasible { F::one() } else { F::zero() }),
                ];
                trace.push(row)
            });
            // Equal costs alone do not establish convergence. Once radius
            // contraction also loses every parameter change to rounding,
            // preserve the last accepted point as a numerical stop.
            if feasible
                && work.equal_cost_rejection
                && work
                    .free
                    .iter()
                    .zip(&x)
                    .all(|(&i, &x)| trial.get_scalar(i) == x)
            {
                if let Some(index) = selection_record {
                    self.trace.as_mut().unwrap().observations[index].outcome =
                        Some("unchanged_after_rejection");
                }
                return Ok(crate::SolverStep::stopped(
                    Termination::numerical_stall(
                        "A contracted TRF trial changes no parameter after a finite equal-cost rejection.",
                    ),
                ));
            }
            if !feasible
                || !length.is_finite()
                || length == F::zero()
                || !predicted.is_finite()
                || predicted <= F::zero()
            {
                if let Some(index) = selection_record {
                    self.trace.as_mut().unwrap().observations[index].outcome =
                        Some("invalid_trial_model");
                }
                break;
            }
            if length - work.radius
                > number::<F>(64.0) * F::epsilon() * work.radius
                    + number::<F>(4.0) * roundoff
            {
                if let Some(index) = selection_record {
                    self.trace.as_mut().unwrap().observations[index].outcome =
                        Some("outside_radius");
                }
                break;
            }
            let trial_record = self.trace.as_mut().map(|trace| {
                let mut row = LeastSquaresObservation::model(old_cost);
                row.event = "trial";
                row.trial = true;
                row.step = h.clone();
                row.gradient = model.g.clone();
                row.curvature = model.c.clone();
                row.coordinate_scale = model.d.clone();
                row.free = work.free.clone();
                row.radius_before = Some(work.radius);
                row.predicted_reduction = Some(predicted);
                row.step_norm = Some(length);
                row.model_solves = 1;
                trace.push(row)
            });
            let evaluated = if let Some(r) = residual_buffer {
                problem.residual_into(&trial, r)
            } else {
                problem.residual(&trial).map(|r| *residual_buffer = Some(r))
            };
            if let Err(error) = evaluated {
                if let Some(index) = trial_record {
                    self.trace.as_mut().unwrap().observations[index].outcome =
                        Some("callback_failed");
                }
                return Err(error);
            }
            let raw_r = residual_buffer.as_ref().unwrap();
            let r = vector(raw_r);
            assert_eq!(r.len(), m, "residual shape changed during solve");
            let new_cost = problem.cost(raw_r, |_| cost(&r));
            if let Some(index) = trial_record {
                self.trace.as_mut().unwrap().observations[index].trial_cost =
                    Some(new_cost);
            }
            if !new_cost.is_finite() || r.iter().any(|x| !x.is_finite()) {
                work.equal_cost_rejection = false;
                work.radius = number::<F>(0.25) * length;
                if let Some(index) = trial_record {
                    let row =
                        &mut self.trace.as_mut().unwrap().observations[index];
                    row.accepted = Some(false);
                    row.outcome = Some("nonfinite_residual");
                    row.radius_after = Some(work.radius);
                }
                continue;
            }
            let actual = old_cost - new_cost;
            work.equal_cost_rejection = actual == F::zero();
            let ratio = actual / predicted;
            work.radius =
                update_radius(work.radius, length, ratio).min(F::max_value());
            if let Some(index) = trial_record {
                let row = &mut self.trace.as_mut().unwrap().observations[index];
                row.actual_reduction = Some(actual);
                row.gain_ratio = Some(ratio);
                row.accepted = Some(actual > F::zero());
                row.outcome = Some(if actual > F::zero() {
                    "accepted"
                } else {
                    "rejected"
                });
                row.radius_after = Some(work.radius);
            }
            if actual > F::zero() {
                let j = match problem
                    .jacobian_reusing(&trial, jacobian_buffer.take())
                {
                    Ok(j) => j,
                    Err(error) => {
                        if let Some(index) = trial_record {
                            self.trace.as_mut().unwrap().observations[index]
                                .outcome = Some("accepted_jacobian_failed");
                        }
                        return Err(error);
                    }
                };
                let Some((model_r, j)) = problem.model(raw_r, j) else {
                    if let Some(trace) = &mut self.trace {
                        trace.event(
                            old_cost,
                            "construction",
                            "invalid_accepted_model",
                        );
                    }
                    break;
                };
                let values =
                    jacobian(&j, m, state.param().vec_len(), &work.free);
                *jacobian_buffer = Some(j);
                let Some(j) = values else {
                    if let Some(trace) = &mut self.trace {
                        trace.event(
                            old_cost,
                            "construction",
                            "invalid_accepted_jacobian",
                        );
                    }
                    break;
                };
                work.residual = model_r.map_or(r, |r| vector(&r));
                work.jacobian = j;
                state.replace(trial, new_cost);
                work.failed = !work.update_gradient()
                    || work.model(state.param()).is_none();
                if work.failed {
                    if let Some(trace) = &mut self.trace {
                        trace.event(
                            state.current_record().unwrap().cost.unwrap(),
                            "construction",
                            "invalid_retained_model",
                        );
                    }
                }
                return Ok({
                    let termination = if work.failed { failed() } else { None };
                    crate::SolverStep::new(termination.is_none(), termination)
                });
            }
        }
        if let Some(trace) = &mut self.trace {
            let index =
                trace.event(old_cost, "damping_search", "no_step_published");
            trace.observations[index].radius_after = Some(work.radius);
        }
        work.failed = true;
        Ok({
            let termination = failed();
            crate::SolverStep::new(termination.is_none(), termination)
        })
    }

    fn convergence_report(
        &self,
        test: NativeConvergenceTest,
    ) -> Termination<F> {
        match test {
            NativeConvergenceTest::NoFreeParameters => {
                Termination::converged(crate::ConvergenceCriterion {
                    test: crate::ConvergenceTest::NoFreeParameters,
                    evidence: crate::ConvergenceEvidence::NoFreeParameters,
                })
            }
            NativeConvergenceTest::AbsoluteScaledGradient => {
                let tolerance = self.gradient_tolerance.unwrap();
                Termination::upper_bound(
                    crate::ConvergenceTest::AbsoluteScaledGradient,
                    self.work.as_ref().unwrap().optimality,
                    tolerance,
                    tolerance,
                    None,
                )
            }
            _ => unreachable!("TRF only produces its own native predicates"),
        }
    }

    fn convergence_test(&self) -> Option<NativeConvergenceTest> {
        let work = self.work.as_ref().filter(|work| !work.failed)?;
        if work.free.is_empty() {
            Some(NativeConvergenceTest::NoFreeParameters)
        } else if self
            .gradient_tolerance
            .is_some_and(|t| work.optimality <= t)
        {
            Some(NativeConvergenceTest::AbsoluteScaledGradient)
        } else {
            None
        }
    }

    fn check_native_convergence(
        &mut self,
        base_cost: F,
    ) -> Option<Termination<F>> {
        self.native_convergence.clear();
        if let Some(trace) = &mut self.trace {
            trace.clear();
            if let Some(work) = &self.work {
                let mut row = LeastSquaresObservation::model(base_cost);
                row.gradient = work.gradient.clone();
                row.free = work.free.clone();
                row.radius_before = Some(work.radius);
                if work.free.is_empty() && !work.failed {
                    row.checks.push(LeastSquaresCheck {
                        name: "no_free_parameters",
                        tolerance: None,
                        passed: Some(true),
                        evidence: Some(
                            crate::ConvergenceEvidence::NoFreeParameters,
                        ),
                    });
                } else {
                    row.checks.push(LeastSquaresCheck {
                        name: "scaled_gradient",
                        tolerance: self.gradient_tolerance,
                        passed: self
                            .gradient_tolerance
                            .map(|t| !work.failed && work.optimality <= t),
                        evidence: self.gradient_tolerance.map(|tolerance| {
                            crate::ConvergenceEvidence::UpperBound {
                                value: work.optimality,
                                bound: tolerance,
                                tolerance,
                                reference: None,
                            }
                        }),
                    });
                }
                trace.push(row);
            }
        }
        let test = self.convergence_test()?;
        self.native_convergence.push(test);
        Some(self.convergence_report(test))
    }
}
