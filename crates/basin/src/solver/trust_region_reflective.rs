//! Dense trust-region-reflective nonlinear least squares.
use super::least_squares_diagnostics::{
    LeastSquaresCheck, LeastSquaresDiagnostics, LeastSquaresObservation, Trace,
};
use crate::core::convergence::default_gradient_infinity_tolerance;
use crate::{EvaluationBuffers, SolverInit};

#[cfg(test)]
mod accounting;
mod step;

use crate::core::constraint::evaluation::BoxProblem;
use crate::core::convergence::{
    NativeConvergenceDiagnostics, NativeConvergenceTest,
};
use crate::core::inner::InitialState;
use crate::core::least_squares::evaluation::{BoundedEvaluation, NllsStep};
use crate::core::math::dense_svd::{
    TrustRegionSubproblem, norm, norm_iter, small_interior_step,
};
use crate::core::math::{MatrixIndex, Scalar, VectorIndex, VectorLen};
use crate::core::problem::{Jacobian, Problem, Residual};
use crate::core::solver::Solver;
use crate::core::state::{PointState, State};
use crate::core::termination::Termination;
use crate::{LossFunction, RobustLeastSquares, ScaleRowsInPlace};
use step::{FreeCoordinate, Model, interior, number, update_radius};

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
/// The subproblem uses the augmented model `[J diag(d); diag(sqrt(c))]`.
/// In `f64`, models with two free coordinates first try Cholesky for a
/// well-conditioned step inside the trust region. The same shortcut applies
/// to models with up to four free coordinates when there is no backend SVD hook.
/// A thin SVD handles the general case.
/// Faer matrices with at least four free coordinates use faer's thin SVD.
/// Nalgebra matrices with at least six free coordinates use nalgebra's
/// pure-Rust thin SVD.
/// With the corresponding `nalgebra_v0_XX-lapack` feature, Basin first tries
/// LAPACK's economy-size SVD when the augmented matrix has at least 32
/// columns and at least five rows per column.
/// With the corresponding `ndarray_v0_XX-blas` feature, Basin first tries
/// LAPACK's economy-size SVD for augmented matrices with at least 16 columns,
/// or at least eight columns and six rows per column.
/// Before the portable SVD, augmented matrices with at least twelve free
/// columns and four rows per column try Householder QR. In `f64` this also
/// applies to narrower matrices with at least two columns and eight rows
/// per column. The reflectors transform the augmented residual, and a
/// one-sided Jacobi SVD factors the triangular matrix. Other shapes and
/// failed or nearly rank-deficient reductions use Jacobi SVD directly,
/// with a limit of 100 sweeps. The default rank cutoff uses the original
/// augmented dimensions.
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
/// With an analytic Jacobian, the residual count may change between points,
/// including to or from zero. The Jacobian at each point must have one row per
/// residual in that point's order and one column per parameter. See
/// [changing residual rows](Residual#changing-residual-rows). Bounds must remain
/// fixed during a solve.
///
/// Finite initial parameters are projected strictly inside each free interval.
/// Finite equal bounds fix a coordinate, which is eliminated internally.
/// All-fixed problems evaluate the residual once and finish without a Jacobian.
/// Signed infinite bounds are supported. Reversed or NaN bounds, non-finite
/// initial parameters, and invalid settings panic.
///
/// Non-finite trial residuals cause rejection and radius contraction.
/// A Jacobian whose shape disagrees with the residual or parameter count
/// reports [`crate::TerminationCode::SolverFailed`]. The same code covers
/// invalid initial evaluations or derivatives, failed factorizations,
/// exhausted inner attempts, and other numerical breakdowns.
/// After a finite equal-cost rejection,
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
/// # Benchmarks
///
/// [Trust-region reflective benchmarks](https://basin.rs/guide/solvers/nonlinear-least-squares/trust-region-reflective/#benchmarks)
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
/// # Checkpoints
///
/// With `serde`, [exact checkpoints](crate::Checkpoint) preserve the scaled
/// model, trust radius, and convergence settings. The solver stores its model
/// in scalar vectors, so only the scalar and checkpoint state types must support
/// Serde. Trial diagnostics and reusable evaluation buffers are omitted.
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
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound(
        serialize = "F: serde::Serialize",
        deserialize = "F: serde::Deserialize<'de>"
    ))
)]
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
    #[cfg_attr(feature = "serde", serde(skip))]
    trace: Option<Trace<F>>,
    #[cfg_attr(feature = "serde", serde(skip))]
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
    /// observations. In-memory checkpoints retain recording settings and
    /// observations. Deserializing a checkpoint disables recording. Model
    /// checks occur at boundaries, and trial batches can include multiple
    /// rejections.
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Work<F> {
    free: Vec<FreeCoordinate<F>>,
    residual: Vec<F>,
    model: Model<F>,
    optimality: F,
    radius: F,
    equal_cost_rejection: bool,
    failed: bool,
}

fn vector<V: VectorIndex<F> + VectorLen, F: Scalar>(v: &V) -> Vec<F> {
    (0..v.vec_len()).map(|i| v.get_scalar(i)).collect()
}

fn jacobian_shape_failure<M: MatrixIndex<F>, F: Scalar>(
    jacobian: &M,
    rows: usize,
    cols: usize,
) -> Option<Termination<F>> {
    let (actual_rows, actual_cols) =
        (jacobian.matrix_rows(), jacobian.matrix_cols());
    (actual_rows != rows || actual_cols != cols).then(|| {
        Termination::numerical_failure(format!(
            "TRF expected a {rows} × {cols} Jacobian for the evaluated point, got {actual_rows} × {actual_cols}."
        ))
    })
}

fn copy_jacobian<M: MatrixIndex<F>, F: Scalar>(
    j: &M,
    rows: usize,
    cols: usize,
    free: &[FreeCoordinate<F>],
    out: &mut Vec<F>,
) -> bool {
    if free.len() == cols {
        out.clear();
        out.reserve(rows * cols);
        for i in 0..rows {
            out.extend((0..cols).map(|k| j.matrix_entry(i, k)));
        }
        return out.iter().all(|x| x.is_finite());
    }
    if (0..rows).any(|i| (0..cols).any(|k| !j.matrix_entry(i, k).is_finite())) {
        return false;
    }
    out.clear();
    out.reserve(rows * free.len());
    for i in 0..rows {
        out.extend(
            free.iter()
                .map(|coordinate| j.matrix_entry(i, coordinate.index)),
        );
    }
    true
}

fn cost<V: VectorIndex<F> + VectorLen, F: Scalar>(r: &V) -> F {
    let length = norm_iter((0..r.vec_len()).map(|i| r.get_scalar(i)));
    number::<F>(0.5) * length * length
}

impl<F: Scalar> Work<F> {
    fn free_indices(&self) -> Vec<usize> {
        self.free
            .iter()
            .map(|coordinate| coordinate.index)
            .collect()
    }

    fn update_model<V: VectorIndex<F>>(&mut self, x: &V) -> bool {
        let n = self.free.len();
        let model = &mut self.model;
        model.coefficients.resize(4 * n, F::zero());
        let (gradient, rest) = model.coefficients.split_at_mut(n);
        let (curvature, rest) = rest.split_at_mut(n);
        let (scale, raw_gradient) = rest.split_at_mut(n);
        for (i, g) in raw_gradient.iter_mut().enumerate() {
            *g = self
                .residual
                .iter()
                .enumerate()
                .map(|(row, &r)| model.j[row * n + i] * r)
                .sum::<F>();
        }
        if raw_gradient.iter().any(|g| !g.is_finite()) {
            return false;
        }
        self.optimality = F::zero();
        for (
            i,
            &FreeCoordinate {
                index,
                lower,
                upper,
            },
        ) in self.free.iter().enumerate()
        {
            let g = raw_gradient[i];
            let x = x.get_scalar(index);
            let (v, c) = if g < F::zero() && upper.is_finite() {
                (upper - x, -g)
            } else if g > F::zero() && lower.is_finite() {
                (x - lower, g)
            } else {
                (F::one(), F::zero())
            };
            curvature[i] = c;
            scale[i] = v.sqrt();
            gradient[i] = scale[i] * g;
            let optimality = v * g.abs();
            if !v.is_finite() || v <= F::zero() || !optimality.is_finite() {
                return false;
            }
            self.optimality = self.optimality.max(optimality);
        }
        for row in model.j.chunks_exact_mut(n) {
            for (value, &d) in row.iter_mut().zip(scale.iter()) {
                *value = *value * d;
            }
        }
        model.j.iter().chain(gradient.iter()).all(|x| x.is_finite())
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
    ) -> Result<SolverInit<F>, Self::Error> {
        crate::core::constraint::evaluation::validate_coordinate_box_problem(
            problem.inner(),
            state.param().vec_len(),
            false,
        )
        .map_err(crate::core::constraint::evaluation::invalid)?;
        self.init_evaluated(problem, state)
            .map_err(crate::ConstraintSolveError::Evaluation)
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
    ) -> Result<SolverInit<F>, Self::Error> {
        crate::core::constraint::evaluation::validate_coordinate_box_problem(
            problem.inner(),
            state.param().vec_len(),
            false,
        )
        .map_err(crate::core::constraint::evaluation::invalid)?;
        self.init_evaluated(problem, state)
            .map_err(crate::ConstraintSolveError::Evaluation)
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
    ) -> Result<SolverInit<F>, E::Error>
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
    ) -> Result<SolverInit<F>, E::Error>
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
            residual: Vec::new(),
            model: Model::default(),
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
                work.free.push(FreeCoordinate {
                    index: i,
                    lower: l,
                    upper: u,
                });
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
                value = problem.cost(r, cost);
                work.optimality = F::zero();
            } else {
                let (r, j) = problem.residual_and_jacobian_reusing(
                    &param,
                    residual_buffer.take(),
                    jacobian_buffer.take(),
                )?;
                value = problem.cost(&r, cost);
                if let Some(termination) =
                    jacobian_shape_failure(&j, r.vec_len(), n)
                {
                    *residual_buffer = Some(r);
                    *jacobian_buffer = Some(j);
                    state.replace(
                        param,
                        if value.is_finite() {
                            value
                        } else {
                            F::infinity()
                        },
                    );
                    return Ok(SolverInit::Stopped {
                        termination,
                        resumable: false,
                    });
                }
                work.residual = vector(&r);
                if let Some((model_r, j)) = problem.model(&r, j) {
                    if let Some(model_r) = model_r {
                        work.residual = vector(&model_r);
                    }
                    work.failed = !copy_jacobian(
                        &j,
                        work.residual.len(),
                        n,
                        &work.free,
                        &mut work.model.j,
                    );
                    *jacobian_buffer = Some(j);
                } else {
                    work.failed = true;
                }
                *residual_buffer = Some(r);
            }
            let f = value;
            value = if f.is_finite() { f } else { F::infinity() };
            work.failed |=
                !f.is_finite() || work.residual.iter().any(|x| !x.is_finite());
            if !work.failed && !work.free.is_empty() {
                work.failed = !work.update_model(&param);
                if !work.failed {
                    let scaled =
                        work.free.iter().zip(work.model.coefficients().2).map(
                            |(coordinate, &d)| {
                                param.get_scalar(coordinate.index) / d
                            },
                        );
                    let auto = norm_iter(scaled);
                    work.radius =
                        self.initial_radius.unwrap_or(if auto > F::zero() {
                            auto
                        } else {
                            F::one()
                        });
                    work.failed = !work.radius.is_finite();
                }
            }
        }
        self.work = Some(work);
        state.replace(param, value);
        Ok(SolverInit::Ready)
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
            Termination::numerical_failure(
                "TRF could not construct or solve a finite feasible trust-region model.",
            )
        };
        if work.failed {
            if let Some(trace) = &mut self.trace {
                let index = trace.event(
                    state.current_record().unwrap().cost.unwrap(),
                    "construction",
                    "invalid_initial_model",
                );
                trace.observations[index].gradient =
                    work.model.raw_gradient().to_vec();
                trace.observations[index].radius_before = Some(work.radius);
            }
            return Ok(crate::SolverStep::stopped(failed()));
        }
        let model = &work.model;
        let (gradient, curvature, scale) = model.coefficients();
        let n = work.free.len();
        let m = work.residual.len();
        let native_svd = if self.parallel {
            M::parallel_thin_svd_kernel()
        } else {
            M::thin_svd_kernel()
        };
        // The built-in SVD hooks all defer to the portable SVD at two columns.
        let mut interior_step = if n == 2 || native_svd.is_none() {
            small_interior_step(
                &model.j,
                curvature,
                gradient,
                work.radius,
                self.rank_tolerance,
            )
        } else {
            None
        };
        let factor = || {
            let mut augmented = Vec::with_capacity((m + n) * n);
            augmented.extend_from_slice(&model.j);
            augmented.resize((m + n) * n, F::zero());
            for i in 0..n {
                augmented[(m + i) * n + i] = curvature[i].sqrt();
            }
            let mut rhs = Vec::with_capacity(m + n);
            rhs.extend_from_slice(&work.residual);
            rhs.resize(m + n, F::zero());
            TrustRegionSubproblem::factor(
                augmented,
                n,
                rhs,
                native_svd,
                self.rank_tolerance,
                self.parallel,
            )
        };
        let mut subproblem = None;
        let point = work
            .free
            .iter()
            .map(|coordinate| state.param().get_scalar(coordinate.index));
        let mut inline_point = [F::zero(); 4];
        let heap_point;
        let x = if n <= inline_point.len() {
            for (value, coordinate) in inline_point.iter_mut().zip(point) {
                *value = coordinate;
            }
            &inline_point[..n]
        } else {
            heap_point = point.collect::<Vec<_>>();
            &heap_point
        };
        let theta = number::<F>(0.995).max(F::one() - work.optimality);
        let old_cost = state.current_record().unwrap().cost.unwrap();
        for _ in 0..self.max_inner_attempts {
            let (mut direct, mut fallback);
            let result = if let Some(step) = interior_step.take() {
                direct = step;
                Some(&mut direct[..n])
            } else {
                if subproblem.is_none() {
                    subproblem = factor();
                }
                let Some(subproblem) = &subproblem else {
                    if let Some(trace) = &mut self.trace {
                        let index = trace.event(
                            old_cost,
                            "construction",
                            "factorization_failed",
                        );
                        let row = &mut trace.observations[index];
                        row.gradient = gradient.to_vec();
                        row.curvature = curvature.to_vec();
                        row.coordinate_scale = scale.to_vec();
                        row.free = work.free_indices();
                        row.radius_before = Some(work.radius);
                    }
                    work.failed = true;
                    return Ok(crate::SolverStep::stopped(failed()));
                };
                fallback = subproblem
                    .trust_step(work.radius, self.max_subproblem_iterations);
                fallback.as_deref_mut()
            };
            self.trace.as_mut().map(|trace| {
                let mut row = LeastSquaresObservation::model(old_cost);
                row.event = "subproblem";
                row.outcome =
                    Some(if result.is_some() { "solved" } else { "failed" });
                row.model_solves = 1;
                row.radius_before = Some(work.radius);
                row.radius_after = Some(work.radius);
                row.gradient = gradient.to_vec();
                row.curvature = curvature.to_vec();
                row.coordinate_scale = scale.to_vec();
                row.free = work.free_indices();
                if let Some(p) = &result {
                    row.step = p.to_vec();
                    row.step_norm = Some(norm(p));
                }
                trace.push(row)
            });
            let Some(h) = result else {
                break;
            };
            let _ = model.select(x, &work.free, h, work.radius, theta);
            let mut trial = state.param().clone();
            let mut feasible_coordinates = n;
            for (
                i,
                &FreeCoordinate {
                    index,
                    lower,
                    upper,
                },
            ) in work.free.iter().enumerate()
            {
                if let Some(value) =
                    interior(x[i] + scale[i] * h[i], lower, upper, false)
                {
                    trial.set_scalar(index, value);
                    h[i] = (value - x[i]) / scale[i];
                } else {
                    feasible_coordinates = i;
                    break;
                }
            }
            let feasible = feasible_coordinates == n;
            let length = norm(h);
            let predicted = -model.value(h);
            let radius_excess = length - work.radius;
            let radius_tolerance =
                number::<F>(64.0) * F::epsilon() * work.radius;
            // Reconstructing a step loses accuracy at the parameter scale.
            // Compute that allowance when needed by the radius check or trace.
            let roundoff = if self.trace.is_some()
                || radius_excess > radius_tolerance
            {
                (0..feasible_coordinates).fold(F::zero(), |roundoff, i| {
                    let value = trial.get_scalar(work.free[i].index);
                    roundoff.hypot(
                        (F::epsilon() * x[i].abs().max(value.abs())) / scale[i],
                    )
                })
            } else {
                F::zero()
            };
            let selection_record = self.trace.as_mut().map(|trace| {
                let mut row = LeastSquaresObservation::model(old_cost);
                row.event = "selection";
                row.outcome = Some("selected");
                row.radius_before = Some(work.radius);
                row.radius_after = Some(work.radius);
                row.step = h.to_vec();
                row.step_norm = Some(length);
                row.predicted_reduction = Some(predicted);
                row.gradient = gradient.to_vec();
                row.curvature = curvature.to_vec();
                row.coordinate_scale = scale.to_vec();
                row.free = work.free_indices();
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
                && work.free.iter().zip(x).all(|(coordinate, &x)| {
                    trial.get_scalar(coordinate.index) == x
                })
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
            if radius_excess > radius_tolerance + number::<F>(4.0) * roundoff {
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
                row.step = h.to_vec();
                row.gradient = gradient.to_vec();
                row.curvature = curvature.to_vec();
                row.coordinate_scale = scale.to_vec();
                row.free = work.free_indices();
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
            let trial_rows = raw_r.vec_len();
            let new_cost = problem.cost(raw_r, cost);
            if let Some(index) = trial_record {
                self.trace.as_mut().unwrap().observations[index].trial_cost =
                    Some(new_cost);
            }
            if !new_cost.is_finite()
                || (0..trial_rows).any(|i| !raw_r.get_scalar(i).is_finite())
            {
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
                let cols = trial.vec_len();
                if let Some(termination) =
                    jacobian_shape_failure(&j, trial_rows, cols)
                {
                    *jacobian_buffer = Some(j);
                    if let Some(index) = trial_record {
                        let row =
                            &mut self.trace.as_mut().unwrap().observations
                                [index];
                        row.accepted = Some(false);
                        row.outcome = Some("invalid_trial_jacobian_shape");
                    }
                    work.failed = true;
                    return Ok(crate::SolverStep::stopped(termination));
                }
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
                let valid = copy_jacobian(
                    &j,
                    trial_rows,
                    cols,
                    &work.free,
                    &mut work.model.j,
                );
                *jacobian_buffer = Some(j);
                if !valid {
                    if let Some(trace) = &mut self.trace {
                        trace.event(
                            old_cost,
                            "construction",
                            "invalid_accepted_jacobian",
                        );
                    }
                    break;
                }
                let model_r = model_r.as_ref().unwrap_or(raw_r);
                work.residual.clear();
                work.residual.extend(
                    (0..model_r.vec_len()).map(|i| model_r.get_scalar(i)),
                );
                state.replace(trial, new_cost);
                work.failed = !work.update_model(state.param());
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
                    if work.failed {
                        crate::SolverStep::stopped(failed())
                    } else {
                        crate::SolverStep::completed()
                    }
                });
            }
        }
        if let Some(trace) = &mut self.trace {
            let index =
                trace.event(old_cost, "damping_search", "no_step_published");
            trace.observations[index].radius_after = Some(work.radius);
        }
        work.failed = true;
        Ok(crate::SolverStep::stopped(failed()))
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
                row.gradient = work.model.raw_gradient().to_vec();
                row.free = work.free_indices();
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
