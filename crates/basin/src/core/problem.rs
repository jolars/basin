//! Problem traits the user implements about their objective. Solvers
//! bind on whichever subset they need (e.g. gradient descent requires
//! [`CostFunction`] *and* [`Gradient`]; Nelder-Mead only needs
//! [`CostFunction`]).
//!
//! Shared references forward the underlying problem traits, including fused
//! and in-place callbacks. Pass `&problem` to an executor to reuse the same
//! problem across solves.
//!
//! # Reusing evaluation outputs
//!
//! [`Problem`] provides counted `_into` counterparts for the derivative and
//! fused callbacks. They charge the same categories as the owned methods,
//! including on errors, and forward directly to the corresponding override.
//! Built-in drivers reuse retained derivative storage where their typed
//! workspace permits it. When storage is missing, an owned callback seeds the
//! buffer without imposing construction bounds on user-defined output types.
//! Subsequent evaluations overwrite the buffer through the in-place method.
//! Fused requests continue to use fused callbacks rather than separate methods.
//!
//! # Soft reject vs hard abort
//!
//! Every problem trait method returns `Result<_, Self::Error>`. The two
//! ways to signal "something went wrong" are *deliberately* distinct:
//!
//! - **Soft reject (`Ok(f64::INFINITY)`)**: return `+∞` from
//!   [`CostFunction::cost`] to reject a single point. Line searches treat
//!   it as worse and retreat; population solvers treat it as worst
//!   fitness. This is the right channel for "this `x` is outside my
//!   domain, but the solve should continue."
//! - **Hard abort (`Err(_)`)**: return `Err` to terminate the entire
//!   solve. [`Executor::run`](crate::Executor::run) returns the solver's error
//!   type. Unconstrained solvers return `P::Error` directly; solvers that validate
//!   constraints preserve it in
//!   [`ConstraintSolveError::Evaluation`](crate::ConstraintSolveError::Evaluation),
//!   alongside a distinct variant for invalid declarations or malformed callback
//!   outputs. Use this when the failure is *not* about a
//!   particular `x`: a downstream service vanished, an expensive evaluation
//!   detected a fine-grained cancellation request, or an early-stopping
//!   criterion in the problem's own state fired. For ordinary cancellation
//!   between iterations, attach a
//!   [`CancellationToken`](crate::core::executor::CancellationToken) to the
//!   executor instead.
//!
//! Use [`Executor::run_with_callback_stop`](crate::Executor::run_with_callback_stop)
//! or [`run_loop_with_callback_stop`](crate::run_loop_with_callback_stop) to
//! recognize a particular propagated error as an application stop and return
//! a snapshot of the latest published progress.
//!
//! Problems that never fail in this way pick
//! `type Error = std::convert::Infallible;` (or
//! [`!`](https://doc.rust-lang.org/std/primitive.never.html) on nightly).
//! Niche optimization collapses `Result<f64, Infallible>` to `f64` layout,
//! so the happy path stays zero-cost.

pub mod buffers;
mod reference;
pub use buffers::EvaluationBuffers;

/// Scalar-valued objective `f(x): Param → Output`. The smallest
/// problem trait: every solver binds at least on this.
///
/// Constraint declarations are optional and independent of this trait.
/// Unconstrained solvers evaluate the objective without inspecting any declared
/// constraints. Use a constrained solver to enforce them.
///
/// # Contract
///
/// - **Implementor must:** be a *pure* function of `param`:
///   evaluating at the same `param` twice must return the same
///   `Output` (or the same `Err`). Solvers cache costs across iterations,
///   line searches reuse evaluations, and termination criteria assume the
///   cost they read from the state matches what a fresh `cost(param)`
///   would return.
/// - **Implementor must not:** assume any particular call order or
///   frequency. Solvers may evaluate at exploratory points outside the
///   accepted iterate sequence (line-search probes, Nelder-Mead
///   reflections/contractions/shrinks, finite-difference probes).
///
/// # Soft reject vs hard abort
///
/// See the [module docs](self#soft-reject-vs-hard-abort). Return
/// `Ok(f64::INFINITY)` to *reject one point*; return `Err(_)` to abort
/// the entire solve.
///
/// # Examples
///
/// A never-fails problem uses [`Infallible`](std::convert::Infallible) as
/// its error:
///
/// ```
/// use basin::CostFunction;
///
/// struct Sphere;
/// impl CostFunction for Sphere {
///     type Param = Vec<f64>;
///     type Output = f64;
///     type Error = std::convert::Infallible;
///     fn cost(&self, x: &Vec<f64>) -> Result<f64, std::convert::Infallible> {
///         Ok(x.iter().map(|xi| xi * xi).sum())
///     }
/// }
///
/// assert_eq!(Sphere.cost(&vec![3.0, 4.0]).unwrap(), 25.0);
/// ```
pub trait CostFunction {
    /// The parameter type the objective is defined over.
    type Param;
    /// Scalar cost type, such as `f32` or `f64`.
    type Output;
    /// User-chosen hard-abort error. Pick
    /// [`std::convert::Infallible`] when the cost cannot fail: its
    /// niche optimization keeps `Result<f64, Infallible>` the same
    /// layout as bare `f64` on the happy path.
    type Error;

    /// Evaluate the objective at `param`.
    fn cost(&self, param: &Self::Param) -> Result<Self::Output, Self::Error>;
}

/// Analytic gradient `∇f(x): Param → Gradient`. Required by
/// first-order solvers (gradient descent, BFGS, …).
///
/// `Gradient` is a *subtrait* of [`CostFunction`]: a gradient is the
/// gradient *of* a cost, so the parameter and error types are inherited
/// and the two cannot disagree.
///
/// # Contract
///
/// - **Implementor must:** be a *pure* function of `param`, with the
///   same call-order independence as [`CostFunction::cost`].
/// - **Implementor must:** return a `Gradient` whose shape matches
///   `param` so solver math (`x ← x − α·∇f(x)`) lines up. Most
///   problems have `Gradient = Param`, which is what the shipped
///   solvers' bounds expect (e.g. `Gradient<Gradient = V>` paired with
///   `CostFunction<Param = V>`).
/// - The gradient must agree with [`CostFunction::cost`]: it is the
///   actual derivative, not a finite-difference approximation unless
///   the implementor is happy taking the loss in solver
///   convergence behavior.
///
/// # Fused evaluation
///
/// When a solver needs *both* `f(x)` and `∇f(x)` at the same point
/// (which it almost always does at the start of every iteration),
/// it calls [`cost_and_gradient`](Self::cost_and_gradient). The default
/// body simply calls [`CostFunction::cost`] and [`Gradient::gradient`]
/// in turn, which is the right answer for most problems and what
/// users get for free.
///
/// **Override `cost_and_gradient` when the two share substantial
/// intermediate work**: autodiff tapes, forward-mode adjoints,
/// neural-net activations, expensive simulation state. The default
/// then becomes a no-op and the solver picks up the fusion savings
/// without any further change.
///
/// Cost-only callers (line searches probing trial steps, cost-only
/// termination criteria, derivative-free solvers) keep calling
/// [`CostFunction::cost`] directly, with no waste from the fused method.
///
/// # Examples
///
/// ```
/// use basin::{CostFunction, Gradient};
///
/// struct Sphere;
/// impl CostFunction for Sphere {
///     type Param = Vec<f64>;
///     type Output = f64;
///     type Error = std::convert::Infallible;
///     fn cost(&self, x: &Vec<f64>) -> Result<f64, std::convert::Infallible> {
///         Ok(x.iter().map(|xi| xi * xi).sum())
///     }
/// }
/// impl Gradient for Sphere {
///     type Gradient = Vec<f64>;
///     fn gradient(
///         &self,
///         x: &Vec<f64>,
///     ) -> Result<Vec<f64>, std::convert::Infallible> {
///         Ok(x.iter().map(|xi| 2.0 * xi).collect())
///     }
/// }
///
/// assert_eq!(Sphere.gradient(&vec![1.0, 2.0]).unwrap(), vec![2.0, 4.0]);
/// ```
///
/// Fusion override (cost and gradient share `x * x`):
///
/// ```
/// use basin::{CostFunction, Gradient};
///
/// struct Sphere;
/// impl CostFunction for Sphere {
///     type Param = Vec<f64>;
///     type Output = f64;
///     type Error = std::convert::Infallible;
///     fn cost(&self, x: &Vec<f64>) -> Result<f64, std::convert::Infallible> {
///         Ok(x.iter().map(|xi| xi * xi).sum())
///     }
/// }
/// impl Gradient for Sphere {
///     type Gradient = Vec<f64>;
///     fn gradient(
///         &self,
///         x: &Vec<f64>,
///     ) -> Result<Vec<f64>, std::convert::Infallible> {
///         Ok(x.iter().map(|xi| 2.0 * xi).collect())
///     }
///     fn cost_and_gradient(
///         &self,
///         x: &Vec<f64>,
///     ) -> Result<(f64, Vec<f64>), std::convert::Infallible> {
///         // Single pass over x; the per-element work is shared.
///         let mut cost = 0.0;
///         let grad = x
///             .iter()
///             .map(|xi| {
///                 cost += xi * xi;
///                 2.0 * xi
///             })
///             .collect();
///         Ok((cost, grad))
///     }
/// }
/// ```
pub trait Gradient: CostFunction {
    /// The gradient type. Typically the same as
    /// [`CostFunction::Param`].
    type Gradient;

    /// Evaluate the gradient at `param`.
    fn gradient(
        &self,
        param: &Self::Param,
    ) -> Result<Self::Gradient, Self::Error>;

    /// Evaluate the gradient into a caller-owned buffer.
    ///
    /// On success, `out` must equal [`gradient`](Self::gradient) at `param`,
    /// including its shape, which must match `param`. Its previous contents
    /// and shape are unspecified; resize or replace it as needed. On error,
    /// its contents are unspecified. The purity and hard-abort contracts of
    /// `gradient` also apply here.
    ///
    /// The default replaces `out` with the owned result. Override this method
    /// to reuse storage in repeated evaluations. This does not replace the
    /// fused [`cost_and_gradient`](Self::cost_and_gradient) or
    /// [`Hessian::cost_and_gradient_and_hessian`] callbacks.
    fn gradient_into(
        &self,
        param: &Self::Param,
        out: &mut Self::Gradient,
    ) -> Result<(), Self::Error> {
        *out = self.gradient(param)?;
        Ok(())
    }

    /// Evaluate cost *and* gradient at `param` in one call. The default
    /// body delegates to [`CostFunction::cost`] and
    /// [`Gradient::gradient`]; override when shared intermediate work
    /// can be amortized across the two.
    ///
    /// **Contract.** The returned `(cost, gradient)` pair must equal
    /// what [`CostFunction::cost`] and [`Gradient::gradient`] would
    /// return separately at the same `param`. Solvers and the framework
    /// switch freely between the fused call and individual calls
    /// depending on what's needed at a given point; divergence breaks
    /// caching invariants.
    ///
    /// **Eval counting.** One fused call counts as one cost evaluation
    /// *and* one gradient evaluation: it produced both values, in the
    /// work of one fused evaluation.
    fn cost_and_gradient(
        &self,
        param: &Self::Param,
    ) -> Result<(Self::Output, Self::Gradient), Self::Error> {
        Ok((self.cost(param)?, self.gradient(param)?))
    }

    /// Evaluate cost and gradient, writing the gradient into a caller-owned
    /// buffer and returning the cost by value.
    ///
    /// On success, the cost and `gradient` must equal
    /// [`cost_and_gradient`](Self::cost_and_gradient) at `param`, including
    /// the gradient's shape, which must match `param`. The buffer's previous
    /// contents and shape are unspecified; resize or replace it as needed.
    /// On error, its contents are unspecified. The purity and hard-abort
    /// contracts of `cost_and_gradient` also apply here.
    ///
    /// The default calls `cost_and_gradient` once and replaces `gradient`
    /// with the owned result, preserving existing fused overrides. Override
    /// this method to reuse storage and share computation. Overriding only
    /// [`gradient_into`](Self::gradient_into) does not optimize this default
    /// fused path.
    fn cost_and_gradient_into(
        &self,
        param: &Self::Param,
        gradient: &mut Self::Gradient,
    ) -> Result<Self::Output, Self::Error> {
        let (cost, grad) = self.cost_and_gradient(param)?;
        *gradient = grad;
        Ok(cost)
    }
}

/// Finite-sum gradient `(1/|B|) Σ_{i ∈ B} ∇fᵢ(x)` over a chosen subset
/// `B` of component samples. Required by mini-batch stochastic solvers
/// ([`Sgd`](crate::solver::Sgd)),
/// which call it once per step with a fresh batch of indices the solver
/// drew from its own [`ChaCha8Rng`](crate::core::rng::ChaCha8Rng).
///
/// `MiniBatchGradient` is a *subtrait* of [`CostFunction`]: the batch
/// gradient is the gradient of the *average* per-sample loss restricted
/// to `B`, so the parameter and error types are inherited.
///
/// # Contract
///
/// - **Implementor must:** be a *pure* function of `param` and `batch`:
///   evaluating at the same `(param, batch)` twice must return the same
///   `Gradient` (or the same `Err`). Same call-order independence as
///   [`CostFunction::cost`].
/// - **Implementor must:** return the *averaged* batch gradient
///   `(1/|batch|) · Σ_{i ∈ batch} ∇fᵢ(param)`, not the unscaled sum.
///   This convention matches PyTorch/JAX/ensmallen and keeps the
///   solver's learning-rate `α` interpretation independent of batch
///   size: switching `batch_size` does not require rescaling `α`.
/// - **Implementor must:** return a `Gradient` whose shape matches
///   `param`, same as [`Gradient::gradient`].
/// - **Caller (solver) must:** pass a non-empty `batch` whose indices
///   are all in `0..self.n_samples()`. Implementors may rely on this
///   for indexing without bounds checks.
///
/// No fused `batch_cost_and_gradient` is shipped today: vanilla SGD
/// only consumes the gradient, and the only cost it evaluates is the
/// *full* objective via [`CostFunction::cost`] (so the cached
/// `state.cost` reflects the true value at the current iterate, not a
/// noisy batch estimate). Add a fused entry point alongside a solver
/// that consumes per-batch cost.
///
/// # Soft reject vs hard abort
///
/// Same split as the [module docs](self#soft-reject-vs-hard-abort).
/// `MiniBatchGradient::Error` is inherited from [`CostFunction::Error`].
///
/// # Examples
///
/// Linear regression `f(x) = (1/n) Σᵢ (aᵢ·x − bᵢ)²` with per-sample
/// gradient `2 (aᵢ·x − bᵢ) aᵢ`. Storing rows of `A` and entries of
/// `b` on the problem lets `batch_gradient` average over any subset:
///
/// ```
/// use basin::{CostFunction, MiniBatchGradient};
///
/// struct LinReg {
///     rows: Vec<Vec<f64>>,
///     y: Vec<f64>,
/// }
/// impl CostFunction for LinReg {
///     type Param = Vec<f64>;
///     type Output = f64;
///     type Error = std::convert::Infallible;
///     fn cost(&self, x: &Vec<f64>) -> Result<f64, Self::Error> {
///         let n = self.rows.len() as f64;
///         let mut s = 0.0;
///         for (a, &yi) in self.rows.iter().zip(self.y.iter()) {
///             let r = a.iter().zip(x).map(|(ai, xi)| ai * xi).sum::<f64>() - yi;
///             s += r * r;
///         }
///         Ok(s / n)
///     }
/// }
/// impl MiniBatchGradient for LinReg {
///     type Gradient = Vec<f64>;
///     fn n_samples(&self) -> usize {
///         self.rows.len()
///     }
///     fn batch_gradient(
///         &self,
///         x: &Vec<f64>,
///         batch: &[usize],
///     ) -> Result<Vec<f64>, Self::Error> {
///         let inv = 2.0 / batch.len() as f64;
///         let mut g = vec![0.0; x.len()];
///         for &i in batch {
///             let a = &self.rows[i];
///             let r = a.iter().zip(x).map(|(ai, xi)| ai * xi).sum::<f64>()
///                 - self.y[i];
///             for (gj, aj) in g.iter_mut().zip(a) {
///                 *gj += inv * r * aj;
///             }
///         }
///         Ok(g)
///     }
/// }
/// ```
pub trait MiniBatchGradient: CostFunction {
    /// The gradient type. Typically the same as
    /// [`CostFunction::Param`].
    type Gradient;

    /// Number of component samples `n` in the finite-sum objective
    /// `f(x) = (1/n) Σᵢ fᵢ(x)`. Fixed for a given problem instance, so
    /// solvers may cache it once at [`Solver::init`](crate::core::solver::Solver::init).
    fn n_samples(&self) -> usize;

    /// Averaged gradient over a batch of sample indices:
    /// `(1/|batch|) · Σ_{i ∈ batch} ∇fᵢ(param)`.
    ///
    /// `batch` is non-empty and every index satisfies
    /// `i < self.n_samples()` (the solver's responsibility).
    fn batch_gradient(
        &self,
        param: &Self::Param,
        batch: &[usize],
    ) -> Result<Self::Gradient, Self::Error>;

    /// Evaluate the averaged batch gradient into a caller-owned buffer.
    ///
    /// On success, `out` must equal [`batch_gradient`](Self::batch_gradient)
    /// at `(param, batch)`, including its shape, which must match `param`.
    /// Its previous contents and shape are unspecified; resize or replace it
    /// as needed. On error, its contents are unspecified. The purity,
    /// averaging, valid-batch, and hard-abort contracts of `batch_gradient`
    /// also apply here.
    ///
    /// The default replaces `out` with the owned result. Override this method
    /// to reuse storage in repeated evaluations.
    fn batch_gradient_into(
        &self,
        param: &Self::Param,
        batch: &[usize],
        out: &mut Self::Gradient,
    ) -> Result<(), Self::Error> {
        *out = self.batch_gradient(param, batch)?;
        Ok(())
    }
}

/// Vector-valued residual `r(x): Param → Output` for least-squares
/// problems. Required by Gauss-Newton, Levenberg-Marquardt, and any
/// solver that minimizes `½‖r(x)‖²`.
///
/// # Contract
///
/// - **Implementor must:** be a *pure* function of `param`, with the
///   same call-order independence as [`CostFunction::cost`].
/// - Keep the residual length and row order fixed across points unless the
///   solver supports [changing residual rows](#changing-residual-rows).
///   The residual length `m` is independent of the parameter length `n`.
/// - When [`CostFunction`] is also implemented, the cost must agree
///   with the residual under the convention `cost(x) = ½ Σ rᵢ(x)²`,
///   unless the problem documents an unscaled `Σ rᵢ²` form (see e.g.
///   the existing Rosenbrock cost, which is the published unscaled
///   form).
///
/// # Changing residual rows
///
/// With an analytic [`Jacobian`] and a backend that supports dynamic row
/// counts, [`GaussNewton`](crate::GaussNewton),
/// [`LevenbergMarquardt`](crate::LevenbergMarquardt),
/// [`LevenbergMarquardtQr`](crate::LevenbergMarquardtQr),
/// [`BoundedLevenbergMarquardt`](crate::BoundedLevenbergMarquardt), and
/// [`TrustRegionReflective`](crate::TrustRegionReflective) can use different
/// sets of rows at different points. You can omit a row if its residual value
/// and all its Jacobian entries are zero. This preserves the objective and
/// the local least-squares model. Separate residual and Jacobian calls at
/// the same point must use the same rows in the same order.
///
/// Finite-difference Jacobians and derivative checks require the same residual
/// terms in the same positions throughout the stencil. The
/// [least-squares trust region](crate::TrustRegion::least_squares_with),
/// including dogleg, also compares entries by position when the current and
/// trial vectors have equal lengths. Use a fixed slot for each term and fill
/// inactive rows with zeros when these comparisons span changes in the active set.
///
/// # Soft reject vs hard abort
///
/// `Residual` carries its *own* [`Error`](Residual::Error) (independent
/// of [`CostFunction::Error`]); the soft/hard split from the
/// [module docs](self#soft-reject-vs-hard-abort) applies identically.
/// NLLS solvers `?`-propagate residual errors and treat any `Err` as a
/// hard abort.
///
/// # Examples
///
/// ```
/// use basin::Residual;
///
/// // r(x) = (x₀ − 1, x₁ − 2); the least-squares optimum is (1, 2).
/// struct Affine;
/// impl Residual for Affine {
///     type Param = Vec<f64>;
///     type Output = Vec<f64>;
///     type Error = std::convert::Infallible;
///     fn residual(
///         &self,
///         x: &Vec<f64>,
///     ) -> Result<Vec<f64>, std::convert::Infallible> {
///         Ok(vec![x[0] - 1.0, x[1] - 2.0])
///     }
///     fn residual_into(
///         &self,
///         x: &Vec<f64>,
///         out: &mut Vec<f64>,
///     ) -> Result<(), std::convert::Infallible> {
///         out.resize(2, 0.0);
///         out[0] = x[0] - 1.0;
///         out[1] = x[1] - 2.0;
///         Ok(())
///     }
/// }
///
/// assert_eq!(Affine.residual(&vec![0.0, 0.0]).unwrap(), vec![-1.0, -2.0]);
/// ```
pub trait Residual {
    /// The parameter type the residual is defined over (matches
    /// [`CostFunction::Param`]).
    type Param;
    /// The residual vector type. Length is the number of residuals `m`,
    /// independent of `param.len() = n`.
    type Output;
    /// User-chosen hard-abort error. Independent of
    /// [`CostFunction::Error`]: the trait families are orthogonal
    /// (NLLS solvers bind on `Residual` + [`Jacobian`]; first-order
    /// solvers bind on `CostFunction` + [`Gradient`]).
    type Error;

    /// Evaluate the residual at `param`.
    fn residual(
        &self,
        param: &Self::Param,
    ) -> Result<Self::Output, Self::Error>;

    /// Evaluate the residual into a caller-owned buffer.
    ///
    /// On success, `out` must equal [`residual`](Self::residual) at `param`,
    /// including its shape. Its previous contents and shape are unspecified;
    /// resize or replace it as needed. On error, its contents are unspecified.
    /// The purity and hard-abort contracts of `residual` also apply here.
    ///
    /// The default replaces `out` with the owned result. Override this method
    /// to reuse storage in repeated solver and finite-difference evaluations.
    /// Existing implementations need no changes. This does not replace the
    /// fused [`Jacobian::residual_and_jacobian`] callback.
    fn residual_into(
        &self,
        param: &Self::Param,
        out: &mut Self::Output,
    ) -> Result<(), Self::Error> {
        *out = self.residual(param)?;
        Ok(())
    }
}

/// Analytic Jacobian `J(x) = ∂r/∂x: Param → Jacobian` for least-squares
/// solvers (Gauss-Newton, LM, TRF). The associated `Jacobian` matrix
/// type is what lets solvers bound on the linear-algebra ops they need
/// ([`MatVec`](crate::core::math::MatVec),
/// [`LinearSolveSpd`](crate::core::math::LinearSolveSpd), …) without
/// baking in a specific backend or assuming density.
///
/// `Jacobian` is a *subtrait* of [`Residual`]: a Jacobian is the
/// Jacobian *of* a residual, so the parameter and error types are
/// inherited.
///
/// # Contract
///
/// - **Implementor must:** be a *pure* function of `param`, with the
///   same call-order independence as [`CostFunction::cost`].
/// - **Implementor must:** return a matrix of shape `m × n` where
///   `m = residual(param).len()` and `n = param.len()`. Row `i` must
///   differentiate residual entry `i` at that point, and columns follow
///   the parameter order throughout the solve. The
///   [residual contract](Residual#changing-residual-rows) describes when
///   the row count and order can change.
/// - The Jacobian must agree with [`Residual::residual`]: it is the
///   actual derivative, not a finite-difference approximation, unless
///   the implementor accepts the loss in solver convergence behavior.
///
/// # Fused evaluation
///
/// NLLS solvers (Gauss-Newton, LM, TRF) evaluate `r(x)` and `J(x)`
/// together at every accepted iterate, and `r(x)` is usually the
/// dominant cost, with `J(x)` reusing intermediate state (forward-mode
/// AD on the residual graph, FE assembly, simulation adjoints).
/// [`residual_and_jacobian`](Self::residual_and_jacobian) provides the
/// fused entry point. The default body calls [`Residual::residual`] and
/// [`Jacobian::jacobian`] in turn; override when work can be shared.
///
/// # Backends
///
/// Every dense backend pairs its param vector with an honest matrix type:
///
/// - `Param = Vec<f64>` → `Jacobian = `[`DenseMatrix<f64>`](crate::DenseMatrix),
///   the default backend; its [`LinearSolveSpd`](crate::core::math::LinearSolveSpd)
///   is a pure-Rust Cholesky, wasm-clean with no BLAS/LAPACK.
/// - `Param = nalgebra::DVector<f64>` → `Jacobian = nalgebra::DMatrix<f64>`
///   (dense) or `nalgebra_sparse::CscMatrix<f64>` (sparse). Both ride
///   on the `nalgebra` feature.
/// - `Param = faer::Col<f64>` → `Jacobian = faer::Mat<f64>` (dense) or
///   `faer::sparse::SparseColMat<usize, f64>` (sparse). Both ride on
///   the `faer` feature.
/// - `Param = ndarray::Array1<f64>` → `Jacobian = ndarray::Array2<f64>`,
///   on the `ndarray` feature. See [`crate::LinearSolveSpd`] for Cholesky
///   support.
///
/// A least-squares solver's trait bounds require the matrix operations it uses.
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "nalgebra_v0_35")] {
/// use basin::{Jacobian, Residual};
/// use nalgebra::{DMatrix, DVector};
///
/// struct Affine;
/// impl Residual for Affine {
///     type Param = DVector<f64>;
///     type Output = DVector<f64>;
///     type Error = std::convert::Infallible;
///     fn residual(
///         &self,
///         x: &DVector<f64>,
///     ) -> Result<DVector<f64>, std::convert::Infallible> {
///         Ok(DVector::from_vec(vec![x[0] - 1.0, x[1] - 2.0]))
///     }
/// }
/// impl Jacobian for Affine {
///     type Jacobian = DMatrix<f64>;
///     fn jacobian(
///         &self,
///         _x: &DVector<f64>,
///     ) -> Result<DMatrix<f64>, std::convert::Infallible> {
///         Ok(DMatrix::identity(2, 2))
///     }
/// }
///
/// let j = Affine.jacobian(&DVector::from_vec(vec![0.0, 0.0])).unwrap();
/// assert_eq!(j[(0, 0)], 1.0);
/// # }
/// ```
pub trait Jacobian: Residual {
    /// The Jacobian matrix type, shape `m × n`.
    type Jacobian;

    /// Evaluate the Jacobian at `param`.
    fn jacobian(
        &self,
        param: &Self::Param,
    ) -> Result<Self::Jacobian, <Self as Residual>::Error>;

    /// Evaluate the Jacobian into a caller-owned buffer.
    ///
    /// On success, `out` must equal [`jacobian`](Self::jacobian) at `param`,
    /// including its `m × n` shape, where `m` is the residual length and `n`
    /// is the parameter length. Its previous contents and shape are
    /// unspecified; resize or replace it as needed. On error, its contents
    /// are unspecified. The purity and hard-abort contracts of `jacobian`
    /// also apply here.
    ///
    /// The default replaces `out` with the owned result. Override this method
    /// to reuse storage in repeated evaluations. This does not replace the
    /// fused [`residual_and_jacobian`](Self::residual_and_jacobian) callback.
    fn jacobian_into(
        &self,
        param: &Self::Param,
        out: &mut Self::Jacobian,
    ) -> Result<(), <Self as Residual>::Error> {
        *out = self.jacobian(param)?;
        Ok(())
    }

    /// Evaluate residual *and* Jacobian at `param` in one call. The
    /// default body delegates to [`Residual::residual`] and
    /// [`Jacobian::jacobian`]; override when shared intermediate work
    /// can be amortized across the two, common in NLLS where `r(x)`
    /// reuses forward-mode AD state that `J(x)` continues from.
    ///
    /// **Contract.** The returned `(residual, jacobian)` pair must
    /// equal what [`Residual::residual`] and [`Jacobian::jacobian`]
    /// would return separately at the same `param`.
    ///
    /// **Eval counting.** [`Problem::residual_and_jacobian`] charges one
    /// [`EvalCounts::residual_evals`] and one [`EvalCounts::jacobian_evals`],
    /// including when the default body makes separate callback calls.
    fn residual_and_jacobian(
        &self,
        param: &Self::Param,
    ) -> Result<
        (<Self as Residual>::Output, Self::Jacobian),
        <Self as Residual>::Error,
    > {
        Ok((self.residual(param)?, self.jacobian(param)?))
    }

    /// Evaluate residual and Jacobian into caller-owned buffers.
    ///
    /// On success, `residual` and `jacobian` must equal
    /// [`residual_and_jacobian`](Self::residual_and_jacobian) at `param`,
    /// including their shapes: residual length `m` and Jacobian shape
    /// `m × n`, where `n` is the parameter length. The buffers' previous
    /// contents and shapes are unspecified; resize or replace them as needed.
    /// On error, their contents are unspecified. The purity and hard-abort
    /// contracts of `residual_and_jacobian` also apply here.
    ///
    /// The default calls `residual_and_jacobian` once and replaces both
    /// buffers with the owned results, preserving existing fused overrides.
    /// Override this method to reuse storage and share computation.
    /// Overriding only [`Residual::residual_into`] or
    /// [`jacobian_into`](Self::jacobian_into) does not optimize this default
    /// fused path.
    fn residual_and_jacobian_into(
        &self,
        param: &Self::Param,
        residual: &mut <Self as Residual>::Output,
        jacobian: &mut Self::Jacobian,
    ) -> Result<(), <Self as Residual>::Error> {
        let (res, jac) = self.residual_and_jacobian(param)?;
        *residual = res;
        *jacobian = jac;
        Ok(())
    }
}

/// Analytic Hessian `H(x) = ∇²f(x): Param → Hessian` for second-order
/// solvers (Newton, trust-region-Newton). The associated `Hessian`
/// matrix type lets solvers bound on the linear-algebra ops they need
/// ([`LinearSolveSpd`](crate::core::math::LinearSolveSpd),
/// [`SymmetricEigen`](crate::core::math::SymmetricEigen), …) without
/// baking in a backend.
///
/// `Hessian` is a *subtrait* of [`Gradient`] (which is a subtrait of
/// [`CostFunction`]): a Hessian is the second derivative of a cost.
/// The error type is therefore [`CostFunction::Error`].
///
/// # Contract
///
/// - **Implementor must:** be a *pure* function of `param`, with the
///   same call-order independence as [`CostFunction::cost`].
/// - **Implementor must:** return a **symmetric** `n × n` matrix where
///   `n = param.len()`. The `(i, j)` entry is `∂²f / ∂xᵢ∂xⱼ`. Shape is
///   fixed across iterates.
/// - The Hessian must agree with [`CostFunction::cost`] and
///   [`Gradient::gradient`]: it is the actual second derivative, not a
///   finite-difference approximation, unless the implementor accepts
///   the loss in solver convergence behavior.
///
/// # Fused evaluation
///
/// Second-order solvers evaluate `f`, `∇f`, and `∇²f` together at
/// every accepted iterate. The
/// [`cost_and_gradient_and_hessian`](Self::cost_and_gradient_and_hessian)
/// method provides the fused entry point. The default body composes
/// [`Gradient::cost_and_gradient`] with [`Hessian::hessian`]; override
/// when all three share intermediate state.
///
/// # Backends
///
/// Wired up for the LA-heavy backends only, mirroring [`Jacobian`]:
///
/// - `Param = nalgebra::DVector<f64>` → `Hessian = nalgebra::DMatrix<f64>`
///   (rides on the `nalgebra` feature).
/// - `Param = faer::Col<f64>` → `Hessian = faer::Mat<f64>` (rides on
///   the `faer` feature).
///
/// `Vec<f64>` and `ndarray::Array1<f64>` deliberately have no `Hessian`
/// impl. A solver's trait bounds check that the Hessian type provides
/// the matrix operations it uses.
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "nalgebra_v0_35")] {
/// use basin::{CostFunction, Gradient, Hessian};
/// use nalgebra::{DMatrix, DVector};
///
/// // f(x) = x₀² + x₁² has constant Hessian 2·I.
/// struct Sphere;
/// impl CostFunction for Sphere {
///     type Param = DVector<f64>;
///     type Output = f64;
///     type Error = std::convert::Infallible;
///     fn cost(&self, x: &DVector<f64>) -> Result<f64, std::convert::Infallible> {
///         Ok(x.dot(x))
///     }
/// }
/// impl Gradient for Sphere {
///     type Gradient = DVector<f64>;
///     fn gradient(
///         &self,
///         x: &DVector<f64>,
///     ) -> Result<DVector<f64>, std::convert::Infallible> {
///         Ok(2.0 * x)
///     }
/// }
/// impl Hessian for Sphere {
///     type Hessian = DMatrix<f64>;
///     fn hessian(
///         &self,
///         x: &DVector<f64>,
///     ) -> Result<DMatrix<f64>, std::convert::Infallible> {
///         Ok(2.0 * DMatrix::identity(x.len(), x.len()))
///     }
/// }
///
/// let h = Sphere.hessian(&DVector::from_vec(vec![1.0, 1.0])).unwrap();
/// assert_eq!(h[(0, 0)], 2.0);
/// # }
/// ```
pub trait Hessian: Gradient {
    /// The Hessian matrix type, shape `n × n` and symmetric.
    type Hessian;

    /// Evaluate the Hessian at `param`.
    fn hessian(
        &self,
        param: &Self::Param,
    ) -> Result<Self::Hessian, <Self as CostFunction>::Error>;

    /// Evaluate the Hessian into a caller-owned buffer.
    ///
    /// On success, `out` must equal [`hessian`](Self::hessian) at `param`,
    /// including its symmetric `n × n` shape, where `n` is the parameter
    /// length. Its previous contents and shape are unspecified; resize or
    /// replace it as needed. On error, its contents are unspecified. The
    /// purity and hard-abort contracts of `hessian` also apply here.
    ///
    /// The default replaces `out` with the owned result. Override this method
    /// to reuse storage in repeated evaluations. This does not replace the
    /// fused [`cost_and_gradient_and_hessian`](Self::cost_and_gradient_and_hessian)
    /// callback.
    fn hessian_into(
        &self,
        param: &Self::Param,
        out: &mut Self::Hessian,
    ) -> Result<(), <Self as CostFunction>::Error> {
        *out = self.hessian(param)?;
        Ok(())
    }

    /// Evaluate cost, gradient, *and* Hessian at `param` in one call.
    /// The default body delegates to [`Gradient::cost_and_gradient`]
    /// followed by [`Hessian::hessian`]; override when all three share
    /// intermediate work.
    ///
    /// **Contract.** The returned triple must equal what the three
    /// methods would return separately at the same `param`.
    #[allow(clippy::type_complexity)]
    fn cost_and_gradient_and_hessian(
        &self,
        param: &Self::Param,
    ) -> Result<
        (
            <Self as CostFunction>::Output,
            <Self as Gradient>::Gradient,
            Self::Hessian,
        ),
        <Self as CostFunction>::Error,
    > {
        let (cost, grad) = self.cost_and_gradient(param)?;
        Ok((cost, grad, self.hessian(param)?))
    }

    /// Evaluate cost, gradient, and Hessian, writing derivatives into
    /// caller-owned buffers and returning the cost by value.
    ///
    /// On success, the cost, `gradient`, and `hessian` must equal
    /// [`cost_and_gradient_and_hessian`](Self::cost_and_gradient_and_hessian)
    /// at `param`, including their shapes: gradient length `n` and symmetric
    /// Hessian shape `n × n`, where `n` is the parameter length. The buffers'
    /// previous contents and shapes are unspecified; resize or replace them
    /// as needed. On error, their contents are unspecified. The purity and
    /// hard-abort contracts of `cost_and_gradient_and_hessian` also apply here.
    ///
    /// The default calls `cost_and_gradient_and_hessian` once and replaces
    /// both buffers with the owned results, preserving existing fused
    /// overrides. Override this method to reuse storage and share computation.
    /// Overriding only [`Gradient::gradient_into`] or
    /// [`hessian_into`](Self::hessian_into) does not optimize this default
    /// fused path. Overriding only [`Gradient::cost_and_gradient_into`] does
    /// not optimize it either.
    fn cost_and_gradient_and_hessian_into(
        &self,
        param: &Self::Param,
        gradient: &mut Self::Gradient,
        hessian: &mut Self::Hessian,
    ) -> Result<<Self as CostFunction>::Output, <Self as CostFunction>::Error>
    {
        let (cost, grad, hess) = self.cost_and_gradient_and_hessian(param)?;
        *gradient = grad;
        *hessian = hess;
        Ok(cost)
    }
}

/// Matrix-free Hessian-vector products: `v ↦ ∇²f(param) · v`.
///
/// Implement this when the Hessian is too large to form (or a product is
/// simply cheaper), so matrix-free solvers like
/// [`TrustRegion`](crate::solver::TrustRegion) in
/// [`MatrixFree`](crate::solver::trust_region::MatrixFree) mode can drive
/// second-order optimization without a matrix type anywhere. Deliberately
/// *not* a subtrait of [`Hessian`]: the point is problems that cannot (or
/// should not) materialize `∇²f`.
///
/// # Contract
///
/// - The product must equal `∇²f(param) · v` for the *same* `f` whose
///   derivative the [`Gradient`] impl returns.
/// - It must be a pure function of `(param, v)` and linear in `v`.
///
/// Standard sources of an implementation are analytic derivation,
/// reverse-over-forward automatic differentiation, and the
/// gradient-difference approximation `(∇f(x + h v) − ∇f(x)) / h`
/// (Nocedal & Wright, 2nd ed., eq. 8.20); the latter ships as
/// [`forward_difference_hessian_product`](crate::core::numdiff::forward_difference_hessian_product)
/// and its central-difference sibling.
///
/// # Backends
///
/// No matrix type is involved, so there is nothing to wire per backend:
/// any `Param` works, including `Vec<f64>` and `ndarray::Array1<f64>`,
/// which have no [`Hessian`] impl at all.
///
/// A problem that also implements [`Hessian`] with a
/// [`MatVec`](crate::core::math::MatVec)-capable matrix can forward:
/// `fn hessian_product(&self, x, v) { Ok(self.hessian(x)?.matvec(v)) }`.
/// There is deliberately no blanket impl doing this, so such problems can
/// still provide a cheaper hand-written product.
///
/// # Examples
///
/// ```
/// use basin::{CostFunction, Gradient, HessianProduct};
///
/// // f(x) = x₀² + x₁² has constant Hessian 2·I, so ∇²f(x)·v = 2·v.
/// struct Sphere;
/// impl CostFunction for Sphere {
///     type Param = Vec<f64>;
///     type Output = f64;
///     type Error = std::convert::Infallible;
///     fn cost(&self, x: &Vec<f64>) -> Result<f64, std::convert::Infallible> {
///         Ok(x.iter().map(|xi| xi * xi).sum())
///     }
/// }
/// impl Gradient for Sphere {
///     type Gradient = Vec<f64>;
///     fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, std::convert::Infallible> {
///         Ok(x.iter().map(|xi| 2.0 * xi).collect())
///     }
/// }
/// impl HessianProduct for Sphere {
///     fn hessian_product(
///         &self,
///         _x: &Vec<f64>,
///         v: &Vec<f64>,
///     ) -> Result<Vec<f64>, std::convert::Infallible> {
///         Ok(v.iter().map(|vi| 2.0 * vi).collect())
///     }
/// }
///
/// let hv = Sphere.hessian_product(&vec![3.0, 4.0], &vec![1.0, 0.0]).unwrap();
/// assert_eq!(hv, vec![2.0, 0.0]);
/// ```
pub trait HessianProduct: Gradient {
    /// Evaluate the Hessian-vector product `∇²f(param) · v`.
    fn hessian_product(
        &self,
        param: &Self::Param,
        v: &Self::Param,
    ) -> Result<<Self as Gradient>::Gradient, <Self as CostFunction>::Error>;

    /// Evaluate the Hessian-vector product into a caller-owned buffer.
    ///
    /// On success, `out` must equal
    /// [`hessian_product`](Self::hessian_product) at `(param, v)`, including
    /// its shape, which must match `param`. The direction `v` must also match
    /// `param` in shape. The previous contents and shape of `out` are
    /// unspecified; resize or replace it as needed. On error, its contents
    /// are unspecified. The purity, linearity, and hard-abort contracts of
    /// `hessian_product` also apply here.
    ///
    /// The default replaces `out` with the owned result. Override this method
    /// to reuse storage in repeated evaluations.
    fn hessian_product_into(
        &self,
        param: &Self::Param,
        v: &Self::Param,
        out: &mut <Self as Gradient>::Gradient,
    ) -> Result<(), <Self as CostFunction>::Error> {
        *out = self.hessian_product(param, v)?;
        Ok(())
    }
}

/// Apply the Jacobian of the raw residual at `x` to a parameter-space direction.
/// The result lies in residual space. The product is linear in the direction.
pub trait JacobianProduct: Residual {
    /// Evaluate the product at `x`.
    fn jacobian_product(
        &self,
        x: &Self::Param,
        v: &Self::Param,
    ) -> Result<Self::Output, Self::Error>;

    /// Write the product into caller-owned storage. The default replaces it.
    fn jacobian_product_into(
        &self,
        x: &Self::Param,
        v: &Self::Param,
        out: &mut Self::Output,
    ) -> Result<(), Self::Error> {
        *out = self.jacobian_product(x, v)?;
        Ok(())
    }
}

/// Apply the transpose of the raw residual Jacobian at `x` to a residual-space direction.
/// The result lies in parameter space. The product is linear in the direction.
pub trait TransposeJacobianProduct: Residual {
    /// Evaluate the product at `x`.
    fn transpose_jacobian_product(
        &self,
        x: &Self::Param,
        v: &Self::Output,
    ) -> Result<Self::Param, Self::Error>;

    /// Write the product into caller-owned storage. The default replaces it.
    fn transpose_jacobian_product_into(
        &self,
        x: &Self::Param,
        v: &Self::Output,
        out: &mut Self::Param,
    ) -> Result<(), Self::Error> {
        *out = self.transpose_jacobian_product(x, v)?;
        Ok(())
    }
}

/// Per-kind evaluation counters carried by [`Problem`].
///
/// One field per counted request category. The
/// [`Executor`](crate::core::executor::Executor) mirrors these onto the
/// solver `State` after every successful
/// [`Solver::next_iter`](crate::core::solver::Solver::next_iter) /
/// [`Solver::init`](crate::core::solver::Solver::init), with the per-state
/// rule defined by the state's [`CountsMirror`](crate::core::state::CountsMirror)
/// impl. The wrapper itself is authoritative; the state mirror is the
/// "available-everywhere" view that termination criteria and
/// [`OptimizationResult`](crate::core::executor::OptimizationResult) read.
///
/// Counts record callback requests at the [`Problem`] boundary. Each attempted
/// request charges its category before evaluation; fused requests charge each
/// category they produce, and batches charge every submitted item even on
/// failure. Calls made internally by a callback or derivative adapter are not
/// counted separately. For example, a [`FiniteDiff`](crate::FiniteDiff)
/// gradient request increments `gradient_evals` once without adding its
/// internal objective probes to `cost_evals`. Evaluation budgets use these
/// request counts, including when summing them with [`total_work`](Self::total_work).
///
/// Additional counters may be added in future releases. Construct counters
/// with [`Default`] and assign individual fields; include `..` when
/// destructuring:
///
/// ```
/// use basin::EvalCounts;
///
/// let mut counts = EvalCounts::default();
/// counts.cost_evals = 3;
/// let EvalCounts { cost_evals, .. } = counts;
/// assert_eq!(cost_evals, 3);
/// ```
///
/// Struct literals, including struct update syntax, are unavailable outside
/// Basin:
///
/// ```compile_fail,E0639
/// let counts = basin::EvalCounts { ..Default::default() };
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EvalCounts {
    /// [`CostFunction::cost`] calls (including the cost side of fused
    /// [`Gradient::cost_and_gradient`]/[`Hessian::cost_and_gradient_and_hessian`]).
    pub cost_evals: u64,
    /// [`Gradient::gradient`] calls (including the gradient side of fused
    /// calls).
    pub gradient_evals: u64,
    /// [`Residual::residual`] calls, including the residual side of fused
    /// [`Jacobian::residual_and_jacobian`].
    pub residual_evals: u64,
    /// [`Jacobian::jacobian`] calls, including the Jacobian side of fused calls.
    pub jacobian_evals: u64,
    /// [`Hessian::hessian`] calls (including the Hessian side of fused
    /// calls).
    pub hessian_evals: u64,
    /// [`HessianProduct::hessian_product`] calls. One call is one
    /// Hessian-vector product — `O(n)` work, roughly one gradient — as
    /// opposed to [`hessian_evals`](Self::hessian_evals), where one call
    /// forms the full `O(n²)` matrix.
    pub hessian_product_evals: u64,
    /// Attempted Jacobian-vector products.
    pub jacobian_product_evals: u64,
    /// Attempted transpose-Jacobian-vector products.
    pub transpose_jacobian_product_evals: u64,
    /// Attempted nonlinear constraint value requests, one per equality or
    /// inequality block callback invoked.
    pub constraint_value_evals: u64,
    /// Attempted [`ConstraintJacobian::constraint_jacobian`](crate::ConstraintJacobian::constraint_jacobian)
    /// requests, one per callback covering all declared nonlinear blocks.
    pub constraint_jacobian_evals: u64,
}

/// A raw evaluation category or the explicitly named sum of all categories.
///
/// Used by [`Executor::max_evaluations`](crate::Executor::max_evaluations).
/// Fused calls charge each category they produce, and batches charge submitted
/// work even when evaluation fails. These metrics use the problem wrapper's counts.
/// Raw-budget checks report individual categories before total work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum EvaluationKind {
    /// Cost-function evaluations.
    Cost,
    /// Gradient evaluations, including mini-batch gradients.
    Gradient,
    /// Least-squares residual evaluations.
    Residual,
    /// Least-squares residual Jacobian evaluations.
    Jacobian,
    /// Hessian evaluations.
    Hessian,
    /// Hessian-vector products.
    HessianProduct,
    /// Sum of all categories, as in [`EvalCounts::total_work`].
    TotalWork,
    // Append new variants to preserve existing Serde indices.
    /// Jacobian-vector products.
    JacobianProduct,
    /// Products with the transpose of a Jacobian.
    TransposeJacobianProduct,
    /// Nonlinear constraint value evaluations, one per block callback.
    ConstraintValues,
    /// Nonlinear constraint Jacobian evaluations.
    ConstraintJacobian,
}

impl EvaluationKind {
    pub(crate) const ALL: [Self; 11] = [
        Self::Cost,
        Self::Gradient,
        Self::Residual,
        Self::Jacobian,
        Self::Hessian,
        Self::HessianProduct,
        Self::JacobianProduct,
        Self::TransposeJacobianProduct,
        Self::ConstraintValues,
        Self::ConstraintJacobian,
        Self::TotalWork,
    ];

    pub(crate) fn count(self, counts: &EvalCounts) -> u64 {
        match self {
            Self::Cost => counts.cost_evals,
            Self::Gradient => counts.gradient_evals,
            Self::Residual => counts.residual_evals,
            Self::Jacobian => counts.jacobian_evals,
            Self::Hessian => counts.hessian_evals,
            Self::HessianProduct => counts.hessian_product_evals,
            Self::JacobianProduct => counts.jacobian_product_evals,
            Self::TransposeJacobianProduct => {
                counts.transpose_jacobian_product_evals
            }
            Self::ConstraintValues => counts.constraint_value_evals,
            Self::ConstraintJacobian => counts.constraint_jacobian_evals,
            Self::TotalWork => counts.total_work(),
        }
    }
}

impl EvalCounts {
    /// Sum all callback-request categories at the [`Problem`] boundary.
    ///
    /// Fused requests contribute once per category. Internal adapter calls,
    /// including finite-difference probes, are not added separately, so this
    /// sum does not measure all underlying function evaluations.
    pub fn total_work(&self) -> u64 {
        self.cost_evals
            + self.gradient_evals
            + self.residual_evals
            + self.jacobian_evals
            + self.hessian_evals
            + self.hessian_product_evals
            + self.jacobian_product_evals
            + self.transpose_jacobian_product_evals
            + self.constraint_value_evals
            + self.constraint_jacobian_evals
    }

    /// Componentwise `self − base`. Used by
    /// [`run_loop_with_control`](crate::core::executor::run_loop_with_control) to compute the
    /// per-run delta when an outer solver passes its wrapper to an inner.
    pub fn delta_since(&self, base: &EvalCounts) -> EvalCounts {
        EvalCounts {
            cost_evals: self.cost_evals - base.cost_evals,
            gradient_evals: self.gradient_evals - base.gradient_evals,
            residual_evals: self.residual_evals - base.residual_evals,
            jacobian_evals: self.jacobian_evals - base.jacobian_evals,
            hessian_evals: self.hessian_evals - base.hessian_evals,
            hessian_product_evals: self.hessian_product_evals
                - base.hessian_product_evals,
            jacobian_product_evals: self.jacobian_product_evals
                - base.jacobian_product_evals,
            transpose_jacobian_product_evals: self
                .transpose_jacobian_product_evals
                - base.transpose_jacobian_product_evals,
            constraint_value_evals: self.constraint_value_evals
                - base.constraint_value_evals,
            constraint_jacobian_evals: self.constraint_jacobian_evals
                - base.constraint_jacobian_evals,
        }
    }

    /// Componentwise `self + other`. Used by composed solvers that drive an
    /// inner against a *different* problem type (an adapter like
    /// [`LogBarrier`](crate::core::barrier::LogBarrier) or
    /// [`AugmentedLagrangian`](crate::core::augmented_lagrangian::AugmentedLagrangian)):
    /// they construct a fresh inner [`Problem`] and merge its counts back
    /// into the outer's wrapper after [`run_loop_with_control`](crate::core::executor::run_loop_with_control).
    pub fn add(&mut self, other: &EvalCounts) {
        self.cost_evals += other.cost_evals;
        self.gradient_evals += other.gradient_evals;
        self.residual_evals += other.residual_evals;
        self.jacobian_evals += other.jacobian_evals;
        self.hessian_evals += other.hessian_evals;
        self.hessian_product_evals += other.hessian_product_evals;
        self.jacobian_product_evals += other.jacobian_product_evals;
        self.transpose_jacobian_product_evals +=
            other.transpose_jacobian_product_evals;
        self.constraint_value_evals += other.constraint_value_evals;
        self.constraint_jacobian_evals += other.constraint_jacobian_evals;
    }
}

/// Counting wrapper that solvers receive instead of `&P` directly.
///
/// Every evaluation method on [`Problem`] charges the relevant [`EvalCounts`]
/// category before delegating to the inner problem. Solvers must evaluate
/// through these methods or explicitly account for adapter-problem composition
/// as described below. Calls made internally by the wrapped callback or
/// derivative adapter do not cross this boundary and are not counted separately.
/// The [`Executor`](crate::core::executor::Executor) wraps the user's
/// problem once in [`Executor::new`](crate::core::executor::Executor::new)
/// and mirrors [`counts`](Self::counts) onto the solver `State` after
/// every successful
/// [`Solver::init`](crate::core::solver::Solver::init) /
/// [`Solver::next_iter`](crate::core::solver::Solver::next_iter).
///
/// # Composition
///
/// Outer solvers that drive an inner solver receive their own
/// `&mut Problem<P>` in `next_iter`. Two shapes are supported:
///
/// - **Same-problem inner** (e.g.
///   [`CmaInject`](crate::solver::CmaInject)): the outer passes its own
///   `&mut Problem<P>` straight through to the inner via
///   [`run_loop_with_control`](crate::core::executor::run_loop_with_control). Inner counts flow
///   into the outer's wrapper transparently; no explicit roll-up. Inner
///   `state` counts reflect per-run work (snapshot-relative, computed by
///   [`run_loop_with_control`](crate::core::executor::run_loop_with_control)).
/// - **Adapter-problem inner** (e.g.
///   [`BarrierMethod`](crate::solver::BarrierMethod) /
///   [`AugmentedLagrangianMethod`](crate::solver::AugmentedLagrangianMethod)):
///   the outer constructs a fresh `Problem::new(adapter)` around its
///   adapter type, runs the inner against it, then folds the inner's
///   counts back into the outer's wrapper via
///   [`EvalCounts::add`].
///
/// # Error path
///
/// Counters bump **before** the delegated inner call. A mid-call `Err`
/// therefore still leaves the wrapper count incremented: the wrapper is
/// authoritative even on the hard-abort path, where the state mirror may
/// be stale. Observers can read the authoritative wrapper count via
/// [`counts`](Self::counts) regardless.
pub struct Problem<P> {
    inner: P,
    counts: EvalCounts,
}

impl<P> Problem<P> {
    /// Wrap `inner` with fresh zero counters.
    pub fn new(inner: P) -> Self {
        Self {
            inner,
            counts: EvalCounts::default(),
        }
    }

    /// Read-only access to the wrapped problem. Used by composed solvers
    /// to build adapter problems (`LogBarrier::new(wrapper.inner(), μ)`,
    /// `AugmentedLagrangian::new(wrapper.inner(), …)`) and by callers that
    /// need to read non-evaluation methods (e.g.
    /// [`BoxBounds::lower`](crate::core::constraint::BoxBounds::lower)).
    pub fn inner(&self) -> &P {
        &self.inner
    }

    /// Current evaluation counters. The wrapper is authoritative;
    /// observers can read counts here even on `Err` paths where the
    /// state mirror has not refreshed.
    pub fn counts(&self) -> &EvalCounts {
        &self.counts
    }

    /// Mutable access to the wrapper's counters. Used by composed solvers
    /// that drive an inner against an *adapter problem*: after
    /// [`run_loop_with_control`](crate::core::executor::run_loop_with_control) returns the inner
    /// wrapper, the outer calls
    /// `outer.counts_mut().add(inner.counts())` to fold the inner's
    /// per-run work into its own.
    pub fn counts_mut(&mut self) -> &mut EvalCounts {
        &mut self.counts
    }

    /// Consume the wrapper and return the inner problem.
    pub fn into_inner(self) -> P {
        self.inner
    }
}

impl<P: CostFunction> Problem<P> {
    /// Counted [`CostFunction::cost`].
    pub fn cost(&mut self, param: &P::Param) -> Result<P::Output, P::Error> {
        self.counts.cost_evals += 1;
        self.inner.cost(param)
    }

    /// Evaluate a cost batch on the calling thread in input order.
    ///
    /// Counts the full submitted batch, including when a callback returns an error.
    pub fn cost_batch(
        &mut self,
        params: &[P::Param],
    ) -> Result<Vec<P::Output>, P::Error> {
        self.counts.cost_evals += params.len() as u64;
        params.iter().map(|p| self.inner.cost(p)).collect()
    }

    /// Evaluate a cost batch on the active Rayon pool and return costs in input order.
    ///
    /// Counts the full submitted batch, including when a callback returns an error.
    #[cfg(feature = "parallel")]
    pub fn cost_batch_parallel(
        &mut self,
        params: &[P::Param],
    ) -> Result<Vec<P::Output>, P::Error>
    where
        P: Sync,
        P::Param: Sync,
        P::Output: Send,
        P::Error: Send,
    {
        self.counts.cost_evals += params.len() as u64;
        let inner = &self.inner;
        crate::core::parallel::try_map_slice_with(
            params,
            || (),
            |(), p| inner.cost(p),
        )
    }
}

impl<P: Gradient> Problem<P> {
    // Associated outputs need not support construction. Seed missing storage
    // with one owned request, then honor in-place overrides on every reuse.
    pub(crate) fn gradient_reusing(
        &mut self,
        param: &P::Param,
        buffer: Option<P::Gradient>,
    ) -> Result<P::Gradient, P::Error> {
        match buffer {
            Some(mut out) => {
                self.gradient_into(param, &mut out)?;
                Ok(out)
            }
            None => self.gradient(param),
        }
    }
    pub(crate) fn cost_and_gradient_reusing(
        &mut self,
        param: &P::Param,
        buffer: Option<P::Gradient>,
    ) -> Result<(P::Output, P::Gradient), P::Error> {
        match buffer {
            Some(mut out) => {
                let cost = self.cost_and_gradient_into(param, &mut out)?;
                Ok((cost, out))
            }
            None => self.cost_and_gradient(param),
        }
    }

    /// Counted [`Gradient::gradient_into`], including failing requests.
    pub fn gradient_into(
        &mut self,
        param: &P::Param,
        out: &mut P::Gradient,
    ) -> Result<(), P::Error> {
        self.counts.gradient_evals += 1;
        self.inner.gradient_into(param, out)
    }

    /// Counted [`Gradient::cost_and_gradient_into`]. Charges one cost and
    /// one gradient request, including when the fused callback fails.
    pub fn cost_and_gradient_into(
        &mut self,
        param: &P::Param,
        grad: &mut P::Gradient,
    ) -> Result<P::Output, P::Error> {
        self.counts.cost_evals += 1;
        self.counts.gradient_evals += 1;
        self.inner.cost_and_gradient_into(param, grad)
    }

    /// Counted [`Gradient::gradient`].
    pub fn gradient(
        &mut self,
        param: &P::Param,
    ) -> Result<P::Gradient, P::Error> {
        self.counts.gradient_evals += 1;
        self.inner.gradient(param)
    }

    /// Counted [`Gradient::cost_and_gradient`]: bumps both
    /// [`EvalCounts::cost_evals`] and
    /// [`EvalCounts::gradient_evals`] in one place, so the
    /// "one fused call counts as one of each" rule lives in exactly one
    /// spot.
    pub fn cost_and_gradient(
        &mut self,
        param: &P::Param,
    ) -> Result<(P::Output, P::Gradient), P::Error> {
        self.counts.cost_evals += 1;
        self.counts.gradient_evals += 1;
        self.inner.cost_and_gradient(param)
    }
}

impl<P: MiniBatchGradient> Problem<P> {
    pub(crate) fn batch_gradient_reusing(
        &mut self,
        param: &P::Param,
        batch: &[usize],
        buffer: Option<P::Gradient>,
    ) -> Result<P::Gradient, P::Error> {
        match buffer {
            Some(mut out) => {
                self.batch_gradient_into(param, batch, &mut out)?;
                Ok(out)
            }
            None => self.batch_gradient(param, batch),
        }
    }

    /// Counted [`MiniBatchGradient::batch_gradient_into`]. Charges one gradient
    /// request regardless of batch size, including failing requests.
    pub fn batch_gradient_into(
        &mut self,
        param: &P::Param,
        batch: &[usize],
        out: &mut P::Gradient,
    ) -> Result<(), P::Error> {
        self.counts.gradient_evals += 1;
        self.inner.batch_gradient_into(param, batch, out)
    }

    /// Counted [`MiniBatchGradient::batch_gradient`]: one call bumps
    /// [`EvalCounts::gradient_evals`] by one, regardless of batch
    /// size, the same convention as [`Gradient::gradient`] (one *call* is
    /// one gradient evaluation; the per-sample work is implementation
    /// detail).
    pub fn batch_gradient(
        &mut self,
        param: &P::Param,
        batch: &[usize],
    ) -> Result<<P as MiniBatchGradient>::Gradient, P::Error> {
        self.counts.gradient_evals += 1;
        self.inner.batch_gradient(param, batch)
    }
}

impl<P: Residual> Problem<P> {
    /// Counted [`Residual::residual`].
    pub fn residual(
        &mut self,
        param: &P::Param,
    ) -> Result<<P as Residual>::Output, <P as Residual>::Error> {
        self.counts.residual_evals += 1;
        self.inner.residual(param)
    }

    /// Counted [`Residual::residual_into`]. One request charges one residual
    /// evaluation, including when the callback fails.
    pub fn residual_into(
        &mut self,
        param: &P::Param,
        out: &mut P::Output,
    ) -> Result<(), P::Error> {
        self.counts.residual_evals += 1;
        self.inner.residual_into(param, out)
    }
}

impl<P: Jacobian> Problem<P> {
    /// Counted [`Jacobian::jacobian_into`], including failing requests.
    pub fn jacobian_into(
        &mut self,
        param: &P::Param,
        out: &mut P::Jacobian,
    ) -> Result<(), P::Error> {
        self.counts.jacobian_evals += 1;
        self.inner.jacobian_into(param, out)
    }

    /// Counted [`Jacobian::residual_and_jacobian_into`]. Charges one residual
    /// and one Jacobian request, including failing fused requests.
    pub fn residual_and_jacobian_into(
        &mut self,
        param: &P::Param,
        res: &mut P::Output,
        jac: &mut P::Jacobian,
    ) -> Result<(), P::Error> {
        self.counts.residual_evals += 1;
        self.counts.jacobian_evals += 1;
        self.inner.residual_and_jacobian_into(param, res, jac)
    }

    /// Counted [`Jacobian::jacobian`].
    pub fn jacobian(
        &mut self,
        param: &P::Param,
    ) -> Result<P::Jacobian, <P as Residual>::Error> {
        self.counts.jacobian_evals += 1;
        self.inner.jacobian(param)
    }

    /// Counted [`Jacobian::residual_and_jacobian`]: bumps both
    /// [`EvalCounts::residual_evals`] and
    /// [`EvalCounts::jacobian_evals`].
    pub fn residual_and_jacobian(
        &mut self,
        param: &P::Param,
    ) -> Result<(<P as Residual>::Output, P::Jacobian), <P as Residual>::Error>
    {
        self.counts.residual_evals += 1;
        self.counts.jacobian_evals += 1;
        self.inner.residual_and_jacobian(param)
    }
}

impl<P: JacobianProduct> Problem<P> {
    /// Counted [`JacobianProduct::jacobian_product`], including failing requests.
    pub fn jacobian_product(
        &mut self,
        x: &P::Param,
        v: &P::Param,
    ) -> Result<P::Output, P::Error> {
        self.counts.jacobian_product_evals += 1;
        self.inner.jacobian_product(x, v)
    }

    /// Counted [`JacobianProduct::jacobian_product_into`], including failing requests.
    pub fn jacobian_product_into(
        &mut self,
        x: &P::Param,
        v: &P::Param,
        out: &mut P::Output,
    ) -> Result<(), P::Error> {
        self.counts.jacobian_product_evals += 1;
        self.inner.jacobian_product_into(x, v, out)
    }
}

impl<P: TransposeJacobianProduct> Problem<P> {
    /// Counted [`TransposeJacobianProduct::transpose_jacobian_product`], including failing requests.
    pub fn transpose_jacobian_product(
        &mut self,
        x: &P::Param,
        v: &P::Output,
    ) -> Result<P::Param, P::Error> {
        self.counts.transpose_jacobian_product_evals += 1;
        self.inner.transpose_jacobian_product(x, v)
    }

    /// Counted [`TransposeJacobianProduct::transpose_jacobian_product_into`], including failing requests.
    pub fn transpose_jacobian_product_into(
        &mut self,
        x: &P::Param,
        v: &P::Output,
        out: &mut P::Param,
    ) -> Result<(), P::Error> {
        self.counts.transpose_jacobian_product_evals += 1;
        self.inner.transpose_jacobian_product_into(x, v, out)
    }
}

impl<P: Hessian> Problem<P> {
    /// Counted [`Hessian::hessian_into`], including failing requests.
    pub fn hessian_into(
        &mut self,
        param: &P::Param,
        out: &mut P::Hessian,
    ) -> Result<(), P::Error> {
        self.counts.hessian_evals += 1;
        self.inner.hessian_into(param, out)
    }

    /// Counted [`Hessian::cost_and_gradient_and_hessian_into`]. Charges one
    /// request in each category, including failing fused requests.
    pub fn cost_and_gradient_and_hessian_into(
        &mut self,
        param: &P::Param,
        grad: &mut P::Gradient,
        hess: &mut P::Hessian,
    ) -> Result<P::Output, P::Error> {
        self.counts.cost_evals += 1;
        self.counts.gradient_evals += 1;
        self.counts.hessian_evals += 1;
        self.inner
            .cost_and_gradient_and_hessian_into(param, grad, hess)
    }

    /// Counted [`Hessian::hessian`].
    pub fn hessian(
        &mut self,
        param: &P::Param,
    ) -> Result<P::Hessian, <P as CostFunction>::Error> {
        self.counts.hessian_evals += 1;
        self.inner.hessian(param)
    }

    /// Counted [`Hessian::cost_and_gradient_and_hessian`]: bumps
    /// [`EvalCounts::cost_evals`],
    /// [`EvalCounts::gradient_evals`], and
    /// [`EvalCounts::hessian_evals`].
    #[allow(clippy::type_complexity)]
    pub fn cost_and_gradient_and_hessian(
        &mut self,
        param: &P::Param,
    ) -> Result<
        (
            <P as CostFunction>::Output,
            <P as Gradient>::Gradient,
            P::Hessian,
        ),
        <P as CostFunction>::Error,
    > {
        self.counts.cost_evals += 1;
        self.counts.gradient_evals += 1;
        self.counts.hessian_evals += 1;
        self.inner.cost_and_gradient_and_hessian(param)
    }
}

impl<P: HessianProduct> Problem<P> {
    /// Counted [`HessianProduct::hessian_product_into`], including failing requests.
    pub fn hessian_product_into(
        &mut self,
        param: &P::Param,
        v: &P::Param,
        out: &mut P::Gradient,
    ) -> Result<(), P::Error> {
        self.counts.hessian_product_evals += 1;
        self.inner.hessian_product_into(param, v, out)
    }

    /// Counted [`HessianProduct::hessian_product`].
    pub fn hessian_product(
        &mut self,
        param: &P::Param,
        v: &P::Param,
    ) -> Result<<P as Gradient>::Gradient, <P as CostFunction>::Error> {
        self.counts.hessian_product_evals += 1;
        self.inner.hessian_product(param, v)
    }
}

#[cfg(test)]
mod problem_wrapper_tests {
    use super::*;

    struct Sphere;

    impl crate::Constraints for Sphere {
        type Set = crate::NoConstraints;
        fn constraints(
            &self,
        ) -> <Self::Set as crate::ConstraintDescription>::Borrowed<'_> {
            crate::ConstraintSet::new()
        }
    }
    impl CostFunction for Sphere {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = std::convert::Infallible;
        fn cost(&self, x: &Vec<f64>) -> Result<f64, std::convert::Infallible> {
            Ok(x.iter().map(|xi| xi * xi).sum())
        }
    }
    impl Gradient for Sphere {
        type Gradient = Vec<f64>;
        fn gradient(
            &self,
            x: &Vec<f64>,
        ) -> Result<Vec<f64>, std::convert::Infallible> {
            Ok(x.iter().map(|xi| 2.0 * xi).collect())
        }
    }

    #[test]
    fn counts_cost_calls() {
        let mut p = Problem::new(Sphere);
        let _ = p.cost(&vec![1.0, 2.0]).unwrap();
        let _ = p.cost(&vec![0.0, 0.0]).unwrap();
        assert_eq!(p.counts().cost_evals, 2);
        assert_eq!(p.counts().gradient_evals, 0);
    }

    #[test]
    fn counts_gradient_calls() {
        let mut p = Problem::new(Sphere);
        let _ = p.gradient(&vec![1.0, 2.0]).unwrap();
        assert_eq!(p.counts().cost_evals, 0);
        assert_eq!(p.counts().gradient_evals, 1);
    }

    #[test]
    fn fused_counts_as_one_of_each() {
        let mut p = Problem::new(Sphere);
        let _ = p.cost_and_gradient(&vec![1.0, 2.0]).unwrap();
        assert_eq!(p.counts().cost_evals, 1);
        assert_eq!(p.counts().gradient_evals, 1);
    }

    #[test]
    fn delta_since_subtracts_componentwise() {
        let mut p = Problem::new(Sphere);
        let _ = p.cost(&vec![1.0]);
        let base = *p.counts();
        let _ = p.cost_and_gradient(&vec![1.0]).unwrap();
        let _ = p.gradient(&vec![1.0]).unwrap();
        let delta = p.counts().delta_since(&base);
        assert_eq!(delta.cost_evals, 1);
        assert_eq!(delta.gradient_evals, 2);
    }

    #[test]
    fn total_work_sums_all_kinds() {
        let mut p = Problem::new(Sphere);
        let _ = p.cost(&vec![1.0]).unwrap();
        let _ = p.gradient(&vec![1.0]).unwrap();
        assert_eq!(p.counts().total_work(), 2);
    }

    #[test]
    fn add_merges_componentwise() {
        let mut a = EvalCounts {
            cost_evals: 3,
            gradient_evals: 1,
            ..EvalCounts::default()
        };
        let b = EvalCounts {
            cost_evals: 2,
            jacobian_evals: 5,
            ..EvalCounts::default()
        };
        a.add(&b);
        assert_eq!(a.cost_evals, 5);
        assert_eq!(a.gradient_evals, 1);
        assert_eq!(a.jacobian_evals, 5);
    }

    impl HessianProduct for Sphere {
        fn hessian_product(
            &self,
            _x: &Vec<f64>,
            v: &Vec<f64>,
        ) -> Result<Vec<f64>, std::convert::Infallible> {
            Ok(v.iter().map(|vi| 2.0 * vi).collect())
        }
    }

    #[test]
    fn counts_hessian_product_calls() {
        let mut p = Problem::new(Sphere);
        let hv = p.hessian_product(&vec![1.0, 2.0], &vec![1.0, 0.0]).unwrap();
        assert_eq!(hv, vec![2.0, 0.0]);
        assert_eq!(p.counts().hessian_product_evals, 1);
        assert_eq!(p.counts().cost_evals, 0);
        assert_eq!(p.counts().gradient_evals, 0);
        assert_eq!(p.counts().hessian_evals, 0);
        assert_eq!(p.counts().total_work(), 1);
    }
}
