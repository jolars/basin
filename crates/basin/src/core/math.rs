//! Math abstraction the solvers depend on.
//!
//! The operations are organized into two tiers.
//!
//! - **Vector tier** (this module): small ops every backend can implement
//!   well: [`ScaledAdd`], [`NormSquared`], [`NormInfinity`], [`Dot`],
//!   [`NegInPlace`]. Backend-generic solvers (gradient descent,
//!   Nelder-Mead) bound on these.
//! - **`linalg` tier**: LA-heavy ops ([`MatVec`],
//!   [`MatTransposeVec`], [`GramMatrix`], [`LinearSolveSpd`],
//!   [`LinearSolveLstsq`]) that only the matrix-capable backends
//!   (nalgebra, faer; sparse counterparts in S2b) implement. LA-heavy
//!   solvers (Gauss-Newton, LM) bound on these so other backends
//!   produce compile-time errors instead of runtime surprises. The two
//!   matvec ops ([`MatVec`], [`MatTransposeVec`]) are the exception: they
//!   are *also* implemented for the `Vec<f64>` backend (via the
//!   hand-rolled [`DenseMatrix`]) and `ndarray::Array2<f64>`, so the
//!   linear-constraint solvers run on every backend. [`SymmetricEigen`] is
//!   a second exception: [`DenseMatrix`] implements it via a pure-Rust
//!   cyclic Jacobi eigensolver (`dense_eig`), so CMA-ES runs on the default
//!   backend too. The SPD solve [`LinearSolveSpd`] and its companion
//!   [`GramMatrix`] (plus [`AddDiagonalVectorInPlace`]) are a third:
//!   [`DenseMatrix`] implements them via a pure-Rust Cholesky (`dense_chol`),
//!   so Gauss-Newton, Levenberg-Marquardt, and bounded LM run on the default backend.
//!   [`AddDiagonalVectorInPlace`] and [`MaxDiagonal`] are public so downstream
//!   Jacobian types can implement bounded LM's damping path. The QR least-squares
//!   solve [`LinearSolveLstsq`] remains backend-specific. The separate dense
//!   [`FactorizePivotedQr`] capability supports regularized LM on all four
//!   dense backends, with numerical pivoting and explicit rank-loss handling.

/// Scalar element type for vectors and matrices in the math layer.
///
/// Bundles every bound the rest of the crate needs from a scalar so call sites
/// can write `F: Scalar` instead of repeating the trait list. `f64` and `f32`
/// both satisfy it; user code never needs to implement it directly (the
/// blanket impl picks up any type that meets the bounds).
///
/// The constituent bounds:
///
/// - [`num_traits::Float`]: arithmetic, `epsilon`, `infinity`, `is_finite`,
///   `sqrt`, `powf`, … plus `Copy` and `PartialOrd` transitively.
/// - [`num_traits::FromPrimitive`]: `from_f64(...)` so tolerance defaults
///   (`1e-4`, `1e-8`, …) can be expressed at any `F` without sprinkling
///   `as` casts. Use [`F::from_f64(lit).unwrap()`](num_traits::FromPrimitive::from_f64)
///   at the construction site of any literal that doesn't have a Float
///   constructor of its own (e.g. `F::epsilon()` is fine as-is).
/// - [`std::iter::Sum`]: for the natural `.iter().map(...).sum()` pattern
///   used in raw test-problem functions (Sphere, Rosenbrock, …).
/// - [`std::fmt::Debug`]: so solver/state structs can `#[derive(Debug)]`.
/// - [`Default`]: matches `f64`'s `Default = 0.0` so generic states can
///   `Option<F>::default()` cleanly.
/// - `'static`: matches `f64`'s implicit `'static` so the bound doesn't
///   force lifetime plumbing through every solver.
pub trait Scalar:
    num_traits::Float
    + num_traits::FromPrimitive
    + std::iter::Sum
    + std::fmt::Debug
    + Default
    + 'static
{
}

impl<F> Scalar for F where
    F: num_traits::Float
        + num_traits::FromPrimitive
        + std::iter::Sum
        + std::fmt::Debug
        + Default
        + 'static
{
}

/// Result of applying a scaled addition to a trial point.
pub enum ScaledAddOutcome {
    /// The backend did not inspect the result.
    Unknown,
    /// The result is unchanged. Its finiteness may be unknown.
    Unchanged,
    /// The result changed. Its finiteness may be unknown.
    Changed,
    /// At least one resulting component is non-finite.
    NonFinite {
        /// Whether any component changed.
        changed: bool,
    },
}

impl ScaledAddOutcome {
    fn from_components(changed: bool, finite: bool) -> Self {
        if !finite {
            Self::NonFinite { changed }
        } else if changed {
            Self::Changed
        } else {
            Self::Unchanged
        }
    }

    fn changed(self) -> Option<bool> {
        match self {
            Self::Unknown => None,
            Self::Unchanged => Some(false),
            Self::Changed => Some(true),
            Self::NonFinite { changed } => Some(changed),
        }
    }
}

/// In-place `self ← self + scalar · other`. Backend-generic vector update.
///
/// The scalar type defaults to `f64` so the legacy `ScaledAdd<f64>` bound
/// keeps working unchanged while individual backends start to broaden into
/// other `F: Scalar`.
pub trait ScaledAdd<S = f64> {
    /// Add `scalar · other` into `self` in place.
    fn scaled_add(&mut self, scalar: S, other: &Self);

    /// Write `source + scalar * other` into this buffer.
    fn assign_scaled_add(&mut self, source: &Self, scalar: S, other: &Self)
    where
        Self: Clone,
    {
        self.clone_from(source);
        self.scaled_add(scalar, other);
    }

    /// Apply the scaled addition and report whether any component changed.
    /// Returns `None` when the backend does not track component changes.
    fn scaled_add_with_change(
        &mut self,
        scalar: S,
        other: &Self,
    ) -> Option<bool> {
        self.scaled_add(scalar, other);
        None
    }

    /// Apply a scaled addition and report changes and any detected non-finite
    /// components. The default preserves the backend's change detection.
    fn scaled_add_trial(
        &mut self,
        scalar: S,
        other: &Self,
    ) -> ScaledAddOutcome {
        match self.scaled_add_with_change(scalar, other) {
            Some(true) => ScaledAddOutcome::Changed,
            Some(false) => ScaledAddOutcome::Unchanged,
            None => ScaledAddOutcome::Unknown,
        }
    }
}

/// Squared and unsquared Euclidean norms.
///
/// `F` defaults to `f64` so existing `V: NormSquared` bounds keep
/// resolving to the `f64` impl unchanged.
pub trait NormSquared<F = f64> {
    /// Compute `Σ xᵢ²` as `F`.
    fn norm_squared(&self) -> F;

    /// Compute `sqrt(Σ xᵢ²)` as `F`.
    ///
    /// Built-in backends preserve small nonzero norms and avoid intermediate
    /// overflow by scaling components when needed. Custom backends should
    /// override this compatibility default with a scaled calculation when
    /// squared components can overflow or underflow.
    fn norm_l2(&self) -> F
    where
        F: Scalar,
    {
        self.norm_squared().sqrt()
    }
}

pub(crate) fn norm_l2<F: Scalar>(values: impl Iterator<Item = F>) -> F {
    let mut scale = F::zero();
    let mut sum = F::one();
    let mut infinite = false;
    for value in values {
        if value.is_nan() {
            return F::nan();
        }
        let magnitude = value.abs();
        if magnitude.is_infinite() {
            infinite = true;
        } else if magnitude > scale {
            let ratio = scale / magnitude;
            sum = F::one() + sum * ratio * ratio;
            scale = magnitude;
        } else if magnitude != F::zero() {
            let ratio = magnitude / scale;
            sum = sum + ratio * ratio;
        }
    }
    if infinite {
        F::infinity()
    } else {
        scale * sum.sqrt()
    }
}

const GROUPED_DOT_LANES: usize = 16;
// Bound the additions per lane before combining block sums pairwise.
const NORM_BLOCK_LEN: usize = 512;

fn use_grouped_reduction<F: Scalar>(len: usize) -> bool {
    cfg!(any(not(target_arch = "wasm32"), target_feature = "simd128"))
        && len >= 32
        && primitive_float::<F>()
}

fn norm_l2_slice<F: Scalar>(values: &[F]) -> F {
    if use_grouped_reduction::<F>(values.len()) {
        let sum = if values.len() <= NORM_BLOCK_LEN {
            square_sum(values)
        } else {
            let mut blocks = values.chunks_exact(NORM_BLOCK_LEN);
            let mut sums = NormBlockSums::new();
            for block in blocks.by_ref() {
                let block: &[F; NORM_BLOCK_LEN] = block.try_into().unwrap();
                sums.push(square_sum(block));
            }
            sums.total() + square_sum(blocks.remainder())
        };
        if let Some(norm) = norm_from_grouped_squares(sum, values.len()) {
            return norm;
        }
    }
    norm_l2(values.iter().copied())
}

#[cfg(any(feature = "nalgebra_all", feature = "ndarray_all"))]
fn norm_l2_strided<F: Scalar, I: Iterator<Item = F>>(
    len: usize,
    values: impl Fn() -> I,
) -> F {
    if use_grouped_reduction::<F>(len) {
        let sum = strided_square_sum(values());
        if let Some(norm) = norm_from_grouped_squares(sum, len) {
            return norm;
        }
    }
    norm_l2(values())
}

#[cfg(any(feature = "nalgebra_all", feature = "ndarray_all"))]
#[inline(never)]
fn strided_square_sum<F: Scalar>(values: impl Iterator<Item = F>) -> F {
    // Gather one logical block at a time so both layouts run the same reduction.
    let mut block = [F::zero(); NORM_BLOCK_LEN];
    let mut used = 0;
    let mut sums = NormBlockSums::new();
    values.for_each(|value| {
        block[used] = value;
        used += 1;
        if used == NORM_BLOCK_LEN {
            sums.push(square_sum(&block));
            used = 0;
        }
    });
    sums.total() + square_sum(&block[..used])
}

#[inline]
fn square_sum<F: Scalar>(values: &[F]) -> F {
    dot_with_accumulators::<F, GROUPED_DOT_LANES>(values, values)
}

struct NormBlockSums<F> {
    // Bit k of blocks marks a partial sum of 2^k consecutive blocks.
    partials: [F; usize::BITS as usize],
    blocks: usize,
}

impl<F: Scalar> NormBlockSums<F> {
    fn new() -> Self {
        Self {
            partials: [F::zero(); usize::BITS as usize],
            blocks: 0,
        }
    }

    fn push(&mut self, mut sum: F) {
        let level = self.blocks.trailing_ones() as usize;
        for &earlier in &self.partials[..level] {
            sum = earlier + sum;
        }
        self.partials[level] = sum;
        self.blocks += 1;
    }

    fn total(&self) -> F {
        // Combine the most recent groups first to keep the sum balanced.
        let mut occupied = self.blocks;
        let mut sum = F::zero();
        while occupied != 0 {
            let level = occupied.trailing_zeros() as usize;
            sum = self.partials[level] + sum;
            occupied &= occupied - 1;
        }
        sum
    }
}

fn norm_from_grouped_squares<F: Scalar>(sum: F, len: usize) -> Option<F> {
    // Keep the combined rounding error from subnormal squares small
    // relative to the sum.
    let floor = F::from_usize(len).unwrap() * F::min_positive_value();
    (sum.is_finite() && sum >= floor).then(|| sum.sqrt())
}

/// `‖x‖_∞ = maxᵢ |xᵢ|`. Used by first-order optimality stopping rules
/// (e.g. `‖∇f‖_∞ ≤ tol`).
///
/// `F` defaults to `f64`; see [`NormSquared`] for the rationale.
pub trait NormInfinity<F = f64> {
    /// Compute `maxᵢ |xᵢ|` as `F`.
    ///
    /// Returns NaN if any component is NaN, and zero for an empty input.
    fn norm_infinity(&self) -> F;
}

pub(crate) fn norm_infinity<F: Scalar>(values: impl Iterator<Item = F>) -> F {
    let mut norm = F::zero();
    for value in values {
        let magnitude = value.abs();
        // An ordered comparison skips smaller magnitudes and lets NaNs through.
        if magnitude <= norm {
            continue;
        }
        if magnitude.is_nan() {
            return F::nan();
        }
        norm = magnitude;
    }
    norm
}

/// Inner product of two same-shaped values. Used by line searches that take
/// an explicit search direction (Armijo and curvature checks both need
/// `gᵀd`). The dot product of a vector with itself is its squared Euclidean
/// norm. The two operations may use different floating-point reductions.
///
/// `F` defaults to `f64`; see [`NormSquared`] for the rationale.
pub trait Dot<F = f64> {
    /// Compute `Σᵢ self[i] · other[i]` as `F`.
    fn dot(&self, other: &Self) -> F;
}

#[inline(always)]
pub(crate) fn dot_with_accumulators<F: Scalar, const LANES: usize>(
    lhs: &[F],
    rhs: &[F],
) -> F {
    debug_assert_eq!(lhs.len(), rhs.len());
    let mut lhs = lhs.chunks_exact(LANES);
    let mut rhs = rhs.chunks_exact(LANES);
    // Independent sums let the compiler vectorize across the lanes.
    let mut sums = [-F::zero(); LANES];
    for (x, y) in lhs.by_ref().zip(rhs.by_ref()) {
        let x: &[F; LANES] = x.try_into().unwrap();
        let y: &[F; LANES] = y.try_into().unwrap();
        for lane in 0..LANES {
            sums[lane] = sums[lane] + x[lane] * y[lane];
        }
    }
    lhs.remainder()
        .iter()
        .zip(rhs.remainder())
        .fold(sums.into_iter().sum::<F>(), |sum, (&x, &y)| sum + x * y)
}

pub(crate) fn primitive_float<F: Scalar>() -> bool {
    use std::any::TypeId;
    // Keep the scalar implementations' own Sum behavior for other types.
    let scalar = TypeId::of::<F>();
    scalar == TypeId::of::<f32>() || scalar == TypeId::of::<f64>()
}

#[inline]
pub(crate) fn finite_block<F: Scalar>(values: &[F]) -> bool {
    // Visit every entry in a block so LLVM can vectorize the reduction.
    values
        .iter()
        .fold(true, |finite, value| finite & value.is_finite())
}

const FINITE_SCAN_BLOCK: usize = 64;

fn use_blocked_finite_scan<F: Scalar>(len: usize) -> bool {
    cfg!(any(not(target_arch = "wasm32"), target_feature = "simd128"))
        && len >= FINITE_SCAN_BLOCK
        && primitive_float::<F>()
}

fn slice_is_finite<F: Scalar>(values: &[F]) -> bool {
    if use_blocked_finite_scan::<F>(values.len()) {
        return finite_slice_blocks(values);
    }
    values.iter().all(|value| value.is_finite())
}

// Keep the vectorized loop out of the scan for short slices.
#[inline(never)]
fn finite_slice_blocks<F: Scalar>(values: &[F]) -> bool {
    let mut blocks = values.chunks_exact(FINITE_SCAN_BLOCK);
    blocks.by_ref().all(|block| {
        let block: &[F; FINITE_SCAN_BLOCK] = block.try_into().unwrap();
        finite_block(block)
    }) && blocks.remainder().iter().all(|value| value.is_finite())
}

#[cfg(any(feature = "nalgebra_all", feature = "faer_all"))]
type SliceDot<F> = fn(&[F], &[F]) -> F;

#[cfg(any(feature = "nalgebra_all", feature = "faer_all"))]
fn primitive_dot_kernel<F: Scalar>(
    f32_kernel: SliceDot<f32>,
    f64_kernel: SliceDot<f64>,
) -> Option<SliceDot<F>> {
    // Match the whole function-pointer type so native kernels can use their
    // scalar bounds while the backend still supports every Basin scalar.
    use std::any::Any;
    (&f64_kernel as &dyn Any)
        .downcast_ref::<SliceDot<F>>()
        .copied()
        .or_else(|| (&f32_kernel as &dyn Any).downcast_ref().copied())
}

/// In-place negation. Lets solvers compute `direction = -gradient` in a
/// backend-generic way without allocating per-iteration scratch types.
pub trait NegInPlace {
    /// Negate every component of `self` in place.
    fn neg_in_place(&mut self);
}

/// In-place scalar multiplication `self ← scalar · self`. Used by
/// CMA-ES to update the cumulation paths (`p_σ ← (1−c_σ) p_σ + …`,
/// Hansen 2016 eq. 31) and the covariance matrix
/// (`C ← (1 + c_1 δ_h − c_1 − c_µ Σ w_j) C + …`, eq. 47) without
/// allocating a clone per iteration.
///
/// `ScaledAdd<f64>` already covers `self ← self + s · other`; the
/// borrow checker forbids `self.scaled_add(s, &self)`, so an honest
/// in-place scale needs its own trait.
///
/// `F` defaults to `f64`; see [`NormSquared`] for the rationale.
pub trait ScaleInPlace<F = f64> {
    /// Multiply every component of `self` by `scalar` in place.
    fn scale_in_place(&mut self, scalar: F);
}

/// Number of components in a 1-D vector. Used by CMA-ES to derive the
/// search-space dimension `n` from a template vector at solver
/// construction time, so callers don't have to thread `n` separately
/// from the initial mean. Method named `vec_len` to avoid colliding
/// with the inherent `len()` methods on `Vec`, `DVector`, `Array1`,
/// `Col`.
pub trait VectorLen {
    /// Number of components in `self`.
    fn vec_len(&self) -> usize;

    /// Construct scratch storage for a residual evaluation.
    ///
    /// The evaluation determines the final contents and length. Backends
    /// that cannot construct storage independently may return `None`, in
    /// which case the first evaluation obtains storage from the owned callback.
    fn residual_buffer() -> Option<Self>
    where
        Self: Sized,
    {
        None
    }
}

/// In-place componentwise multiplication `self[i] ← self[i] · other[i]`.
/// CMA-ES uses this to apply the diagonal `D` (sqrt-eigenvalue) factor:
/// the sampling step `y_k = B D z_k` is `z.component_mul_assign(&d);
/// y = B.matvec(&z)`, and the conjugate-path step `C^{−1/2} v =
/// B (1/d ⊙ Bᵀv)` is the same pattern with `1/d`.
pub trait ComponentMulAssign {
    /// Multiply `self[i]` by `other[i]` for every `i`, in place.
    fn component_mul_assign(&mut self, other: &Self);
}

/// In-place componentwise maximum `self[i] ← max(self[i], other[i])`.
/// Levenberg-Marquardt uses this to maintain the monotone running-max
/// scaling diagonal `D_k = max(D_{k−1}, diag(JᵀJ))` of MINPACK-style
/// Marquardt damping (Moré 1978): a parameter whose column curvature
/// momentarily drops doesn't lose the damping floor accumulated from
/// earlier iterations.
pub(crate) trait ComponentMaxAssign {
    /// Set `self[i]` to `max(self[i], other[i])` for every `i`, in place.
    fn component_max_assign(&mut self, other: &Self);
}

/// In-place componentwise division `self[i] ← self[i] / other[i]`. The
/// counterpart of [`ComponentMulAssign`]. Levenberg-Marquardt uses this
/// for its diagonally scaled gradient in trust-region damping.
///
/// # Contract
///
/// - **Caller must:** ensure `other[i] ≠ 0` for every `i`; division by a
///   zero divisor yields a non-finite value that propagates. (LM floors
///   the divisor away from zero with [`FloorZerosInPlace`] first.)
pub(crate) trait ComponentDivAssign {
    /// Divide `self[i]` by `other[i]` for every `i`, in place.
    fn component_div_assign(&mut self, other: &Self);
}

/// Per-component predicates for internal solver checks. Keeping the predicate
/// scalar-valued avoids materializing ratios that can underflow before testing.
pub(crate) trait ComponentZip<F> {
    fn all_zip(
        &self,
        other: &Self,
        predicate: impl FnMut(F, F) -> bool,
    ) -> bool;
}

/// In-place floor of non-positive entries to a positive `value`,
/// leaving strictly-positive entries untouched
/// (`self[i] ← value` where `self[i] ≤ 0`, else unchanged).
///
/// This is *not* a blanket lower-clamp: a legitimately small positive
/// entry keeps its value. It exists for MINPACK's zero-column guard in
/// Marquardt-scaled Levenberg-Marquardt: a Jacobian column that is
/// entirely zero gives `diag(JᵀJ)ⱼ = 0`, which would make the damping
/// `μ·D` vanish on that coordinate and leave the normal-equations
/// matrix singular there. MINPACK sets such a column's scale to `1`
/// (lmder, `mode = 1`); flooring zeros to `1` reproduces that, so a
/// fully-insensitive parameter simply stays put instead of failing the
/// Cholesky.
///
/// `F` defaults to `f64`; see [`NormSquared`] for the rationale.
pub(crate) trait FloorZerosInPlace<F = f64> {
    /// Replace every entry `≤ 0` with `value`; leave positive entries
    /// unchanged.
    fn floor_zeros_in_place(&mut self, value: F);
}

/// Per-component scalar read and write on a 1-D vector backend. The minimal
/// access finite-difference differentiation needs: perturb one coordinate
/// of a parameter vector and read derivative values back out
/// ([`crate::core::numdiff`]).
///
/// Methods are named `get_scalar`/`set_scalar` rather than `get`/`set`
/// to dodge the inherent `slice::get -> Option<&T>` (which would shadow a
/// trait `get` at call sites on a concrete `Vec`) and the `Index`/
/// `IndexMut` traits, the same defensive convention as
/// [`VectorLen::vec_len`].
///
/// `F` defaults to `f64`; see [`NormSquared`] for the rationale.
///
/// # Contract
///
/// - **Caller must:** pass `i < self.vec_len()`. Backends index directly and
///   panic on out-of-bounds, matching the underlying `Index` impls.
pub trait VectorIndex<F = f64> {
    /// Read component `i` as `F`.
    fn get_scalar(&self, i: usize) -> F;
    /// Write `value` into component `i`.
    fn set_scalar(&mut self, i: usize, value: F);
}

mod array;
mod array_matrix;
#[cfg(any(
    feature = "nalgebra_v0_32-lapack",
    feature = "nalgebra_v0_33-lapack",
    feature = "nalgebra_v0_34-lapack",
    feature = "nalgebra_v0_35-lapack",
    feature = "ndarray_v0_15-blas",
    feature = "ndarray_v0_16-blas",
    feature = "ndarray_v0_17-blas",
))]
mod blas_gram;
mod cl_scaling;
mod clamp;
mod dense;
mod dense_chol;
mod dense_eig;
mod dense_qr;
pub(crate) mod dense_svd;
#[cfg(any(
    feature = "ndarray_v0_15-blas",
    feature = "ndarray_v0_16-blas",
    feature = "ndarray_v0_17-blas",
))]
mod lapack_chol;
#[cfg(any(
    feature = "ndarray_v0_15-blas",
    feature = "ndarray_v0_16-blas",
    feature = "ndarray_v0_17-blas",
))]
mod lapack_eig;
#[cfg(any(
    feature = "nalgebra_v0_32-lapack",
    feature = "nalgebra_v0_33-lapack",
    feature = "nalgebra_v0_34-lapack",
    feature = "nalgebra_v0_35-lapack",
    feature = "ndarray_v0_15-blas",
    feature = "ndarray_v0_16-blas",
    feature = "ndarray_v0_17-blas",
))]
mod lapack_svd;
mod linalg;
mod sample;
mod scalar;
mod vec;

#[cfg(feature = "nalgebra_all")]
mod nalgebra_backend {
    use super::*;
    crate::backend_macros::nalgebra_versions!(
        nalgebra,
        nalgebra_sparse,
        nalgebra_lapack,
        {
            include!("math/nalgebra_backend.rs");
        }
    );
}

#[cfg(feature = "nalgebra_all")]
mod nalgebra_sparse_backend {
    use super::*;
    crate::backend_macros::nalgebra_versions!(
        nalgebra,
        nalgebra_sparse,
        nalgebra_lapack,
        {
            include!("math/nalgebra_sparse_backend.rs");
        }
    );
}

#[cfg(feature = "ndarray_all")]
mod ndarray_backend {
    use super::*;
    crate::backend_macros::ndarray_versions!(ndarray, {
        include!("math/ndarray_backend.rs");
    });
}

#[cfg(feature = "faer_all")]
mod faer_backend {
    use super::*;
    crate::backend_macros::faer_versions!(faer, faer_traits, {
        include!("math/faer_backend.rs");
    });
}

#[cfg(feature = "faer_all")]
mod faer_sparse_backend {
    use super::*;
    crate::backend_macros::faer_versions!(faer, faer_traits, {
        include!("math/faer_sparse_backend.rs");
    });
}

pub use clamp::ClampInPlace;
pub use dense::DenseMatrix;
pub use dense_qr::QrFactorization;
pub use linalg::{
    AddDiagonalVectorInPlace, DenseBackend, DenseMatrixFromFn,
    FactorizePivotedQr, GeneralRankOneUpdate, GramMatrix, LinearSolveError,
    LinearSolveLstsq, LinearSolveSpd, MatTransposeVec, MatTransposeVecInto,
    MatVec, MatVecInto, MatrixFinite, MatrixFromDiagonal, MatrixIdentity,
    MatrixIndex, MatrixShape, MaxDiagonal, QrSolveError, RegularizedQrSolve,
    ScaleRowsInPlace, SquareMatrixFromFn, SymmetricEigen, SymmetricEigenError,
};
pub use sample::{SampleStandardNormal, SampleUniformBox};

// Remaining per-solver plumbing ops carry no meaning outside one shipped
// solver's internals, so they stay off the frozen public surface.
pub(crate) use cl_scaling::BoxAffineScaling;
pub(crate) use linalg::{MatDiagonal, RankOneUpdate};
pub(crate) use vec::try_update_and_dot;
