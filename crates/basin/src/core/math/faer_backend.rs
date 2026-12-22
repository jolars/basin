use std::any::Any;

use faer::linalg::matmul::{dot::inner_prod, matmul};
use faer::linalg::solvers::{Llt, Solve};
use faer::{Accum, Col, ColRef, Conj, Mat, Par, Side};
use rand::{Rng, RngExt};
use rand_distr::{Distribution, StandardNormal, uniform::SampleUniform};

use super::Scalar;
use super::cl_scaling::{
    BoxAffineScaling, cl_scaling_pair, max_feasible_step_component,
    project_strictly_inside_component,
};
use super::dense_svd::{DenseSvd, ThinSvdKernel};
use super::linalg::{
    AddDiagonalVectorInPlace, DenseMatrixFromFn, GeneralRankOneUpdate,
    GramMatrix, LinearSolveError, LinearSolveSpd, MatDiagonal, MatTransposeVec,
    MatVec, MatrixFromDiagonal, MatrixIdentity, MaxDiagonal, RankOneUpdate,
    SymmetricEigen, SymmetricEigenError,
};
use super::sample::{
    SampleStandardNormal, SampleUniformBox, assert_finite_box,
};
use super::{
    ClampInPlace, ComponentDivAssign, ComponentMaxAssign, ComponentMulAssign,
    ComponentZip, Dot, FloorZerosInPlace, NegInPlace, NormInfinity,
    NormSquared, ScaleInPlace, ScaledAdd, ScaledAddOutcome, VectorIndex,
    VectorLen,
};

// The vector-tier ops used here (`Col::iter`, `Col::from_fn`, indexing, the
// `faer::zip!`/`faer::unzip!` macros) don't require `faer_traits::ComplexField`,
// only the linalg-tier kernels (`Col::zeros`, `matmul`, factorizations) do.
// So `F: Scalar` is the only bound needed at these impl sites.

impl<F: Scalar> ScaledAdd<F> for Col<F> {
    fn scaled_add(&mut self, scalar: F, other: &Self) {
        assert_eq!(self.nrows(), other.nrows(), "scaled_add: shape mismatch");
        faer::zip!(self.as_mut(), other.as_ref())
            .for_each(|faer::unzip!(x, y)| *x = *x + scalar * *y);
    }

    fn scaled_add_with_change(
        &mut self,
        scalar: F,
        other: &Self,
    ) -> Option<bool> {
        self.scaled_add_trial(scalar, other).changed()
    }

    fn scaled_add_trial(
        &mut self,
        scalar: F,
        other: &Self,
    ) -> ScaledAddOutcome {
        let mut changed = false;
        let mut finite = true;
        assert_eq!(self.nrows(), other.nrows(), "scaled_add: shape mismatch");
        faer::zip!(self.as_mut(), other.as_ref()).for_each(
            |faer::unzip!(x, y)| {
                let next = *x + scalar * *y;
                changed |= next != *x;
                finite &= next.is_finite();
                *x = next;
            },
        );
        ScaledAddOutcome::from_components(changed, finite)
    }
}

impl<F: Scalar> NormSquared<F> for Col<F> {
    fn norm_squared(&self) -> F {
        self.iter().map(|x| *x * *x).sum()
    }

    fn norm_l2(&self) -> F {
        let values = self
            .try_as_col_major()
            .expect("owned columns are contiguous")
            .as_slice();
        super::norm_l2_slice(values)
    }
}

impl<F: Scalar> NormInfinity<F> for Col<F> {
    fn norm_infinity(&self) -> F {
        super::norm_infinity(self.iter().copied())
    }
}

impl<F: Scalar> Dot<F> for Col<F> {
    fn dot(&self, other: &Self) -> F {
        assert_eq!(self.nrows(), other.nrows(), "dot: shape mismatch");
        // The SIMD dispatch costs more than the scalar loop on short columns.
        if self.nrows() >= 32 {
            if let Some(dot) = super::primitive_dot_kernel::<F>(
                native_dot::<f32>,
                native_dot::<f64>,
            ) {
                let lhs = self
                    .try_as_col_major()
                    .expect("owned columns are contiguous")
                    .as_slice();
                let rhs = other
                    .try_as_col_major()
                    .expect("owned columns are contiguous")
                    .as_slice();
                return dot(lhs, rhs);
            }
        }
        self.iter().zip(other.iter()).map(|(a, b)| *a * *b).sum()
    }
}

fn native_dot<F: faer_traits::ComplexField>(lhs: &[F], rhs: &[F]) -> F {
    let lhs = ColRef::from_slice(lhs).as_dyn_stride();
    let rhs = ColRef::from_slice(rhs).as_dyn_stride();
    inner_prod(lhs.transpose(), Conj::No, rhs, Conj::No)
}

impl<F: Scalar> NegInPlace for Col<F> {
    fn neg_in_place(&mut self) {
        faer::zip!(self.as_mut()).for_each(|faer::unzip!(x)| *x = -*x);
    }
}

impl<F: Scalar + SampleUniform> SampleUniformBox for Col<F> {
    fn sample_uniform_box<R: Rng + ?Sized>(
        lower: &Self,
        upper: &Self,
        rng: &mut R,
    ) -> Self {
        assert_eq!(
            lower.nrows(),
            upper.nrows(),
            "sample_uniform_box: bounds length mismatch"
        );
        assert_finite_box(lower, upper);
        Self::from_fn(lower.nrows(), |i| rng.random_range(lower[i]..=upper[i]))
    }
}

impl<F: Scalar> VectorLen for Col<F> {
    fn vec_len(&self) -> usize {
        self.nrows()
    }

    fn residual_buffer() -> Option<Self> {
        Some(Self::from_fn(0, |_| unreachable!()))
    }
}

impl<F: Scalar> VectorIndex<F> for Col<F> {
    fn get_scalar(&self, i: usize) -> F {
        self[i]
    }
    fn set_scalar(&mut self, i: usize, value: F) {
        self[i] = value;
    }
}

impl<F: Scalar> SampleStandardNormal for Col<F>
where
    StandardNormal: Distribution<F>,
{
    fn sample_standard_normal<R: Rng + ?Sized>(
        template: &Self,
        rng: &mut R,
    ) -> Self {
        Self::from_fn(template.nrows(), |_| StandardNormal.sample(rng))
    }
}

impl<F: Scalar> ScaleInPlace<F> for Col<F> {
    fn scale_in_place(&mut self, scalar: F) {
        faer::zip!(self.as_mut()).for_each(|faer::unzip!(x)| *x = *x * scalar);
    }
}

impl<F: Scalar> ComponentMulAssign for Col<F> {
    fn component_mul_assign(&mut self, other: &Self) {
        assert_eq!(
            self.nrows(),
            other.nrows(),
            "component_mul_assign: shape mismatch"
        );
        faer::zip!(self.as_mut(), other.as_ref())
            .for_each(|faer::unzip!(x, y)| *x = *x * *y);
    }
}

impl<F: Scalar> ComponentMaxAssign for Col<F> {
    fn component_max_assign(&mut self, other: &Self) {
        assert_eq!(
            self.nrows(),
            other.nrows(),
            "component_max_assign: shape mismatch"
        );
        faer::zip!(self.as_mut(), other.as_ref())
            .for_each(|faer::unzip!(x, y)| *x = x.max(*y));
    }
}

impl<F: Scalar> FloorZerosInPlace<F> for Col<F> {
    fn floor_zeros_in_place(&mut self, value: F) {
        faer::zip!(self.as_mut()).for_each(|faer::unzip!(x)| {
            if *x <= F::zero() {
                *x = value;
            }
        });
    }
}

impl<F: Scalar> ComponentDivAssign for Col<F> {
    fn component_div_assign(&mut self, other: &Self) {
        assert_eq!(
            self.nrows(),
            other.nrows(),
            "component_div_assign: shape mismatch"
        );
        faer::zip!(self.as_mut(), other.as_ref())
            .for_each(|faer::unzip!(x, y)| *x = *x / *y);
    }
}

impl<F: Scalar> ComponentZip<F> for Col<F> {
    fn all_zip(
        &self,
        other: &Self,
        mut predicate: impl FnMut(F, F) -> bool,
    ) -> bool {
        assert_eq!(self.nrows(), other.nrows(), "all_zip: shape mismatch");
        (0..self.nrows()).all(|i| predicate(self[i], other[i]))
    }
}

impl<F: Scalar> ClampInPlace for Col<F> {
    fn clamp_in_place(&mut self, lower: &Self, upper: &Self) {
        assert_eq!(
            self.nrows(),
            lower.nrows(),
            "clamp_in_place: lower shape mismatch"
        );
        assert_eq!(
            self.nrows(),
            upper.nrows(),
            "clamp_in_place: upper shape mismatch"
        );
        faer::zip!(self.as_mut(), lower.as_ref(), upper.as_ref())
            // `Float` has no `clamp`; `max(lo).min(hi)` matches the
            // `f64::clamp` result on finite, ordered bounds.
            .for_each(|faer::unzip!(x, lo, hi)| *x = (*x).max(*lo).min(*hi));
    }
}

impl<F: Scalar + faer_traits::ComplexField> BoxAffineScaling<F> for Col<F> {
    fn compute_cl_scaling(
        &self,
        gradient: &Self,
        lower: &Self,
        upper: &Self,
        d_sq: &mut Self,
        c_diag: &mut Self,
    ) {
        let n = self.nrows();
        assert_eq!(
            n,
            gradient.nrows(),
            "compute_cl_scaling: gradient shape mismatch"
        );
        assert_eq!(
            n,
            lower.nrows(),
            "compute_cl_scaling: lower shape mismatch"
        );
        assert_eq!(
            n,
            upper.nrows(),
            "compute_cl_scaling: upper shape mismatch"
        );
        assert_eq!(n, d_sq.nrows(), "compute_cl_scaling: d_sq shape mismatch");
        assert_eq!(
            n,
            c_diag.nrows(),
            "compute_cl_scaling: c_diag shape mismatch"
        );
        // Faer's `zip!` macro caps at four operands; do an indexed loop.
        for i in 0..n {
            let (d_sq_i, c_i) =
                cl_scaling_pair::<F>(self[i], gradient[i], lower[i], upper[i]);
            d_sq[i] = d_sq_i;
            c_diag[i] = c_i;
        }
    }

    fn max_feasible_step(&self, step: &Self, lower: &Self, upper: &Self) -> F {
        let n = self.nrows();
        assert_eq!(n, step.nrows(), "max_feasible_step: step shape mismatch");
        assert_eq!(n, lower.nrows(), "max_feasible_step: lower shape mismatch");
        assert_eq!(n, upper.nrows(), "max_feasible_step: upper shape mismatch");
        let mut tau = F::infinity();
        for i in 0..n {
            let t = max_feasible_step_component::<F>(
                self[i], step[i], lower[i], upper[i],
            );
            if t < tau {
                tau = t;
            }
        }
        tau
    }

    fn cl_kkt_inf_norm(&self, d_sq: &Self) -> F {
        assert_eq!(
            self.nrows(),
            d_sq.nrows(),
            "cl_kkt_inf_norm: shape mismatch"
        );
        self.iter()
            .zip(d_sq.iter())
            .map(|(&v, &d)| <F as num_traits::Float>::abs(v) / d)
            .fold(F::zero(), |a, b| if b > a { b } else { a })
    }

    fn weighted_norm_squared(&self, weights: &Self) -> F {
        assert_eq!(
            self.nrows(),
            weights.nrows(),
            "weighted_norm_squared: shape mismatch"
        );
        self.iter()
            .zip(weights.iter())
            .map(|(&v, &w)| v * v * w)
            .sum()
    }

    fn project_strictly_inside(
        &mut self,
        lower: &Self,
        upper: &Self,
        rstep: F,
    ) {
        let n = self.nrows();
        assert_eq!(
            n,
            lower.nrows(),
            "project_strictly_inside: lower shape mismatch"
        );
        assert_eq!(
            n,
            upper.nrows(),
            "project_strictly_inside: upper shape mismatch"
        );
        for i in 0..n {
            self[i] = project_strictly_inside_component::<F>(
                self[i], lower[i], upper[i], rstep,
            );
        }
    }
}

// Dense linear algebra on Mat<F> with V = Col<F>.
// faer 0.24 has no `*` operator on Mat/Col, so go through `matmul` directly.

impl<F> MatVec<Col<F>> for Mat<F>
where
    F: Scalar + faer_traits::ComplexField,
{
    fn matvec(&self, x: &Col<F>) -> Col<F> {
        assert_eq!(
            self.ncols(),
            x.nrows(),
            "matvec: A.ncols ({}) != x.nrows ({})",
            self.ncols(),
            x.nrows()
        );
        let mut y = Col::<F>::zeros(self.nrows());
        matmul(
            y.as_mut(),
            Accum::Replace,
            self.as_ref(),
            x.as_ref(),
            F::one(),
            Par::Seq,
        );
        y
    }
}

impl<F> MatTransposeVec<Col<F>> for Mat<F>
where
    F: Scalar + faer_traits::ComplexField,
{
    fn mat_transpose_vec(&self, x: &Col<F>) -> Col<F> {
        assert_eq!(
            self.nrows(),
            x.nrows(),
            "mat_transpose_vec: A.nrows ({}) != x.nrows ({})",
            self.nrows(),
            x.nrows()
        );
        let mut y = Col::<F>::zeros(self.ncols());
        matmul(
            y.as_mut(),
            Accum::Replace,
            self.transpose(),
            x.as_ref(),
            F::one(),
            Par::Seq,
        );
        y
    }

    fn mat_transpose_vec_to(&self, x: &Col<F>, out: &mut Col<F>) {
        assert_eq!(
            x.nrows(),
            self.nrows(),
            "transpose matvec input length mismatch"
        );
        if out.nrows() != self.ncols() {
            *out = self.mat_transpose_vec(x);
            return;
        }
        matmul(
            out.as_mut(),
            Accum::Replace,
            self.transpose(),
            x.as_ref(),
            F::one(),
            Par::Seq,
        );
    }
}

impl<F> GramMatrix for Mat<F>
where
    F: Scalar + faer_traits::ComplexField,
{
    fn gram(&self) -> Self {
        let n = self.ncols();
        let mut g = Self::zeros(n, n);
        matmul(
            g.as_mut(),
            Accum::Replace,
            self.transpose(),
            self.as_ref(),
            F::one(),
            Par::Seq,
        );
        g
    }
}

impl<F: Scalar> MaxDiagonal<F> for Mat<F> {
    fn max_diagonal(&self) -> F {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "max_diagonal: matrix must be square, got {}x{}",
            self.nrows(),
            self.ncols()
        );
        (0..self.nrows())
            .map(|i| self[(i, i)])
            .fold(F::neg_infinity(), F::max)
    }
}

impl<F: Scalar> MatDiagonal<Col<F>> for Mat<F> {
    fn diagonal(&self) -> Col<F> {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "diagonal: matrix must be square, got {}x{}",
            self.nrows(),
            self.ncols()
        );
        Col::from_fn(self.nrows(), |i| self[(i, i)])
    }
}

impl<F: Scalar> AddDiagonalVectorInPlace<Col<F>> for Mat<F> {
    fn add_diagonal_vector_in_place(&mut self, diag: &Col<F>) {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "add_diagonal_vector_in_place: matrix must be square, got {}x{}",
            self.nrows(),
            self.ncols()
        );
        assert_eq!(
            self.nrows(),
            diag.nrows(),
            "add_diagonal_vector_in_place: matrix is {}x{} but diag has length {}",
            self.nrows(),
            self.ncols(),
            diag.nrows()
        );
        for i in 0..self.nrows() {
            let entry = &mut self[(i, i)];
            *entry = *entry + diag[i];
        }
    }
}

impl<F: Scalar> ScaleInPlace<F> for Mat<F> {
    fn scale_in_place(&mut self, scalar: F) {
        faer::zip!(self.as_mut()).for_each(|faer::unzip!(x)| *x = *x * scalar);
    }
}

impl<F> MatrixIdentity for Mat<F>
where
    F: Scalar + faer_traits::ComplexField,
{
    fn identity(n: usize) -> Self {
        Self::identity(n, n)
    }
}

impl<F: Scalar> MatrixFromDiagonal<Col<F>> for Mat<F> {
    fn from_diagonal(diag: &Col<F>) -> Self {
        let n = diag.nrows();
        Self::from_fn(n, n, |i, j| if i == j { diag[i] } else { F::zero() })
    }
}

impl<F: Scalar> DenseMatrixFromFn<F> for Col<F> {
    type Matrix = Mat<F>;
    fn dense_from_fn<G: FnMut(usize, usize) -> F>(
        rows: usize,
        cols: usize,
        f: G,
    ) -> Mat<F> {
        Mat::from_fn(rows, cols, f)
    }
    fn dense_from_fn_into<G: FnMut(usize, usize) -> F>(
        rows: usize,
        cols: usize,
        mut f: G,
        out: &mut Self::Matrix,
    ) {
        out.resize_with(rows, cols, |_, _| F::zero());
        for j in 0..cols {
            for i in 0..rows {
                out[(i, j)] = f(i, j);
            }
        }
    }
}

impl<F: Scalar> super::SquareMatrixFromFn<F> for Mat<F> {
    fn square_from_fn(n: usize, entry: impl FnMut(usize, usize) -> F) -> Self {
        Col::dense_from_fn(n, n, entry)
    }

    fn square_from_fn_into(
        n: usize,
        entry: impl FnMut(usize, usize) -> F,
        out: &mut Self,
    ) {
        Col::dense_from_fn_into(n, n, entry, out);
    }
}

impl<F> SymmetricEigen<Col<F>> for Mat<F>
where
    F: Scalar + faer_traits::ComplexField<Real = F>,
{
    fn try_eigh(&self) -> Result<(Self, Col<F>), SymmetricEigenError> {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "try_eigh: matrix must be square, got {}x{}",
            self.nrows(),
            self.ncols()
        );
        // faer takes the lower triangle as authoritative; CMA-ES's
        // covariance is built from rank-one updates that touch both
        // triangles symmetrically, so this assumption holds.
        let eig = self
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| SymmetricEigenError::Failed)?;
        let n = self.nrows();
        let u_ref = eig.U();
        let s_ref = eig.S();
        // Materialize both as fresh, owned types so the caller doesn't
        // hold a borrow into a transient eig wrapper.
        let mut u_mat = Self::zeros(n, n);
        for j in 0..n {
            for i in 0..n {
                u_mat[(i, j)] = u_ref[(i, j)];
            }
        }
        let s_col = Col::<F>::from_fn(n, |i| s_ref[i]);
        Ok((u_mat, s_col))
    }
}

impl<F> RankOneUpdate<Col<F>, F> for Mat<F>
where
    F: Scalar + faer_traits::ComplexField,
{
    fn rank_one_update(&mut self, alpha: F, v: &Col<F>) {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "rank_one_update: matrix must be square, got {}x{}",
            self.nrows(),
            self.ncols()
        );
        assert_eq!(
            self.nrows(),
            v.nrows(),
            "rank_one_update: matrix is {}x{} but v has length {}",
            self.nrows(),
            self.ncols(),
            v.nrows()
        );
        // self ← self + α · v · vᵀ via matmul accumulator. v is n×1;
        // v.transpose() is 1×n; the outer product is n×n.
        matmul(
            self.as_mut(),
            Accum::Add,
            v.as_mat(),
            v.transpose().as_mat(),
            alpha,
            Par::Seq,
        );
    }
}

impl<F> GeneralRankOneUpdate<Col<F>, F> for Mat<F>
where
    F: Scalar + faer_traits::ComplexField,
{
    fn general_rank_one_update(&mut self, alpha: F, u: &Col<F>, v: &Col<F>) {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "general_rank_one_update: matrix must be square, got {}x{}",
            self.nrows(),
            self.ncols()
        );
        assert_eq!(
            self.nrows(),
            u.nrows(),
            "general_rank_one_update: matrix is {}x{} but u has length {}",
            self.nrows(),
            self.ncols(),
            u.nrows()
        );
        assert_eq!(
            self.ncols(),
            v.nrows(),
            "general_rank_one_update: matrix is {}x{} but v has length {}",
            self.nrows(),
            self.ncols(),
            v.nrows()
        );
        // self ← self + α · u · vᵀ via matmul accumulator. u is n×1;
        // v.transpose() is 1×n; the outer product is n×n.
        matmul(
            self.as_mut(),
            Accum::Add,
            u.as_mat(),
            v.transpose().as_mat(),
            alpha,
            Par::Seq,
        );
    }
}

impl<F> LinearSolveSpd<Col<F>> for Mat<F>
where
    F: Scalar + faer_traits::ComplexField,
{
    fn solve_spd(&self, b: &Col<F>) -> Result<Col<F>, LinearSolveError> {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "solve_spd: matrix must be square, got {}x{}",
            self.nrows(),
            self.ncols()
        );
        assert_eq!(
            self.nrows(),
            b.nrows(),
            "solve_spd: A.nrows ({}) != b.nrows ({})",
            self.nrows(),
            b.nrows()
        );
        let llt = Llt::new(self.as_ref(), Side::Lower)
            .map_err(|_| LinearSolveError::NotPositiveDefinite)?;
        let mut x = b.clone();
        llt.solve_in_place(&mut x);
        Ok(x)
    }
}

impl<F: Scalar + faer_traits::ComplexField> super::FactorizePivotedQr<Col<F>, F>
    for Mat<F>
{
    type Factorization = super::QrFactorization<F>;
    fn factorize_pivoted_qr(
        &self,
        b: &Col<F>,
    ) -> Result<Self::Factorization, super::QrSolveError> {
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::householder::{
            apply_block_householder_sequence_transpose_on_the_left_in_place_scratch,
            apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj,
        };
        let (m, n) = self.shape();
        assert_eq!(b.nrows(), m, "pivoted QR right-hand side length mismatch");
        let norms = super::dense_qr::column_norms(m, n, |i, j| self[(i, j)])?;
        if b.iter().any(|x| !x.is_finite()) {
            return Err(super::QrSolveError::NonFinite);
        }
        // A zero Jacobian has Q = I. Faer's reflector coefficients are
        // undefined for this case, so retain the exact identity transform.
        if norms.iter().all(|&x| x == F::zero()) {
            let mut rhs = Vec::with_capacity(n);
            rhs.extend(b.iter().take(n).copied());
            rhs.resize(n, F::zero());
            return super::QrFactorization::from_parts(
                m,
                vec![F::zero(); n * n],
                rhs,
                (0..n).collect(),
                norms,
            );
        }
        let scaled = Mat::from_fn(m, n, |i, j| {
            if norms[j] > F::zero() {
                self[(i, j)] / norms[j]
            } else {
                F::zero()
            }
        });
        let qr = scaled.col_piv_qr();
        let mut rhs = b.clone();
        let mut memory = MemBuffer::new(apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<F>(m, qr.Q_coeff().nrows(), 1));
        apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
            qr.Q_basis(), qr.Q_coeff(), faer::Conj::No, rhs.as_mat_mut(), Par::Seq, MemStack::new(&mut memory),
        );
        let mut r = vec![F::zero(); n * n];
        for i in 0..m.min(n) {
            for j in i..n {
                r[i * n + j] = qr.R()[(i, j)] * norms[qr.P().arrays().0[j]];
            }
        }
        let mut qtb = Vec::with_capacity(n);
        qtb.extend(rhs.iter().take(n).copied());
        qtb.resize(n, F::zero());
        super::QrFactorization::from_parts(
            m,
            r,
            qtb,
            qr.P().arrays().0.to_vec(),
            norms,
        )
    }
}
impl<F: Scalar> super::RegularizedQrSolve<Col<F>, F>
    for super::QrFactorization<F>
{
    fn column_norms_squared(&self) -> Col<F> {
        let d = self.norms_squared();
        Col::from_fn(d.len(), |i| d[i])
    }
    fn solve_regularized(
        &self,
        mu: F,
        diagonal: &Col<F>,
        tolerance: Option<F>,
    ) -> Result<Col<F>, super::QrSolveError> {
        let d: Vec<_> = diagonal.iter().copied().collect();
        self.solve(mu, &d, tolerance)
            .map(|x| Col::from_fn(x.len(), |i| x[i]))
    }
}

impl<F: Scalar> super::MatrixShape for faer::Mat<F> {
    fn matrix_rows(&self) -> usize {
        self.nrows()
    }
    fn matrix_cols(&self) -> usize {
        self.ncols()
    }
}
impl<F: Scalar> super::MatrixFinite for faer::Mat<F> {
    fn matrix_is_finite(&self) -> bool {
        if super::use_blocked_finite_scan::<F>(self.nrows()) {
            return finite_blocked_columns(self);
        }
        finite_scalar_columns(self)
    }
}

#[inline(never)]
fn finite_blocked_columns<F: Scalar>(matrix: &faer::Mat<F>) -> bool {
    (0..matrix.ncols())
        .all(|j| super::finite_slice_blocks(matrix.col_as_slice(j)))
}

#[inline(never)]
fn finite_scalar_columns<F: Scalar>(matrix: &faer::Mat<F>) -> bool {
    matrix.nrows() == 0
        || (0..matrix.ncols())
            .all(|j| matrix.col_as_slice(j).iter().all(|x| x.is_finite()))
}

impl<F: Scalar> super::MatrixIndex<F> for faer::Mat<F> {
    fn matrix_entry(&self, row: usize, col: usize) -> F {
        self[(row, col)]
    }

    fn thin_svd_kernel() -> Option<ThinSvdKernel<F>> {
        thin_svd_kernel::<F, false>()
    }

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    fn parallel_thin_svd_kernel() -> Option<ThinSvdKernel<F>> {
        thin_svd_kernel::<F, true>()
    }
}

fn thin_svd_kernel<F: Scalar, const PARALLEL: bool>() -> Option<ThinSvdKernel<F>>
{
    // Keep MatrixIndex available to scalars outside faer's arithmetic traits.
    let f32_kernel: ThinSvdKernel<f32> = thin_svd::<f32, PARALLEL>;
    let f64_kernel: ThinSvdKernel<f64> = thin_svd::<f64, PARALLEL>;
    let kernels: [&dyn Any; 2] = [&f32_kernel, &f64_kernel];
    kernels
        .into_iter()
        .find_map(|kernel| kernel.downcast_ref::<ThinSvdKernel<F>>().copied())
}

fn thin_svd<F: Scalar + faer_traits::RealField, const PARALLEL: bool>(
    rows: usize,
    cols: usize,
    matrix: &[F],
) -> Option<DenseSvd<F>> {
    // Keep the portable kernel for small parameter counts. It avoids faer's
    // setup cost on tiny matrices and preserves the small-model trajectory.
    if cols <= 3 {
        return None;
    }
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::svd::{ComputeSvdVectors, svd, svd_scratch};

    let par = Par::Seq;
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    let par = if PARALLEL && rayon::current_num_threads() > 1 {
        Par::rayon(0)
    } else {
        par
    };
    let a = faer::MatRef::from_row_major_slice(matrix, rows, cols);
    let mut singular = faer::diag::Diag::zeros(cols);
    let mut left = Mat::zeros(rows, cols);
    let mut right = Mat::zeros(cols, cols);
    let thin = ComputeSvdVectors::Thin;
    let mut scratch = MemBuffer::new(svd_scratch::<F>(
        rows,
        cols,
        thin,
        thin,
        par,
        Default::default(),
    ));
    svd(
        a,
        singular.as_mut(),
        Some(left.as_mut()),
        Some(right.as_mut()),
        par,
        MemStack::new(&mut scratch),
        Default::default(),
    )
    .ok()?;
    let singular = singular.column_vector().iter().copied().collect();
    let left = left.as_ref();
    let right = right.as_ref();
    let u = (0..rows)
        .flat_map(|i| (0..cols).map(move |j| left[(i, j)]))
        .collect();
    let v = (0..cols)
        .flat_map(|i| (0..cols).map(move |j| right[(i, j)]))
        .collect();
    DenseSvd::from_factors(rows, singular, u, v)
}

impl<F: Scalar> super::ScaleRowsInPlace<F> for Mat<F> {
    fn scale_rows_in_place(&mut self, factors: &[F]) {
        assert_eq!(self.nrows(), factors.len(), "row scale shape mismatch");
        for (i, &factor) in factors.iter().enumerate() {
            for j in 0..self.ncols() {
                self[(i, j)] = self[(i, j)] * factor;
            }
        }
    }
}

impl<F: Scalar> super::DenseBackend<F> for faer::Col<F> {
    type Matrix = faer::Mat<F>;
}

impl<V, F> super::MatVecInto<V, F> for faer::Mat<F>
where
    V: super::VectorLen + std::ops::Index<usize, Output = F>,
    F: super::Scalar,
{
    fn matvec_into(&self, input: &V, output: &mut [F]) {
        let (rows, cols) = (self.nrows(), self.ncols());
        assert_eq!(input.vec_len(), cols);
        assert_eq!(output.len(), rows);
        if rows >= 16 && cols >= 8 && super::primitive_float::<F>() {
            super::linalg::column_major_matvec(
                (0..cols).map(|j| self.col_as_slice(j)),
                input,
                output,
            );
            return;
        }
        for (i, value) in output.iter_mut().enumerate() {
            *value = (0..cols).map(|j| self[(i, j)] * input[j]).sum();
        }
    }
}
impl<V, F> super::MatTransposeVecInto<V, F> for faer::Mat<F>
where
    V: super::VectorLen + std::ops::IndexMut<usize, Output = F>,
    F: super::Scalar,
{
    fn mat_transpose_vec_into(&self, input: &[F], output: &mut V) {
        let (rows, cols) = (self.nrows(), self.ncols());
        assert_eq!(input.len(), rows);
        assert_eq!(output.vec_len(), cols);
        if rows >= 32 {
            if let Some(dot) = super::primitive_dot_kernel::<F>(
                native_dot::<f32>,
                native_dot::<f64>,
            ) {
                for j in 0..cols {
                    output[j] = dot(self.col_as_slice(j), input);
                }
                return;
            }
        }
        for j in 0..cols {
            output[j] = (0..rows).map(|i| self[(i, j)] * input[i]).sum();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::math::MatrixIndex;

    fn check_long_dot<F: Scalar>() {
        let mut x = Col::from_fn(67, |i| F::from_usize(i + 1).unwrap());
        let expected = F::from_usize((1..=67).map(|i| i * i).sum()).unwrap();
        assert_eq!(Dot::dot(&x, &x), expected);
        x[66] = F::nan();
        assert!(Dot::dot(&x, &x).is_nan());
    }

    #[test]
    fn dot_handles_long_columns_in_both_precisions() {
        check_long_dot::<f32>();
        check_long_dot::<f64>();
    }

    #[test]
    fn l2_norm_reads_an_owned_copy_of_a_strided_column() {
        fn check<F: Scalar>() {
            let matrix = Mat::from_fn(2, 65, |i, j| match (i, j) {
                (0, 0) => F::from_f64(3.0).unwrap(),
                (0, 64) => F::from_f64(4.0).unwrap(),
                (0, _) => F::zero(),
                _ => F::nan(),
            });
            let column = matrix.row(0).transpose();
            assert!(column.try_as_col_major().is_none());
            let owned = Col::from_fn(column.nrows(), |i| column[i]);
            assert_eq!(owned.norm_l2(), F::from_f64(5.0).unwrap());
        }
        check::<f32>();
        check::<f64>();
    }

    fn check_thin_svd<F: Scalar>(factor: ThinSvdKernel<F>) {
        let one = F::one();
        let half = F::from_f64(0.5).unwrap();
        let rows = 32;
        // Alternating rows constrain x[0] + x[2] = 1 and x[1] + x[3] = 2.
        let matrix: Vec<F> = (0..rows)
            .flat_map(|i| {
                if i % 2 == 0 {
                    [one, F::zero(), one, F::zero()]
                } else {
                    [F::zero(), half, F::zero(), half]
                }
            })
            .collect();
        let svd = factor(rows, 4, &matrix).expect("native thin SVD");
        let step = svd
            .trust_step(&vec![-one; rows], F::from_f64(2.0).unwrap(), None, 50)
            .expect("minimum-norm step");
        let tolerance = F::from_f64(32.0).unwrap() * F::epsilon();
        for (&value, expected) in step.iter().zip([half, one, half, one]) {
            assert!((value - expected).abs() <= tolerance, "{step:?}");
        }
    }

    #[test]
    fn thin_svd_rank_deficient_minimum_norm() {
        check_thin_svd(Mat::<f32>::thin_svd_kernel().unwrap());
        check_thin_svd(Mat::<f64>::thin_svd_kernel().unwrap());
    }

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    #[test]
    fn parallel_thin_svd_rank_deficient_minimum_norm() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(|| {
                check_thin_svd(Mat::<f32>::parallel_thin_svd_kernel().unwrap());
                check_thin_svd(Mat::<f64>::parallel_thin_svd_kernel().unwrap());
            });
    }

    fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() < tol
    }

    fn mat2(row0: [f64; 2], row1: [f64; 2]) -> Mat<f64> {
        let rows = [row0, row1];
        Mat::from_fn(2, 2, |i, j| rows[i][j])
    }

    #[test]
    fn matvec_known_values() {
        let a = mat2([1.0, 2.0], [3.0, 4.0]);
        let x = Col::<f64>::from_fn(2, |i| [5.0, 6.0][i]);
        let y = a.matvec(&x);
        assert_eq!(y.nrows(), 2);
        assert!(approx_eq(y[0], 17.0, 1e-12));
        assert!(approx_eq(y[1], 39.0, 1e-12));
    }

    #[test]
    fn mat_transpose_vec_known_values() {
        let a = mat2([1.0, 2.0], [3.0, 4.0]);
        let x = Col::<f64>::from_fn(2, |i| [5.0, 6.0][i]);
        let y = a.mat_transpose_vec(&x);
        assert_eq!(y.nrows(), 2);
        // Aᵀ x = [1·5 + 3·6, 2·5 + 4·6] = [23, 34]
        assert!(approx_eq(y[0], 23.0, 1e-12));
        assert!(approx_eq(y[1], 34.0, 1e-12));
    }

    #[test]
    fn gram_known_values() {
        let a = mat2([1.0, 2.0], [3.0, 4.0]);
        let g = a.gram();
        // AᵀA = [[10, 14], [14, 20]]
        assert_eq!(g.nrows(), 2);
        assert_eq!(g.ncols(), 2);
        assert!(approx_eq(g[(0, 0)], 10.0, 1e-12));
        assert!(approx_eq(g[(0, 1)], 14.0, 1e-12));
        assert!(approx_eq(g[(1, 0)], 14.0, 1e-12));
        assert!(approx_eq(g[(1, 1)], 20.0, 1e-12));
    }

    #[test]
    fn solve_spd_happy_path() {
        let a = mat2([4.0, 1.0], [1.0, 3.0]);
        let b = Col::<f64>::from_fn(2, |i| [1.0, 2.0][i]);
        let x = a.solve_spd(&b).expect("SPD system must solve");
        // Same hand-computed answer as the nalgebra test: x = [1/11, 7/11].
        assert!(approx_eq(x[0], 1.0 / 11.0, 1e-12));
        assert!(approx_eq(x[1], 7.0 / 11.0, 1e-12));
    }

    #[test]
    fn solve_spd_indefinite_returns_error() {
        let a = mat2([1.0, 2.0], [2.0, 1.0]);
        let b = Col::<f64>::from_fn(2, |i| [1.0, 1.0][i]);
        let err = a.solve_spd(&b).expect_err("indefinite must fail");
        assert_eq!(err, LinearSolveError::NotPositiveDefinite);
    }

    #[test]
    fn gram_of_rank_deficient_is_singular() {
        let a = mat2([1.0, 2.0], [2.0, 4.0]);
        let g = a.gram();
        let b = Col::<f64>::from_fn(2, |i| [1.0, 1.0][i]);
        let err = g.solve_spd(&b).expect_err("rank-deficient gram must fail");
        assert_eq!(err, LinearSolveError::NotPositiveDefinite);
    }

    #[test]
    fn add_diagonal_regularizes_singular_gram() {
        let a = mat2([1.0, 2.0], [2.0, 4.0]);
        let mut g = a.gram();
        let b = Col::<f64>::from_fn(2, |i| [1.0, 1.0][i]);
        assert!(g.clone().solve_spd(&b).is_err());
        g.add_diagonal_vector_in_place(&Col::<f64>::from_fn(2, |_| 1e-3));
        let x = g.solve_spd(&b).expect("damped gram must be SPD");
        assert_eq!(x.nrows(), 2);
    }

    #[test]
    fn matrix_identity_is_diagonal_ones() {
        let i: Mat<f64> = MatrixIdentity::identity(3);
        assert_eq!((i.nrows(), i.ncols()), (3, 3));
        for r in 0..3 {
            for c in 0..3 {
                let want = if r == c { 1.0 } else { 0.0 };
                assert!(approx_eq(i[(r, c)], want, 1e-12));
            }
        }
    }

    #[test]
    fn matrix_from_diagonal_places_vector_on_diagonal() {
        let d = Col::<f64>::from_fn(3, |i| [2.0, 3.0, 5.0][i]);
        let m: Mat<f64> = MatrixFromDiagonal::from_diagonal(&d);
        assert_eq!((m.nrows(), m.ncols()), (3, 3));
        for r in 0..3 {
            for c in 0..3 {
                let want = if r == c { d[r] } else { 0.0 };
                assert!(approx_eq(m[(r, c)], want, 1e-12));
            }
        }
    }

    #[test]
    fn rank_one_update_outer_product() {
        let mut a = Mat::<f64>::zeros(3, 3);
        let v = Col::<f64>::from_fn(3, |i| [1.0, 2.0, 3.0][i]);
        a.rank_one_update(2.0, &v);
        assert!(approx_eq(a[(0, 0)], 2.0, 1e-12));
        assert!(approx_eq(a[(0, 1)], 4.0, 1e-12));
        assert!(approx_eq(a[(0, 2)], 6.0, 1e-12));
        assert!(approx_eq(a[(1, 1)], 8.0, 1e-12));
        assert!(approx_eq(a[(2, 2)], 18.0, 1e-12));
    }

    #[test]
    fn symmetric_eigen_recovers_factorization() {
        // C = [[2, 1], [1, 2]] has eigenvalues 1, 3.
        let c = mat2([2.0, 1.0], [1.0, 2.0]);
        let (b, lambda) = c.try_eigh().expect("eigendecomposition");
        // Recompose: B diag(λ) Bᵀ.
        let mut bd = b.clone();
        for j in 0..2 {
            for i in 0..2 {
                bd[(i, j)] *= lambda[j];
            }
        }
        let mut recomposed = Mat::<f64>::zeros(2, 2);
        matmul(
            recomposed.as_mut(),
            Accum::Replace,
            bd.as_ref(),
            b.transpose(),
            1.0,
            Par::Seq,
        );
        for r in 0..2 {
            for c_idx in 0..2 {
                assert!(approx_eq(
                    recomposed[(r, c_idx)],
                    c[(r, c_idx)],
                    1e-10
                ));
            }
        }
    }

    #[test]
    fn add_diagonal_vector_in_place_adds_per_index() {
        let mut a = Mat::<f64>::from_fn(3, 3, |i, j| (i * 3 + j + 1) as f64);
        a.add_diagonal_vector_in_place(&Col::<f64>::from_fn(3, |i| {
            [10.0, 100.0, 1000.0][i]
        }));
        // Diagonal: 1+10=11, 5+100=105, 9+1000=1009; off-diagonal untouched.
        assert!(approx_eq(a[(0, 0)], 11.0, 1e-12));
        assert!(approx_eq(a[(1, 1)], 105.0, 1e-12));
        assert!(approx_eq(a[(2, 2)], 1009.0, 1e-12));
        assert!(approx_eq(a[(0, 1)], 2.0, 1e-12));
        assert!(approx_eq(a[(2, 1)], 8.0, 1e-12));
    }
}
