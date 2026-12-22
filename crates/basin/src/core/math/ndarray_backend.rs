use ndarray::{
    Array1, Array2, ArrayBase, ArrayView1, ArrayViewMut1, Axis, Data, DataMut,
    Dimension, Zip,
};
use rand::{Rng, RngExt};
use rand_distr::{Distribution, StandardNormal, uniform::SampleUniform};

use super::Scalar;
use super::cl_scaling::{
    BoxAffineScaling, cl_scaling_pair, max_feasible_step_component,
    project_strictly_inside_component,
};
use super::sample::{
    SampleStandardNormal, SampleUniformBox, assert_finite_box,
};
use super::{
    AddDiagonalVectorInPlace, ClampInPlace, ComponentDivAssign,
    ComponentMaxAssign, ComponentMulAssign, ComponentZip, Dot,
    FloorZerosInPlace, GeneralRankOneUpdate, GramMatrix, LinearSolveError,
    LinearSolveSpd, MatDiagonal, MatTransposeVec, MatVec, MatrixFromDiagonal,
    MatrixIdentity, MaxDiagonal, NegInPlace, NormInfinity, NormSquared,
    RankOneUpdate, ScaleInPlace, ScaledAdd, ScaledAddOutcome, SymmetricEigen,
    SymmetricEigenError, VectorIndex, VectorLen,
};

impl<F, S, D> ScaledAdd<F> for ArrayBase<S, D>
where
    F: Scalar,
    S: DataMut<Elem = F>,
    D: Dimension,
{
    fn scaled_add(&mut self, scalar: F, other: &Self) {
        apply_pairs(self, other, |x, y| *x = *x + scalar * *y);
    }

    fn assign_scaled_add(&mut self, source: &Self, scalar: F, other: &Self)
    where
        Self: Clone,
    {
        if self.shape() != source.shape() {
            self.clone_from(source);
        }
        assert_eq!(self.shape(), other.shape(), "scaled_add: shape mismatch");
        if let (Some(out), Some(lhs), Some(rhs)) =
            (self.as_slice_mut(), source.as_slice(), other.as_slice())
        {
            for ((out, &x), &y) in out.iter_mut().zip(lhs).zip(rhs) {
                *out = x + scalar * y;
            }
        } else {
            Zip::from(self)
                .and(source)
                .and(other)
                .for_each(|out, &x, &y| *out = x + scalar * y);
        }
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
        apply_pairs(self, other, |x, y| {
            let next = *x + scalar * *y;
            changed |= next != *x;
            finite &= next.is_finite();
            *x = next;
        });
        ScaledAddOutcome::from_components(changed, finite)
    }
}

fn apply_pairs<F, S, D>(
    lhs: &mut ArrayBase<S, D>,
    rhs: &ArrayBase<S, D>,
    mut apply: impl FnMut(&mut F, &F),
) where
    S: DataMut<Elem = F>,
    D: Dimension,
{
    assert_eq!(lhs.shape(), rhs.shape(), "scaled_add: shape mismatch");
    if let (Some(lhs), Some(rhs)) = (lhs.as_slice_mut(), rhs.as_slice()) {
        for (x, y) in lhs.iter_mut().zip(rhs) {
            apply(x, y);
        }
    } else {
        lhs.zip_mut_with(rhs, apply);
    }
}

impl<F, S, D> NormSquared<F> for ArrayBase<S, D>
where
    F: Scalar,
    S: Data<Elem = F>,
    D: Dimension,
{
    fn norm_squared(&self) -> F {
        self.iter().map(|x| *x * *x).sum()
    }

    fn norm_l2(&self) -> F {
        if let Some(values) = self.as_slice() {
            return super::norm_l2_slice(values);
        }
        if super::use_grouped_reduction::<F>(self.len()) {
            // Checkpoints restore standard layout. Keep the same grouping
            // across layouts by walking the strided input in logical order.
            const LANES: usize = super::GROUPED_DOT_LANES;
            let mut values = self.iter().copied();
            let mut sums = [-F::zero(); LANES];
            for _ in 0..self.len() / LANES {
                for sum in &mut sums {
                    let value = values.next().unwrap();
                    *sum = *sum + value * value;
                }
            }
            let sum =
                values.fold(sums.into_iter().sum::<F>(), |sum, x| sum + x * x);
            if let Some(norm) =
                super::norm_from_grouped_squares(sum, self.len())
            {
                return norm;
            }
        }
        super::norm_l2(self.iter().copied())
    }
}

impl<F, S, D> NormInfinity<F> for ArrayBase<S, D>
where
    F: Scalar,
    S: Data<Elem = F>,
    D: Dimension,
{
    fn norm_infinity(&self) -> F {
        match self.as_slice() {
            Some(values) => super::norm_infinity(values.iter().copied()),
            None => super::norm_infinity(self.iter().copied()),
        }
    }
}

impl<F, S, D> Dot<F> for ArrayBase<S, D>
where
    F: Scalar,
    S: Data<Elem = F>,
    D: Dimension,
{
    fn dot(&self, other: &Self) -> F {
        assert_eq!(self.shape(), other.shape(), "dot: shape mismatch");
        if self.ndim() == 1 {
            // Serde restores arrays in standard layout. Use the same
            // reduction for strided and contiguous vectors.
            let lhs = self.as_standard_layout();
            let rhs = other.as_standard_layout();
            return ndarray::linalg::Dot::dot(
                &ArrayView1::from(lhs.as_slice().unwrap()),
                &ArrayView1::from(rhs.as_slice().unwrap()),
            );
        }
        self.iter().zip(other.iter()).map(|(a, b)| *a * *b).sum()
    }
}

impl<F, S, D> NegInPlace for ArrayBase<S, D>
where
    F: Scalar,
    S: DataMut<Elem = F>,
    D: Dimension,
{
    fn neg_in_place(&mut self) {
        self.map_inplace(|x| *x = -*x);
    }
}

impl<F: Scalar + SampleUniform> SampleUniformBox for Array1<F> {
    fn sample_uniform_box<R: Rng + ?Sized>(
        lower: &Self,
        upper: &Self,
        rng: &mut R,
    ) -> Self {
        assert_eq!(
            lower.len(),
            upper.len(),
            "sample_uniform_box: bounds length mismatch"
        );
        assert_finite_box(lower, upper);
        Array1::from_shape_fn(lower.len(), |i| {
            rng.random_range(lower[i]..=upper[i])
        })
    }
}

impl<F: Scalar> VectorLen for Array1<F> {
    fn vec_len(&self) -> usize {
        self.len()
    }

    fn residual_buffer() -> Option<Self> {
        Some(Self::from_vec(Vec::new()))
    }
}

// Small products benefit from the direct loops. Larger products use ndarray's
// unrolled reductions or BLAS when enabled and the layout allows it.
const NATIVE_MATVEC_MIN_ENTRIES: usize = 128;

impl<F: Scalar> MatVec<Array1<F>> for Array2<F> {
    fn matvec(&self, x: &Array1<F>) -> Array1<F> {
        assert_eq!(
            x.len(),
            self.ncols(),
            "matvec: x has length {} but the matrix has {} columns",
            x.len(),
            self.ncols()
        );
        if self.len() >= NATIVE_MATVEC_MIN_ENTRIES {
            return ndarray::linalg::Dot::dot(self, x);
        }
        Array1::from_shape_fn(self.nrows(), |i| {
            self.row(i)
                .iter()
                .zip(x.iter())
                .map(|(a, xj)| *a * *xj)
                .sum()
        })
    }
}

impl<F: Scalar> MatTransposeVec<Array1<F>> for Array2<F> {
    fn mat_transpose_vec(&self, x: &Array1<F>) -> Array1<F> {
        assert_eq!(
            x.len(),
            self.nrows(),
            "mat_transpose_vec: x has length {} but the matrix has {} rows",
            x.len(),
            self.nrows()
        );
        if self.len() >= NATIVE_MATVEC_MIN_ENTRIES {
            // Checkpoints restore arrays in standard layout. Keep the
            // reduction identical for strided inputs.
            let matrix = self.as_standard_layout();
            let x = x.as_standard_layout();
            return ndarray::linalg::Dot::dot(&matrix.t(), &x);
        }
        Array1::from_shape_fn(self.ncols(), |j| {
            self.column(j)
                .iter()
                .zip(x.iter())
                .map(|(a, xi)| *a * *xi)
                .sum()
        })
    }

    fn mat_transpose_vec_to(&self, x: &Array1<F>, out: &mut Array1<F>) {
        assert_eq!(
            x.len(),
            self.nrows(),
            "transpose matvec input length mismatch"
        );
        if out.len() != self.ncols() {
            *out = self.mat_transpose_vec(x);
        } else if self.len() >= NATIVE_MATVEC_MIN_ENTRIES {
            let matrix = self.as_standard_layout();
            let x = x.as_standard_layout();
            ndarray::linalg::general_mat_vec_mul(
                F::one(),
                &matrix.t(),
                &x,
                F::zero(),
                out,
            );
        } else {
            for (value, column) in out.iter_mut().zip(self.columns()) {
                *value =
                    column.iter().zip(x.iter()).map(|(a, xi)| *a * *xi).sum();
            }
        }
    }
}

impl<F: Scalar> MatrixIdentity for Array2<F> {
    fn identity(n: usize) -> Self {
        Array2::eye(n)
    }
}

impl<F: Scalar> MatrixFromDiagonal<Array1<F>> for Array2<F> {
    fn from_diagonal(diag: &Array1<F>) -> Self {
        Array2::from_diag(diag)
    }
}

impl<F: Scalar> MatDiagonal<Array1<F>> for Array2<F> {
    fn diagonal(&self) -> Array1<F> {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "diagonal: matrix must be square, got {}x{}",
            self.nrows(),
            self.ncols()
        );
        self.diag().to_owned()
    }
}

impl<F: Scalar> GeneralRankOneUpdate<Array1<F>, F> for Array2<F> {
    fn general_rank_one_update(
        &mut self,
        alpha: F,
        u: &Array1<F>,
        v: &Array1<F>,
    ) {
        assert_eq!(
            self.nrows(),
            u.len(),
            "general_rank_one_update: matrix is {}x{} but u has length {}",
            self.nrows(),
            self.ncols(),
            u.len()
        );
        assert_eq!(
            self.ncols(),
            v.len(),
            "general_rank_one_update: matrix is {}x{} but v has length {}",
            self.nrows(),
            self.ncols(),
            v.len()
        );
        let n = self.ncols();
        if self.is_empty() {
            return;
        }
        // Contiguous rows let this update vectorize without allocating an
        // outer product or changing the order of the scalar operations.
        if let (Some(matrix), Some(u), Some(v)) =
            (self.as_slice_mut(), u.as_slice(), v.as_slice())
        {
            for (row, &ui) in matrix.chunks_exact_mut(n).zip(u) {
                let au = alpha * ui;
                for (entry, &vj) in row.iter_mut().zip(v) {
                    *entry = *entry + au * vj;
                }
            }
            return;
        }

        for i in 0..self.nrows() {
            let au = alpha * u[i];
            let mut row = self.row_mut(i);
            for (entry, &vj) in row.iter_mut().zip(v.iter()) {
                *entry = *entry + au * vj;
            }
        }
    }
}

impl<F: Scalar> RankOneUpdate<Array1<F>, F> for Array2<F> {
    fn rank_one_update(&mut self, alpha: F, v: &Array1<F>) {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "rank_one_update: matrix must be square, got {}x{}",
            self.nrows(),
            self.ncols()
        );
        assert_eq!(
            self.nrows(),
            v.len(),
            "rank_one_update: matrix is {}x{} but v has length {}",
            self.nrows(),
            self.ncols(),
            v.len()
        );
        // self[i, j] ← self[i, j] + α · v[i] · v[j], the symmetric `u == v`
        // case of `general_rank_one_update`. Explicit double-loop matches the
        // `DenseMatrix` pattern; ndarray's `outer`/broadcasting forms would
        // allocate.
        let n = self.nrows();
        for i in 0..n {
            let av = alpha * v[i];
            let mut row = self.row_mut(i);
            for j in 0..n {
                let entry = &mut row[j];
                *entry = *entry + av * v[j];
            }
        }
    }
}

impl<F: Scalar> SymmetricEigen<Array1<F>> for Array2<F> {
    fn try_eigh(&self) -> Result<(Self, Array1<F>), SymmetricEigenError> {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "try_eigh: matrix must be square, got {}x{}",
            self.nrows(),
            self.ncols()
        );
        let n = self.nrows();
        if_ndarray_blas! {{
            // Smaller matrices may not recover the LAPACK setup cost.
            if let Some(kernel) = super::lapack_eig::kernel::<F>().filter(|_| n >= 16) {
                let mut basis = self.as_standard_layout().into_owned();
                let packed = basis.as_slice_mut()
                    .expect("standard layout is contiguous");
                if let Some(eigenvalues) = kernel(n, packed) {
                    return Ok((basis.reversed_axes(), Array1::from_vec(eigenvalues)));
                }
            }
        }}
        // Jacobi takes row-major storage. This borrows standard arrays and
        // copies arrays with other layouts.
        let standard = self.as_standard_layout();
        let slice = standard
            .as_slice()
            .expect("as_standard_layout produces a contiguous row-major slice");
        let (eigenvalues, eigenvectors) =
            super::dense_eig::jacobi_eigen(slice, n)
                .ok_or(SymmetricEigenError::Failed)?;
        // `jacobi_eigen` returns the eigenvectors row-major with column `k`
        // the eigenvector for `eigenvalues[k]`, exactly what
        // `Array2::from_shape_vec` with the default C-order produces.
        let b = Array2::from_shape_vec((n, n), eigenvectors)
            .expect("jacobi_eigen returns n*n entries");
        Ok((b, Array1::from_vec(eigenvalues)))
    }
}

impl<F: Scalar> GramMatrix for Array2<F> {
    fn gram(&self) -> Self {
        let n = self.ncols();
        let mut g = Array2::zeros((n, n));
        if_ndarray_blas! {{
            use std::any::Any;
            // The crossover was measured on packed row-major Jacobians.
            if n >= 30 && self.len().saturating_mul(n) >= 50_000 {
                let input = (self as &dyn Any)
                    .downcast_ref::<Array2<f64>>();
                if let (Some(input), Some(output)) = (
                    input,
                    (&mut g as &mut dyn Any).downcast_mut::<Array2<f64>>(),
                ) {
                    let input = input.as_standard_layout();
                    if super::blas_gram::gram(
                        self.nrows(),
                        n,
                        input.as_slice().unwrap(),
                        output.as_slice_mut().expect("new Gram matrix is row-major"),
                        true,
                    ) {
                        return g;
                    }
                }
            }
        }}
        // For narrow or small matrices, the row loop avoids the overhead of
        // dispatching and packing a matrix product.
        if n >= 5 && self.len().saturating_mul(n) >= 256 {
            // Match the layout used after a checkpoint round trip.
            let matrix = self.as_standard_layout();
            ndarray::linalg::general_mat_mul(
                F::one(),
                &matrix.t(),
                &matrix,
                F::zero(),
                &mut g,
            );
            return g;
        }

        for row in self.rows() {
            for (i, &ci) in row.iter().enumerate() {
                let mut grow = g.row_mut(i);
                for (gij, &cj) in grow.iter_mut().zip(row.iter()) {
                    *gij = *gij + ci * cj;
                }
            }
        }
        g
    }
}

impl<F: Scalar> AddDiagonalVectorInPlace<Array1<F>> for Array2<F> {
    fn add_diagonal_vector_in_place(&mut self, diag: &Array1<F>) {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "add_diagonal_vector_in_place: matrix must be square, got {}x{}",
            self.nrows(),
            self.ncols()
        );
        assert_eq!(
            self.nrows(),
            diag.len(),
            "add_diagonal_vector_in_place: matrix is {}x{} but diag has length {}",
            self.nrows(),
            self.ncols(),
            diag.len()
        );
        let mut d = self.diag_mut();
        for (entry, &di) in d.iter_mut().zip(diag.iter()) {
            *entry = *entry + di;
        }
    }
}

impl<F: Scalar> MaxDiagonal<F> for Array2<F> {
    fn max_diagonal(&self) -> F {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "max_diagonal: matrix must be square, got {}x{}",
            self.nrows(),
            self.ncols()
        );
        self.diag().iter().copied().fold(F::neg_infinity(), F::max)
    }
}

impl<F: Scalar> LinearSolveSpd<Array1<F>> for Array2<F> {
    fn solve_spd(&self, b: &Array1<F>) -> Result<Array1<F>, LinearSolveError> {
        assert_eq!(
            self.nrows(),
            self.ncols(),
            "solve_spd: matrix must be square, got {}x{}",
            self.nrows(),
            self.ncols()
        );
        assert_eq!(
            self.nrows(),
            b.len(),
            "solve_spd: matrix is {}x{} but rhs has length {}",
            self.nrows(),
            self.ncols(),
            b.len()
        );
        let n = self.nrows();
        if_ndarray_blas! {{
            // At 32 rows, LAPACK amortizes its setup and the packing cost
            // in both precisions, including for strided inputs.
            if n >= 32 {
                if let Some(result) = solve_spd_lapack(self, b) {
                    return result;
                }
            }
        }}
        // The Rust solver takes row-major storage.
        let standard = self.as_standard_layout();
        let rhs = b.as_standard_layout();
        let slice = standard
            .as_slice()
            .expect("as_standard_layout produces a contiguous row-major slice");
        let b_slice = rhs.as_slice().expect("standard layout is contiguous");
        super::dense_chol::cholesky_solve_spd(slice, n, b_slice)
            .map(Array1::from_vec)
            .ok_or(LinearSolveError::NotPositiveDefinite)
    }
}

if_ndarray_blas! {
    fn solve_spd_lapack<F: Scalar>(
        a: &Array2<F>,
        b: &Array1<F>,
    ) -> Option<Result<Array1<F>, LinearSolveError>> {
        let kernel = super::lapack_chol::kernel::<F>()?;

        // Keep packed column-major storage. For row-major storage, LAPACK
        // sees the transpose, so use its upper triangle for ndarray's lower.
        let (mut factor, triangle) = if a.t().is_standard_layout() {
            (a.to_owned(), b'L')
        } else {
            (a.as_standard_layout().into_owned(), b'U')
        };
        let mut x = b.as_standard_layout().into_owned();
        let result = kernel(triangle, factor.as_slice_memory_order_mut()?, x.as_slice_mut()?)?;
        Some(result.map(|()| x))
    }
}

impl<F: Scalar> VectorIndex<F> for Array1<F> {
    fn get_scalar(&self, i: usize) -> F {
        self[i]
    }
    fn set_scalar(&mut self, i: usize, value: F) {
        self[i] = value;
    }
}

impl<F: Scalar> SampleStandardNormal for Array1<F>
where
    StandardNormal: Distribution<F>,
{
    fn sample_standard_normal<R: Rng + ?Sized>(
        template: &Self,
        rng: &mut R,
    ) -> Self {
        Array1::from_shape_fn(template.len(), |_| StandardNormal.sample(rng))
    }
}

impl<F, S, D> ScaleInPlace<F> for ArrayBase<S, D>
where
    F: Scalar,
    S: DataMut<Elem = F>,
    D: Dimension,
{
    fn scale_in_place(&mut self, scalar: F) {
        self.map_inplace(|x| *x = *x * scalar);
    }
}

impl<F, S, D> ComponentMulAssign for ArrayBase<S, D>
where
    F: Scalar,
    S: DataMut<Elem = F>,
    D: Dimension,
{
    fn component_mul_assign(&mut self, other: &Self) {
        assert_eq!(
            self.shape(),
            other.shape(),
            "component_mul_assign: shape mismatch"
        );
        self.zip_mut_with(other, |x, y| *x = *x * *y);
    }
}

impl<F, S, D> ComponentMaxAssign for ArrayBase<S, D>
where
    F: Scalar,
    S: DataMut<Elem = F>,
    D: Dimension,
{
    fn component_max_assign(&mut self, other: &Self) {
        assert_eq!(
            self.shape(),
            other.shape(),
            "component_max_assign: shape mismatch"
        );
        self.zip_mut_with(other, |x, y| *x = x.max(*y));
    }
}

impl<F, S, D> FloorZerosInPlace<F> for ArrayBase<S, D>
where
    F: Scalar,
    S: DataMut<Elem = F>,
    D: Dimension,
{
    fn floor_zeros_in_place(&mut self, value: F) {
        self.map_inplace(|x| {
            if *x <= F::zero() {
                *x = value;
            }
        });
    }
}

impl<F, S, D> ComponentDivAssign for ArrayBase<S, D>
where
    F: Scalar,
    S: DataMut<Elem = F>,
    D: Dimension,
{
    fn component_div_assign(&mut self, other: &Self) {
        assert_eq!(
            self.shape(),
            other.shape(),
            "component_div_assign: shape mismatch"
        );
        self.zip_mut_with(other, |x, y| *x = *x / *y);
    }
}

impl<F, S, D> ComponentZip<F> for ArrayBase<S, D>
where
    F: Scalar,
    S: Data<Elem = F>,
    D: Dimension,
{
    fn all_zip(
        &self,
        other: &Self,
        mut predicate: impl FnMut(F, F) -> bool,
    ) -> bool {
        assert_eq!(self.shape(), other.shape(), "all_zip: shape mismatch");
        self.iter()
            .zip(other.iter())
            .all(|(x, y)| predicate(*x, *y))
    }
}

impl<F, S, D> ClampInPlace for ArrayBase<S, D>
where
    F: Scalar,
    S: DataMut<Elem = F>,
    D: Dimension,
{
    fn clamp_in_place(&mut self, lower: &Self, upper: &Self) {
        assert_eq!(
            self.shape(),
            lower.shape(),
            "clamp_in_place: lower shape mismatch"
        );
        assert_eq!(
            self.shape(),
            upper.shape(),
            "clamp_in_place: upper shape mismatch"
        );
        ndarray::Zip::from(self)
            .and(lower)
            .and(upper)
            // `Float` has no `clamp`; `max(lo).min(hi)` matches the
            // `f64::clamp` result on finite, ordered bounds.
            .for_each(|x, &lo, &hi| *x = (*x).max(lo).min(hi));
    }
}

impl<F, S, D> BoxAffineScaling<F> for ArrayBase<S, D>
where
    F: Scalar,
    S: DataMut<Elem = F>,
    D: Dimension,
{
    fn compute_cl_scaling(
        &self,
        gradient: &Self,
        lower: &Self,
        upper: &Self,
        d_sq: &mut Self,
        c_diag: &mut Self,
    ) {
        assert_eq!(
            self.shape(),
            gradient.shape(),
            "compute_cl_scaling: gradient shape mismatch"
        );
        assert_eq!(
            self.shape(),
            lower.shape(),
            "compute_cl_scaling: lower shape mismatch"
        );
        assert_eq!(
            self.shape(),
            upper.shape(),
            "compute_cl_scaling: upper shape mismatch"
        );
        assert_eq!(
            self.shape(),
            d_sq.shape(),
            "compute_cl_scaling: d_sq shape mismatch"
        );
        assert_eq!(
            self.shape(),
            c_diag.shape(),
            "compute_cl_scaling: c_diag shape mismatch"
        );
        ndarray::Zip::from(d_sq)
            .and(c_diag)
            .and(self)
            .and(gradient)
            .and(lower)
            .and(upper)
            .for_each(|d, c, &x, &g, &l, &u| {
                let (d_sq_i, c_i) = cl_scaling_pair::<F>(x, g, l, u);
                *d = d_sq_i;
                *c = c_i;
            });
    }

    fn max_feasible_step(&self, step: &Self, lower: &Self, upper: &Self) -> F {
        assert_eq!(
            self.shape(),
            step.shape(),
            "max_feasible_step: step shape mismatch"
        );
        assert_eq!(
            self.shape(),
            lower.shape(),
            "max_feasible_step: lower shape mismatch"
        );
        assert_eq!(
            self.shape(),
            upper.shape(),
            "max_feasible_step: upper shape mismatch"
        );
        let mut tau = F::infinity();
        ndarray::Zip::from(self)
            .and(step)
            .and(lower)
            .and(upper)
            .for_each(|&x, &s, &l, &u| {
                let t = max_feasible_step_component::<F>(x, s, l, u);
                if t < tau {
                    tau = t;
                }
            });
        tau
    }

    fn cl_kkt_inf_norm(&self, d_sq: &Self) -> F {
        assert_eq!(
            self.shape(),
            d_sq.shape(),
            "cl_kkt_inf_norm: shape mismatch"
        );
        let mut best = F::zero();
        ndarray::Zip::from(self).and(d_sq).for_each(|&v, &d| {
            let candidate = <F as num_traits::Float>::abs(v) / d;
            if candidate > best {
                best = candidate;
            }
        });
        best
    }

    fn weighted_norm_squared(&self, weights: &Self) -> F {
        assert_eq!(
            self.shape(),
            weights.shape(),
            "weighted_norm_squared: shape mismatch"
        );
        let mut sum = F::zero();
        ndarray::Zip::from(self)
            .and(weights)
            .for_each(|&v, &w| sum = sum + v * v * w);
        sum
    }

    fn project_strictly_inside(
        &mut self,
        lower: &Self,
        upper: &Self,
        rstep: F,
    ) {
        assert_eq!(
            self.shape(),
            lower.shape(),
            "project_strictly_inside: lower shape mismatch"
        );
        assert_eq!(
            self.shape(),
            upper.shape(),
            "project_strictly_inside: upper shape mismatch"
        );
        ndarray::Zip::from(self)
            .and(lower)
            .and(upper)
            .for_each(|x, &l, &u| {
                *x = project_strictly_inside_component::<F>(*x, l, u, rstep);
            });
    }
}

impl<F: Scalar> super::FactorizePivotedQr<Array1<F>, F> for Array2<F> {
    type Factorization = super::QrFactorization<F>;
    fn factorize_pivoted_qr(
        &self,
        b: &Array1<F>,
    ) -> Result<Self::Factorization, super::QrSolveError> {
        let a = self.as_standard_layout().iter().copied().collect();
        let rhs: Vec<_> = b.iter().copied().collect();
        super::dense_qr::factorize(self.nrows(), self.ncols(), a, &rhs)
    }
}
impl<F: Scalar> super::RegularizedQrSolve<Array1<F>, F>
    for super::QrFactorization<F>
{
    fn column_norms_squared(&self) -> Array1<F> {
        Array1::from_vec(self.norms_squared())
    }
    fn solve_regularized(
        &self,
        mu: F,
        diagonal: &Array1<F>,
        tolerance: Option<F>,
    ) -> Result<Array1<F>, super::QrSolveError> {
        let d: Vec<_> = diagonal.iter().copied().collect();
        self.solve(mu, &d, tolerance).map(Array1::from_vec)
    }
}

impl<F: Scalar> super::MatrixShape for Array2<F> {
    fn matrix_rows(&self) -> usize {
        self.nrows()
    }
    fn matrix_cols(&self) -> usize {
        self.ncols()
    }
}
impl<F: Scalar> super::MatrixFinite for Array2<F> {
    fn matrix_is_finite(&self) -> bool {
        match self.as_slice_memory_order() {
            Some(values) => values.iter().all(|x| x.is_finite()),
            None => self.iter().all(|x| x.is_finite()),
        }
    }
}
impl<F: Scalar> super::MatrixIndex<F> for Array2<F> {
    fn matrix_entry(&self, row: usize, col: usize) -> F {
        self[(row, col)]
    }

    if_ndarray_blas! {
        fn thin_svd_kernel() -> Option<super::dense_svd::ThinSvdKernel<F>> {
            use super::dense_svd::ThinSvdKernel;
            use std::any::Any;

            let f32_kernel: ThinSvdKernel<f32> = thin_svd::<f32>;
            let f64_kernel: ThinSvdKernel<f64> = thin_svd::<f64>;
            let kernels: [&dyn Any; 2] = [&f32_kernel, &f64_kernel];
            kernels.into_iter().find_map(|kernel| {
                kernel.downcast_ref::<ThinSvdKernel<F>>().copied()
            })
        }
    }
}

if_ndarray_blas! {
    fn thin_svd<F: super::lapack_svd::Gesdd>(
        rows: usize,
        cols: usize,
        matrix: &[F],
    ) -> Option<super::dense_svd::DenseSvd<F>> {
        // Keep the portable SVD for small models that cannot amortize LAPACK setup.
        if cols < 8 || (cols < 16 && rows / cols < 6) {
            return None;
        }
        super::lapack_svd::factor(rows, cols, matrix)
    }
}

impl<F: Scalar> super::DenseMatrixFromFn<F> for Array1<F> {
    type Matrix = Array2<F>;
    fn dense_from_fn<G: FnMut(usize, usize) -> F>(
        rows: usize,
        cols: usize,
        mut f: G,
    ) -> Self::Matrix {
        Array2::from_shape_fn((rows, cols), |(i, j)| f(i, j))
    }
    fn dense_from_fn_into<G: FnMut(usize, usize) -> F>(
        rows: usize,
        cols: usize,
        mut f: G,
        out: &mut Self::Matrix,
    ) {
        if out.dim() != (rows, cols) {
            *out = Array2::from_shape_fn((rows, cols), |(i, j)| f(i, j));
        } else {
            for ((i, j), value) in out.indexed_iter_mut() {
                *value = f(i, j);
            }
        }
    }
}
impl<F: Scalar> super::SquareMatrixFromFn<F> for Array2<F> {
    fn square_from_fn(n: usize, entry: impl FnMut(usize, usize) -> F) -> Self {
        <Array1<F> as super::DenseMatrixFromFn<F>>::dense_from_fn(n, n, entry)
    }

    fn square_from_fn_into(
        n: usize,
        entry: impl FnMut(usize, usize) -> F,
        out: &mut Self,
    ) {
        <Array1<F> as super::DenseMatrixFromFn<F>>::dense_from_fn_into(
            n, n, entry, out,
        );
    }
}

impl<F: Scalar> super::ScaleRowsInPlace<F> for Array2<F> {
    fn scale_rows_in_place(&mut self, factors: &[F]) {
        assert_eq!(self.nrows(), factors.len(), "row scale shape mismatch");
        for (mut row, &factor) in self.rows_mut().into_iter().zip(factors) {
            row.mapv_inplace(|v| v * factor);
        }
    }
}

impl<F: Scalar> super::DenseBackend<F> for ndarray::Array1<F> {
    type Matrix = ndarray::Array2<F>;
}

// Pack at most this many generic vector entries at a time to keep the products
// allocation-free.
const PRODUCT_BLOCK: usize = 128;

fn matvec_with_packed_input<V, F>(matrix: &Array2<F>, input: &V, out: &mut [F])
where
    V: std::ops::Index<usize, Output = F>,
    F: Scalar,
{
    let mut buffer = [F::zero(); PRODUCT_BLOCK];
    let mut out = ArrayViewMut1::from(out);
    for (i, block) in
        matrix.axis_chunks_iter(Axis(1), PRODUCT_BLOCK).enumerate()
    {
        let packed = &mut buffer[..block.ncols()];
        for (j, value) in packed.iter_mut().enumerate() {
            *value = input[i * PRODUCT_BLOCK + j];
        }
        let beta = if i == 0 { F::zero() } else { F::one() };
        ndarray::linalg::general_mat_vec_mul(
            F::one(),
            &block,
            &ArrayView1::from(&*packed),
            beta,
            &mut out,
        );
    }
}

impl<V, F> super::MatVecInto<V, F> for Array2<F>
where
    V: super::VectorLen + std::ops::Index<usize, Output = F>,
    F: super::Scalar,
{
    fn matvec_into(&self, input: &V, output: &mut [F]) {
        let (rows, cols) = self.dim();
        assert_eq!(input.vec_len(), cols);
        assert_eq!(output.len(), rows);
        if super::primitive_float::<F>() {
            if cols >= 16 && self.len() >= 2048 && self.is_standard_layout() {
                matvec_with_packed_input(self, input, output);
                return;
            }
            if rows >= 16 && cols >= 8 {
                if let Some(columns) = self.t().as_slice() {
                    super::linalg::column_major_matvec(
                        columns.chunks_exact(rows),
                        input,
                        output,
                    );
                    return;
                }
            }
        }
        for (i, value) in output.iter_mut().enumerate() {
            *value = (0..cols).map(|j| self[(i, j)] * input[j]).sum();
        }
    }
}
impl<V, F> super::MatTransposeVecInto<V, F> for Array2<F>
where
    V: super::VectorLen + std::ops::IndexMut<usize, Output = F>,
    F: super::Scalar,
{
    fn mat_transpose_vec_into(&self, input: &[F], output: &mut V) {
        let (rows, cols) = self.dim();
        assert_eq!(input.len(), rows);
        assert_eq!(output.vec_len(), cols);
        if super::primitive_float::<F>() && rows >= 16 && self.len() >= 1024 {
            if let Some(matrix) = self.as_slice() {
                super::linalg::row_major_mat_transpose_vec(
                    matrix, cols, input, output,
                );
                return;
            }
        }
        // Match the packed path's logical row order for strided matrices.
        for j in 0..cols {
            output[j] = (0..rows).map(|i| self[(i, j)] * input[i]).sum();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ndarray::{array, s};
    use super::{
        Array1, Array2, Dot, GeneralRankOneUpdate, GramMatrix,
        LinearSolveError, LinearSolveSpd, MatTransposeVec, MatVec,
        NormInfinity, NormSquared, Scalar, ScaledAdd,
    };

    fn check_matrix_vector_products<F: Scalar>() {
        let strided = Array2::from_shape_fn((24, 30), |(i, j)| {
            F::from_usize((i * 3 + j * 7) % 17).unwrap()
        })
        .slice_move(s![..;-2, ..;2]);
        let contiguous = strided.as_standard_layout().into_owned();
        for matrix in [
            strided,
            contiguous,
            Array2::zeros((0, 15)),
            Array2::zeros((12, 0)),
        ] {
            let (m, n) = matrix.dim();
            let x =
                Array1::from_shape_fn(2 * n, |i| F::from_usize(i % 5).unwrap())
                    .slice_move(s![..;-2]);
            let y =
                Array1::from_shape_fn(2 * m, |i| F::from_usize(i % 7).unwrap())
                    .slice_move(s![..;-2]);
            let expected = Array1::from_shape_fn(m, |i| {
                (0..n).map(|j| matrix[(i, j)] * x[j]).sum::<F>()
            });
            let expected_transpose = Array1::from_shape_fn(n, |j| {
                (0..m).map(|i| matrix[(i, j)] * y[i]).sum::<F>()
            });
            assert_eq!(matrix.matvec(&x), expected);
            assert_eq!(matrix.mat_transpose_vec(&y), expected_transpose);

            let mut out =
                Array1::from_elem(2 * n, F::nan()).slice_move(s![..;-2]);
            let strides = out.strides()[0];
            matrix.mat_transpose_vec_to(&y, &mut out);
            assert_eq!(out, expected_transpose);
            assert_eq!(out.strides()[0], strides);
        }
    }

    #[test]
    fn matrix_vector_products_support_strided_and_empty_inputs() {
        check_matrix_vector_products::<f32>();
        check_matrix_vector_products::<f64>();
    }

    fn check_rank_one_update<F: Scalar>() {
        let strided = Array2::<F>::ones((8, 24)).slice_move(s![..; 2, ..;-2]);
        let contiguous = strided.as_standard_layout().into_owned();
        for mut matrix in [strided, contiguous, Array2::zeros((4, 0))] {
            let u = Array1::from_shape_fn(matrix.nrows(), |i| {
                F::from_usize(i).unwrap()
            });
            let v = Array1::from_shape_fn(matrix.ncols(), |j| {
                F::from_usize(j + 1).unwrap()
            });
            let expected = Array2::from_shape_fn(matrix.dim(), |(i, j)| {
                matrix[(i, j)] - u[i] * v[j]
            });
            matrix.general_rank_one_update(-F::one(), &u, &v);
            assert_eq!(matrix, expected);
        }
    }

    #[test]
    fn rank_one_update_supports_contiguous_strided_and_empty_matrices() {
        check_rank_one_update::<f32>();
        check_rank_one_update::<f64>();
    }

    fn check_gram<F: Scalar>() {
        for (rows, cols) in [(0, 8), (3, 0), (3, 2), (11, 8), (64, 30)] {
            let source =
                Array2::from_shape_fn((2 * rows, 2 * cols), |(i, j)| {
                    if i % 2 == 0 || j % 2 != 0 {
                        // The view below skips these storage locations.
                        F::nan()
                    } else {
                        F::from_usize((i * 3 + j * 7) % 17).unwrap()
                            / F::from_usize(17).unwrap()
                    }
                });
            let source = source.slice_move(s![..;-2, ..;2]);
            for matrix in [&source, &source.as_standard_layout().into_owned()] {
                let gram = matrix.gram();
                assert_eq!(gram.dim(), (cols, cols));
                for ((i, j), &actual) in gram.indexed_iter() {
                    let expected: F = source
                        .column(i)
                        .iter()
                        .zip(source.column(j).iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                    let tolerance = F::from_usize(rows).unwrap()
                        * F::epsilon()
                        * F::one().max(expected.abs());
                    assert!((actual - expected).abs() <= tolerance);
                }
            }
        }

        // A zero column makes the normal equations singular.
        for (rows, cols) in [(8, 8), (64, 30)] {
            let mut source =
                Array2::<F>::from_shape_fn((rows, cols), |(i, j)| {
                    if i == j { F::one() } else { F::zero() }
                });
            source.column_mut(cols - 1).fill(F::zero());
            assert_eq!(
                source.gram().solve_spd_owned(Array1::ones(cols)),
                Err(LinearSolveError::NotPositiveDefinite),
            );
        }
    }

    #[test]
    fn gram_preserves_shape_strides_and_rank() {
        check_gram::<f32>();
        check_gram::<f64>();
    }

    #[test]
    fn dot_uses_native_reduction_for_contiguous_vectors() {
        // Cancellation distinguishes the native reduction from a serial sum.
        let lhs = array![1e16, 1.0, -1e16, 0.0, -1e16, 0.0, 1e16, 0.0];
        let rhs = Array1::ones(lhs.len());
        let expected = super::ndarray::linalg::Dot::dot(&lhs, &rhs);
        assert_eq!(Dot::dot(&lhs, &rhs), expected);
        assert_eq!(Dot::dot(&lhs.into_dyn(), &rhs.into_dyn()), expected,);
    }

    #[test]
    fn vector_kernels_respect_strided_layouts() {
        let source = array![[1e16, f64::NAN, -1e16], [1.0, f64::NAN, -4.0]]
            .slice_move(s![.., ..;2]);
        let weights = Array2::ones((2, 2));
        assert_eq!(Dot::dot(&source, &weights), -3.0);
        assert_eq!(source.norm_infinity(), 1e16);
        let contiguous = source.as_standard_layout().into_owned();
        assert_eq!(Dot::dot(&contiguous, &weights), -3.0);

        let mut out = Array2::zeros((0, 0));
        out.assign_scaled_add(&source, 2.0, &weights);
        assert_eq!(out, array![[1e16 + 2.0, -1e16 + 2.0], [3.0, -2.0]]);
        out.scaled_add(2.0, &weights);
        assert_eq!(out, array![[1e16 + 4.0, -1e16 + 4.0], [5.0, 0.0]]);
    }

    #[test]
    fn l2_norm_preserves_grouping_across_strided_layouts() {
        fn check<F: Scalar>() {
            let padded = Array1::from_shape_fn(130, |i| {
                if i % 2 == 0 {
                    F::from_f64((0.71 * i as f64).sin()).unwrap()
                } else {
                    F::nan()
                }
            });
            for view in [padded.slice(s![..; 2]), padded.slice(s![..129; -2])] {
                let expected = view.iter().copied().collect::<Array1<_>>();
                assert!(view.as_slice().is_none());
                assert_eq!(view.norm_l2(), expected.norm_l2());
            }
        }
        check::<f32>();
        check::<f64>();
    }
}
