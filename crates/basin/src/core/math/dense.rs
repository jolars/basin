//! Hand-rolled dense matrix for the `Vec<F>` backend.
//!
//! basin's default param backend is `Vec<F>` (no external crate). The
//! matrix-capable backends (nalgebra, faer) bring their own dense matrix
//! types, but `Vec<F>` had none, so the linear-constraint solvers
//! ([`BarrierMethod`](crate::solver::BarrierMethod),
//! [`AugmentedLagrangianMethod`](crate::solver::AugmentedLagrangianMethod)),
//! which only need `A x` and `Aᵀ v`, were a compile-time error on the default
//! backend (tenet 5).
//!
//! [`DenseMatrix`] closes that gap with the two matvec ops plus the handful of
//! dense ops BFGS needs ([`MatrixIdentity`], [`ScaleInPlace`], and the
//! rank-one Hessian update [`GeneralRankOneUpdate`]), so BFGS also runs on the
//! default backend. CMA-ES runs too: [`DenseMatrix`] additionally implements
//! [`RankOneUpdate`](super::RankOneUpdate),
//! [`MatrixFromDiagonal`](super::MatrixFromDiagonal),
//! [`MatDiagonal`](super::MatDiagonal), and (the load-bearing op) a pure-Rust
//! symmetric eigendecomposition [`SymmetricEigen`](super::SymmetricEigen) via a
//! cyclic Jacobi solver (`dense_eig`). The SPD *solve* layer is also here:
//! [`GramMatrix`](super::GramMatrix) (`JᵀJ`),
//! [`AddDiagonalVectorInPlace`](super::AddDiagonalVectorInPlace) (Marquardt
//! damping), and the load-bearing [`LinearSolveSpd`](super::LinearSolveSpd) via
//! a pure-Rust Cholesky (`dense_chol`), so the normal-equations least-squares
//! solvers all run on `Vec<f64>`: Gauss-Newton, Levenberg-Marquardt, and
//! (with the diagonal-scaling op [`MaxDiagonal`](super::MaxDiagonal))
//! [`BoundedLevenbergMarquardt`](crate::BoundedLevenbergMarquardt). [`FactorizePivotedQr`](super::FactorizePivotedQr)
//! additionally supplies Householder QR with numerical column pivoting and
//! reusable diagonal regularization, used by
//! [`LevenbergMarquardtQr`](crate::LevenbergMarquardtQr). It is shared with
//! ndarray and requires neither BLAS/LAPACK nor an optional feature.
//!
//! The scalar `F` defaults to `f64` so existing `DenseMatrix` references keep
//! resolving to `DenseMatrix<f64>` unchanged.

use super::Scalar;
use super::{
    AddDiagonalVectorInPlace, GeneralRankOneUpdate, GramMatrix,
    LinearSolveError, LinearSolveSpd, MatDiagonal, MatTransposeVec, MatVec,
    MatrixFromDiagonal, MatrixIdentity, MaxDiagonal, RankOneUpdate,
    ScaleInPlace, SymmetricEigen, SymmetricEigenError,
};

/// Row-major dense matrix, the matrix companion to `Vec<F>` as the param
/// vector. `F` defaults to `f64` so the type name `DenseMatrix` keeps
/// resolving to `DenseMatrix<f64>` unchanged.
///
/// Storage is row-major (`data[i * cols + j] = A[i, j]`), the natural layout
/// for a linear-constraint matrix where each row is one constraint
/// `aᵢᵀ x ≤ bᵢ`. This is also what makes [`from_row_slice`](Self::from_row_slice)
/// a transparent mirror of `nalgebra::DMatrix::from_row_slice`.
///
/// The type implements [`MatVec`] (`A x`) and [`MatTransposeVec`] (`Aᵀ v`)
/// for the linear-constraint solvers, plus [`MatrixIdentity`],
/// [`ScaleInPlace`], and `GeneralRankOneUpdate` for BFGS, and
/// `RankOneUpdate`, [`MatrixFromDiagonal`], `MatDiagonal`, and a Jacobi
/// [`SymmetricEigen`] for CMA-ES, and the SPD-solve quartet [`GramMatrix`],
/// `AddDiagonalVectorInPlace`, `MaxDiagonal`, and a Cholesky
/// [`LinearSolveSpd`] for the normal-equations least-squares family
/// (Gauss-Newton, Levenberg-Marquardt, and bounded LM).
/// [`FactorizePivotedQr`](super::FactorizePivotedQr) supports the opt-in QR
/// route with explicit numerical rank checks after regularization.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DenseMatrix<F = f64> {
    /// Row-major entries: `data[i * cols + j] = A[i, j]`.
    data: Vec<F>,
    rows: usize,
    cols: usize,
}

impl<F: Scalar> DenseMatrix<F> {
    pub(crate) fn fill_from_fn<G: FnMut(usize, usize) -> F>(
        &mut self,
        rows: usize,
        cols: usize,
        mut f: G,
    ) {
        self.data.resize(rows * cols, F::zero());
        self.rows = rows;
        self.cols = cols;
        for i in 0..rows {
            for j in 0..cols {
                self.data[i * cols + j] = f(i, j);
            }
        }
    }

    /// Build a `rows × cols` matrix from a **row-major** slice (`data[i * cols
    /// + j] = A[i, j]`). Mirrors `nalgebra::DMatrix::from_row_slice`.
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != rows * cols`.
    pub fn from_row_slice(rows: usize, cols: usize, data: &[F]) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "DenseMatrix::from_row_slice: expected {} entries for a {}×{} matrix, got {}",
            rows * cols,
            rows,
            cols,
            data.len()
        );
        Self {
            data: data.to_vec(),
            rows,
            cols,
        }
    }

    /// Build a `rows × cols` matrix from a per-entry closure `(i, j) -> A[i,
    /// j]`. Mirrors `faer::Mat::from_fn`. The closure is called once per entry
    /// in row-major order.
    pub fn from_fn<G: FnMut(usize, usize) -> F>(
        rows: usize,
        cols: usize,
        mut f: G,
    ) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                data.push(f(i, j));
            }
        }
        Self { data, rows, cols }
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// Read entry `A[i, j]`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= nrows()` or `j >= ncols()`.
    pub fn get(&self, i: usize, j: usize) -> F {
        assert!(
            i < self.rows && j < self.cols,
            "DenseMatrix::get: index ({i}, {j}) out of bounds for a {}×{} matrix",
            self.rows,
            self.cols
        );
        self.data[i * self.cols + j]
    }

    /// Write entry `A[i, j] = value`.
    ///
    /// Companion to [`get`](Self::get) for the in-place, element-level fills the
    /// NEWUOA model core performs on its small dense matrices (the `from_fn` /
    /// `get`-only API can't express a single-entry write).
    ///
    /// # Panics
    ///
    /// Panics if `i >= nrows()` or `j >= ncols()`.
    pub(crate) fn set(&mut self, i: usize, j: usize, value: F) {
        assert!(
            i < self.rows && j < self.cols,
            "DenseMatrix::set: index ({i}, {j}) out of bounds for a {}×{} matrix",
            self.rows,
            self.cols
        );
        self.data[i * self.cols + j] = value;
    }

    /// Shared view of row `i` as a contiguous `&[F]` of length `ncols()`.
    ///
    /// Row-major storage makes a row a contiguous slice; the NEWUOA model core
    /// reads interpolation-point displacements (rows of `xpt`) this way.
    ///
    /// # Panics
    ///
    /// Panics if `i >= nrows()`.
    pub(crate) fn row(&self, i: usize) -> &[F] {
        assert!(
            i < self.rows,
            "DenseMatrix::row: row {i} out of bounds for a {}×{} matrix",
            self.rows,
            self.cols
        );
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    /// Mutable row view for dense updates that check the row bounds once.
    ///
    /// # Panics
    ///
    /// Panics if `i >= nrows()`.
    pub(crate) fn row_mut(&mut self, i: usize) -> &mut [F] {
        assert!(
            i < self.rows,
            "DenseMatrix::row_mut: row {i} out of bounds for a {}×{} matrix",
            self.rows,
            self.cols
        );
        &mut self.data[i * self.cols..(i + 1) * self.cols]
    }
}

impl<F: Scalar> super::SquareMatrixFromFn<F> for DenseMatrix<F> {
    fn square_from_fn(n: usize, entry: impl FnMut(usize, usize) -> F) -> Self {
        Self::from_fn(n, n, entry)
    }

    fn square_from_fn_into(
        n: usize,
        entry: impl FnMut(usize, usize) -> F,
        out: &mut Self,
    ) {
        out.fill_from_fn(n, n, entry);
    }
}

impl<F: Scalar> MatVec<Vec<F>> for DenseMatrix<F> {
    fn matvec(&self, x: &Vec<F>) -> Vec<F> {
        assert_eq!(
            x.len(),
            self.cols,
            "matvec: x has length {} but the matrix has {} columns",
            x.len(),
            self.cols
        );
        let mut y = vec![F::zero(); self.rows];
        if self.use_interleaved_row_sums() {
            self.matvec_from_slice(x, &mut y);
        } else {
            for (i, yi) in y.iter_mut().enumerate() {
                *yi = self
                    .row(i)
                    .iter()
                    .zip(x)
                    .map(|(&entry, &weight)| entry * weight)
                    .sum();
            }
        }
        y
    }
}

impl<F: Scalar> DenseMatrix<F> {
    fn use_interleaved_row_sums(&self) -> bool {
        self.rows >= 16 && self.cols >= 16 && super::primitive_float::<F>()
    }

    fn matvec_from_slice(&self, x: &[F], out: &mut [F]) {
        let cols = self.cols;
        let mut rows = self.data.chunks_exact(4 * cols);
        let mut outputs = out.chunks_exact_mut(4);
        // Interleave independent sums across rows. Every output keeps its
        // original column order and shares the input loads with its peers.
        for (block, values) in rows.by_ref().zip(outputs.by_ref()) {
            let (a, tail) = block.split_at(cols);
            let (b, tail) = tail.split_at(cols);
            let (c, d) = tail.split_at(cols);
            let [mut sa, mut sb, mut sc, mut sd] = [-F::zero(); 4];
            for j in 0..cols {
                let weight = x[j];
                sa = sa + a[j] * weight;
                sb = sb + b[j] * weight;
                sc = sc + c[j] * weight;
                sd = sd + d[j] * weight;
            }
            values.copy_from_slice(&[sa, sb, sc, sd]);
        }
        for (row, value) in rows
            .remainder()
            .chunks_exact(cols)
            .zip(outputs.into_remainder())
        {
            *value = row
                .iter()
                .zip(x)
                .map(|(&entry, &weight)| entry * weight)
                .sum();
        }
    }

    fn accumulate_transpose_product(&self, x: &[F], out: &mut [F]) {
        if self.cols == 0 {
            return;
        }
        for (row, &weight) in self.data.chunks_exact(self.cols).zip(x) {
            for (sum, &entry) in out.iter_mut().zip(row) {
                *sum = *sum + entry * weight;
            }
        }
    }
}

impl<F: Scalar> MatTransposeVec<Vec<F>> for DenseMatrix<F> {
    fn mat_transpose_vec(&self, x: &Vec<F>) -> Vec<F> {
        assert_eq!(
            x.len(),
            self.rows,
            "mat_transpose_vec: x has length {} but the matrix has {} rows",
            x.len(),
            self.rows
        );
        let mut y = vec![F::zero(); self.cols];
        self.accumulate_transpose_product(x, &mut y);
        y
    }

    fn mat_transpose_vec_to(&self, x: &Vec<F>, out: &mut Vec<F>) {
        assert_eq!(
            x.len(),
            self.rows,
            "transpose matvec input length mismatch"
        );
        out.resize(self.cols, F::zero());
        out.fill(F::zero());
        self.accumulate_transpose_product(x, out);
    }
}

impl<F: Scalar> MatrixIdentity for DenseMatrix<F> {
    fn identity(n: usize) -> Self {
        Self::from_fn(n, n, |i, j| if i == j { F::one() } else { F::zero() })
    }
}

impl<F: Scalar> ScaleInPlace<F> for DenseMatrix<F> {
    fn scale_in_place(&mut self, scalar: F) {
        for entry in &mut self.data {
            *entry = *entry * scalar;
        }
    }
}

impl<F: Scalar> GeneralRankOneUpdate<Vec<F>, F> for DenseMatrix<F> {
    fn general_rank_one_update(&mut self, alpha: F, u: &Vec<F>, v: &Vec<F>) {
        assert_eq!(
            self.rows, self.cols,
            "general_rank_one_update: matrix must be square, got {}x{}",
            self.rows, self.cols
        );
        assert_eq!(
            self.rows,
            u.len(),
            "general_rank_one_update: matrix is {}x{} but u has length {}",
            self.rows,
            self.cols,
            u.len()
        );
        assert_eq!(
            self.cols,
            v.len(),
            "general_rank_one_update: matrix is {}x{} but v has length {}",
            self.rows,
            self.cols,
            v.len()
        );
        // self[i, j] ← self[i, j] + α · u[i] · v[j].
        for (i, &ui) in u.iter().enumerate() {
            let au = alpha * ui;
            let row = &mut self.data[i * self.cols..(i + 1) * self.cols];
            for (entry, &vj) in row.iter_mut().zip(v.iter()) {
                *entry = *entry + au * vj;
            }
        }
    }
}

impl<F: Scalar> RankOneUpdate<Vec<F>, F> for DenseMatrix<F> {
    fn rank_one_update(&mut self, alpha: F, v: &Vec<F>) {
        // The symmetric `α·v·vᵀ` case of the general `α·u·vᵀ` update.
        self.general_rank_one_update(alpha, v, v);
    }
}

impl<F: Scalar> MatrixFromDiagonal<Vec<F>> for DenseMatrix<F> {
    fn from_diagonal(diag: &Vec<F>) -> Self {
        let n = diag.len();
        Self::from_fn(n, n, |i, j| if i == j { diag[i] } else { F::zero() })
    }
}

impl<F: Scalar> MatDiagonal<Vec<F>> for DenseMatrix<F> {
    fn diagonal(&self) -> Vec<F> {
        assert_eq!(
            self.rows, self.cols,
            "diagonal: matrix must be square, got {}x{}",
            self.rows, self.cols
        );
        (0..self.rows)
            .map(|i| self.data[i * self.cols + i])
            .collect()
    }
}

impl<F: Scalar> MaxDiagonal<F> for DenseMatrix<F> {
    fn max_diagonal(&self) -> F {
        assert_eq!(
            self.rows, self.cols,
            "max_diagonal: matrix must be square, got {}x{}",
            self.rows, self.cols
        );
        (0..self.rows)
            .map(|i| self.data[i * self.cols + i])
            .fold(F::neg_infinity(), F::max)
    }
}

impl<F: Scalar> SymmetricEigen<Vec<F>> for DenseMatrix<F> {
    fn try_eigh(&self) -> Result<(Self, Vec<F>), SymmetricEigenError> {
        assert_eq!(
            self.rows, self.cols,
            "try_eigh: matrix must be square, got {}x{}",
            self.rows, self.cols
        );
        let n = self.rows;
        let (eigenvalues, eigenvectors) =
            super::dense_eig::jacobi_eigen(&self.data, n)
                .ok_or(SymmetricEigenError::Failed)?;
        // `jacobi_eigen` returns the eigenvectors row-major with column `k` the
        // eigenvector for `eigenvalues[k]`, exactly `DenseMatrix`'s layout.
        let b = Self {
            data: eigenvectors,
            rows: n,
            cols: n,
        };
        Ok((b, eigenvalues))
    }
}

impl<F: Scalar> GramMatrix for DenseMatrix<F> {
    fn gram(&self) -> Self {
        let n = self.cols;
        let mut data = vec![F::zero(); n * n];
        // Each row contributes an outer product to the lower triangle of AᵀA.
        // With zero columns there are no entries to accumulate.
        let stride = n.max(1);
        for row in self.data.chunks_exact(stride) {
            for (i, (&left, out)) in
                row.iter().zip(data.chunks_exact_mut(stride)).enumerate()
            {
                for (entry, &right) in out[..=i].iter_mut().zip(row) {
                    *entry = *entry + left * right;
                }
            }
        }
        for i in 1..n {
            for j in 0..i {
                data[j * n + i] = data[i * n + j];
            }
        }
        Self {
            data,
            rows: n,
            cols: n,
        }
    }
}

impl<F: Scalar> AddDiagonalVectorInPlace<Vec<F>> for DenseMatrix<F> {
    fn add_diagonal_vector_in_place(&mut self, diag: &Vec<F>) {
        assert_eq!(
            self.rows, self.cols,
            "add_diagonal_vector_in_place: matrix must be square, got {}x{}",
            self.rows, self.cols
        );
        assert_eq!(
            self.rows,
            diag.len(),
            "add_diagonal_vector_in_place: matrix is {}x{} but diag has length {}",
            self.rows,
            self.cols,
            diag.len()
        );
        for (i, &di) in diag.iter().enumerate() {
            let entry = &mut self.data[i * self.cols + i];
            *entry = *entry + di;
        }
    }
}

impl<F: Scalar> LinearSolveSpd<Vec<F>> for DenseMatrix<F> {
    fn solve_spd(&self, b: &Vec<F>) -> Result<Vec<F>, LinearSolveError> {
        self.clone().solve_spd_owned(b.clone())
    }

    fn solve_spd_owned(
        mut self,
        mut b: Vec<F>,
    ) -> Result<Vec<F>, LinearSolveError> {
        assert_eq!(
            self.rows, self.cols,
            "solve_spd: matrix must be square, got {}x{}",
            self.rows, self.cols
        );
        assert_eq!(
            self.rows,
            b.len(),
            "solve_spd: matrix is {}x{} but rhs has length {}",
            self.rows,
            self.cols,
            b.len()
        );
        super::dense_chol::cholesky_solve_spd_in_place(&mut self.data, &mut b)
            .ok_or(LinearSolveError::NotPositiveDefinite)?;
        Ok(b)
    }
}

impl<F: Scalar> super::FactorizePivotedQr<Vec<F>, F> for DenseMatrix<F> {
    type Factorization = super::QrFactorization<F>;
    fn factorize_pivoted_qr(
        &self,
        b: &Vec<F>,
    ) -> Result<Self::Factorization, super::QrSolveError> {
        super::dense_qr::factorize(self.rows, self.cols, self.data.clone(), b)
    }
}

impl<F: Scalar> super::MatrixShape for DenseMatrix<F> {
    fn matrix_rows(&self) -> usize {
        self.nrows()
    }
    fn matrix_cols(&self) -> usize {
        self.ncols()
    }
}
impl<F: Scalar> super::MatrixFinite for DenseMatrix<F> {
    fn matrix_is_finite(&self) -> bool {
        (0..super::MatrixShape::matrix_rows(self)).all(|i| {
            (0..super::MatrixShape::matrix_cols(self)).all(|j| {
                super::MatrixIndex::matrix_entry(self, i, j).is_finite()
            })
        })
    }
}
impl<F: Scalar> super::MatrixIndex<F> for DenseMatrix<F> {
    fn matrix_entry(&self, row: usize, col: usize) -> F {
        self.get(row, col)
    }
}

impl<F: Scalar> super::ScaleRowsInPlace<F> for DenseMatrix<F> {
    fn scale_rows_in_place(&mut self, factors: &[F]) {
        assert_eq!(self.rows, factors.len(), "row scale shape mismatch");
        for (i, &factor) in factors.iter().enumerate() {
            for j in 0..self.cols {
                self.data[i * self.cols + j] =
                    self.data[i * self.cols + j] * factor;
            }
        }
    }
}

impl<V, F> super::MatVecInto<V, F> for DenseMatrix<F>
where
    V: super::VectorLen + std::ops::Index<usize, Output = F>,
    F: super::Scalar,
{
    fn matvec_into(&self, input: &V, output: &mut [F]) {
        assert_eq!(input.vec_len(), self.cols);
        assert_eq!(output.len(), self.rows);
        // Pack the indexed input once to reuse it across the row products.
        const MAX_PACKED_COLS: usize = 512;
        if self.cols <= MAX_PACKED_COLS && self.use_interleaved_row_sums() {
            let mut buffer = [F::zero(); MAX_PACKED_COLS];
            let packed = &mut buffer[..self.cols];
            for (j, entry) in packed.iter_mut().enumerate() {
                *entry = input[j];
            }
            self.matvec_from_slice(packed, output);
            return;
        }
        for (i, value) in output.iter_mut().enumerate() {
            *value = self
                .row(i)
                .iter()
                .enumerate()
                .map(|(j, &entry)| entry * input[j])
                .sum();
        }
    }
}
impl<V, F> super::MatTransposeVecInto<V, F> for DenseMatrix<F>
where
    V: super::VectorLen + std::ops::IndexMut<usize, Output = F>,
    F: super::Scalar,
{
    fn mat_transpose_vec_into(&self, input: &[F], output: &mut V) {
        assert_eq!(input.len(), self.rows);
        assert_eq!(output.vec_len(), self.cols);
        if self.rows >= 16
            && self.data.len() >= 1024
            && super::primitive_float::<F>()
        {
            super::linalg::row_major_mat_transpose_vec(
                &self.data, self.cols, input, output,
            );
            return;
        }
        for j in 0..self.cols {
            output[j] = (0..self.rows).map(|i| self.get(i, j) * input[i]).sum();
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn in_place_square_construction_reuses_storage() {
        use crate::SquareMatrixFromFn;

        fn check<F: Scalar>() {
            let mut out = DenseMatrix::<F>::square_from_fn(2, |_, _| F::nan());
            let allocation = out.data.as_ptr();
            DenseMatrix::square_from_fn_into(
                2,
                |i, j| F::from_usize(2 * i + j).unwrap(),
                &mut out,
            );
            assert_eq!(out.data.as_ptr(), allocation);
            assert_eq!(
                out.data,
                (0..4)
                    .map(|i| F::from_usize(i).unwrap())
                    .collect::<Vec<_>>()
            );
        }

        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn in_place_construction_reuses_storage_in_both_precisions() {
        fn check<F: super::Scalar>() {
            use crate::DenseMatrixFromFn;
            let mut out = <Vec<F>>::dense_from_fn(1, 1, |_, _| F::nan());
            for (rows, cols) in [(2, 3), (3, 2), (0, 2), (4, 1)] {
                <Vec<F>>::dense_from_fn_into(
                    rows,
                    cols,
                    |_, _| F::nan(),
                    &mut out,
                );
                let allocation = out.data.as_ptr();
                for offset in [1, 2] {
                    <Vec<F>>::dense_from_fn_into(
                        rows,
                        cols,
                        |i, j| F::from_usize(i * cols + j + offset).unwrap(),
                        &mut out,
                    );
                    assert_eq!(out.data.as_ptr(), allocation);
                    assert_eq!((out.nrows(), out.ncols()), (rows, cols));
                    for i in 0..rows {
                        for j in 0..cols {
                            assert_eq!(
                                out.get(i, j),
                                F::from_usize(i * cols + j + offset).unwrap()
                            );
                        }
                    }
                }
            }
        }
        check::<f32>();
        check::<f64>();
    }

    use super::*;

    /// A non-square `2×3` matrix exercises both ops with distinct input and
    /// output lengths and a non-trivial transpose.
    ///
    /// ```text
    /// A = [1 2 3]   x = (1, 1, 1)ᵀ   ⇒ A x = (6, 15)ᵀ
    ///     [4 5 6]
    /// ```
    fn fixture() -> DenseMatrix {
        DenseMatrix::from_row_slice(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    }

    #[test]
    fn shape_and_entry_access() {
        let a = fixture();
        assert_eq!(a.nrows(), 2);
        assert_eq!(a.ncols(), 3);
        assert_eq!(a.get(0, 2), 3.0);
        assert_eq!(a.get(1, 0), 4.0);
    }

    #[test]
    fn set_writes_single_entry() {
        let mut a = fixture();
        a.set(1, 2, 60.0);
        assert_eq!(a.get(1, 2), 60.0);
        // Neighbors untouched.
        assert_eq!(a.get(1, 1), 5.0);
        assert_eq!(a.get(0, 2), 3.0);
    }

    #[test]
    #[should_panic(expected = "DenseMatrix::set")]
    fn set_rejects_out_of_bounds() {
        let mut a = fixture(); // 2×3
        a.set(2, 0, 1.0);
    }

    #[test]
    fn row_exposes_contiguous_row() {
        let a = fixture();
        assert_eq!(a.row(0), &[1.0, 2.0, 3.0]);
        assert_eq!(a.row(1), &[4.0, 5.0, 6.0]);
    }

    #[test]
    #[should_panic(expected = "DenseMatrix::row")]
    fn row_rejects_out_of_bounds() {
        let a = fixture(); // 2 rows
        let _ = a.row(2);
    }

    #[test]
    fn row_mut_updates_only_its_row() {
        let mut a = fixture();
        a.row_mut(1).copy_from_slice(&[40.0, 50.0, 60.0]);
        assert_eq!(a.row(0), &[1.0, 2.0, 3.0]);
        assert_eq!(a.row(1), &[40.0, 50.0, 60.0]);
        assert!(
            DenseMatrix::<f64>::from_row_slice(1, 0, &[])
                .row_mut(0)
                .is_empty()
        );
    }

    #[test]
    #[should_panic(expected = "DenseMatrix::row_mut")]
    fn row_mut_rejects_out_of_bounds() {
        let _ = fixture().row_mut(2);
    }

    #[test]
    fn from_fn_matches_from_row_slice() {
        let by_fn = DenseMatrix::from_fn(2, 3, |i, j| (i * 3 + j + 1) as f64);
        assert_eq!(by_fn, fixture());
    }

    #[test]
    fn matvec_computes_a_times_x() {
        let a = fixture();
        let y = a.matvec(&vec![1.0, 1.0, 1.0]);
        assert_eq!(y, vec![6.0, 15.0]);
    }

    #[test]
    fn mat_transpose_vec_computes_a_transpose_times_x() {
        let a = fixture();
        // Aᵀ v with v = (1, 1)ᵀ sums the two rows column-wise: (5, 7, 9).
        let y = a.mat_transpose_vec(&vec![1.0, 1.0]);
        assert_eq!(y, vec![5.0, 7.0, 9.0]);
    }

    /// The two ops must agree on the implicit transpose: `(A x)·v = x·(Aᵀ v)`.
    #[test]
    fn matvec_and_transpose_are_consistent() {
        let a = fixture();
        let x = vec![0.5, -1.0, 2.0];
        let v = vec![3.0, -2.0];

        let ax = a.matvec(&x);
        let atv = a.mat_transpose_vec(&v);

        let lhs: f64 = ax.iter().zip(&v).map(|(p, q)| p * q).sum();
        let rhs: f64 = x.iter().zip(&atv).map(|(p, q)| p * q).sum();
        assert!((lhs - rhs).abs() < 1e-12, "lhs={lhs}, rhs={rhs}");
    }

    #[test]
    fn dense_products_match_ordered_references() {
        use crate::{MatTransposeVecInto, MatVecInto};

        fn same<F: Scalar>(actual: F, expected: F) {
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.integer_decode(), expected.integer_decode());
            }
        }

        fn check<F: Scalar>(matrix: &DenseMatrix<F>, x: &Vec<F>, v: &Vec<F>) {
            let (rows, cols) = (matrix.nrows(), matrix.ncols());
            let ax = matrix.matvec(x);
            let mut ax_into = vec![F::nan(); rows];
            matrix.matvec_into(x, &mut ax_into);
            for i in 0..rows {
                let expected = (0..cols).map(|j| matrix.get(i, j) * x[j]).sum();
                same(ax[i], expected);
                same(ax_into[i], expected);
            }

            let atv = matrix.mat_transpose_vec(v);
            let mut atv_to = vec![F::nan(); cols];
            let mut atv_into = vec![F::nan(); cols];
            matrix.mat_transpose_vec_to(v, &mut atv_to);
            matrix.mat_transpose_vec_into(v, &mut atv_into);
            for j in 0..cols {
                let products = (0..rows).map(|i| matrix.get(i, j) * v[i]);
                let from_zero =
                    products.clone().fold(F::zero(), |sum, value| sum + value);
                same(atv[j], from_zero);
                same(atv_to[j], from_zero);
                same(atv_into[j], products.sum());
            }
        }

        fn check_precision<F: Scalar>() {
            for (rows, cols) in [
                (7, 0),
                (0, 7),
                (15, 32),
                (16, 31),
                (16, 32),
                (21, 129),
                (16, 513),
            ] {
                let value = |i, j| {
                    F::from_f64(((i * 13 + j * 7) % 17) as f64 / 8.0 - 1.0)
                        .unwrap()
                };
                let matrix = DenseMatrix::from_fn(rows, cols, value);
                let x = (0..cols).map(|j| value(1, j)).collect();
                let v = (0..rows).map(|i| value(i, 2)).collect();
                check(&matrix, &x, &v);
            }

            // Alternating large entries cancel in column order. Regrouping
            // them could overflow. Other entries exercise nonfinite products.
            let mut matrix = DenseMatrix::from_fn(32, 65, |_, _| -F::zero());
            for j in [0, 16] {
                matrix.set(0, j, F::max_value());
                matrix.set(0, j + 1, -F::max_value());
            }
            matrix.set(0, 64, F::one());
            matrix.set(1, 2, F::infinity());
            matrix.set(2, 1, F::nan());
            let mut x = vec![F::one(); 65];
            x[2] = F::zero();
            let mut v = vec![F::one(); 32];
            v[1] = F::zero();
            check(&matrix, &x, &v);
        }

        check_precision::<f32>();
        check_precision::<f64>();
    }

    #[test]
    #[should_panic(expected = "from_row_slice")]
    fn from_row_slice_rejects_wrong_length() {
        let _ = DenseMatrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0]);
    }

    #[test]
    #[should_panic(expected = "matvec")]
    fn matvec_rejects_length_mismatch() {
        let a = fixture();
        let _ = a.matvec(&vec![1.0, 1.0]); // needs length 3 (ncols)
    }

    #[test]
    #[should_panic(expected = "mat_transpose_vec")]
    fn mat_transpose_vec_rejects_length_mismatch() {
        let a = fixture();
        let _ = a.mat_transpose_vec(&vec![1.0, 1.0, 1.0]); // needs length 2 (nrows)
    }

    #[test]
    fn identity_is_square_with_unit_diagonal() {
        let id: DenseMatrix = MatrixIdentity::identity(3);
        assert_eq!(id.nrows(), 3);
        assert_eq!(id.ncols(), 3);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(id.get(i, j), if i == j { 1.0 } else { 0.0 });
            }
        }
    }

    #[test]
    fn scale_in_place_multiplies_every_entry() {
        let mut a = fixture();
        a.scale_in_place(2.0);
        // Original (1,2,3,4,5,6) doubled.
        assert_eq!(
            a,
            DenseMatrix::from_row_slice(
                2,
                3,
                &[2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
            )
        );
    }

    #[test]
    fn general_rank_one_update_symmetric_case() {
        // 2×2 identity + 1·v·vᵀ with v = (1, 2)ᵀ ⇒ [[2, 2], [2, 5]].
        let mut a: DenseMatrix = MatrixIdentity::identity(2);
        let v = vec![1.0, 2.0];
        a.general_rank_one_update(1.0, &v, &v);
        assert_eq!(a, DenseMatrix::from_row_slice(2, 2, &[2.0, 2.0, 2.0, 5.0]));
    }

    #[test]
    fn general_rank_one_update_asymmetric_case() {
        // α·u·vᵀ with α = 2, u = (1, 0)ᵀ, v = (3, 4)ᵀ touches only row 0:
        // [[6, 8], [0, 0]] added to the zero matrix.
        let mut a = DenseMatrix::from_row_slice(2, 2, &[0.0, 0.0, 0.0, 0.0]);
        a.general_rank_one_update(2.0, &vec![1.0, 0.0], &vec![3.0, 4.0]);
        assert_eq!(a, DenseMatrix::from_row_slice(2, 2, &[6.0, 8.0, 0.0, 0.0]));
    }

    #[test]
    #[should_panic(expected = "general_rank_one_update")]
    fn general_rank_one_update_rejects_non_square() {
        let mut a = fixture(); // 2×3
        a.general_rank_one_update(1.0, &vec![1.0, 1.0], &vec![1.0, 1.0, 1.0]);
    }

    #[test]
    fn gram_computes_a_transpose_a() {
        // A = [[1, 2, 3], [4, 5, 6]] ⇒ AᵀA is the 3×3 column-Gram:
        //   [[17, 22, 27], [22, 29, 36], [27, 36, 45]].
        let g = fixture().gram();
        assert_eq!(g.nrows(), 3);
        assert_eq!(g.ncols(), 3);
        assert_eq!(
            g,
            DenseMatrix::from_row_slice(
                3,
                3,
                &[17.0, 22.0, 27.0, 22.0, 29.0, 36.0, 27.0, 36.0, 45.0]
            )
        );
    }

    #[test]
    fn gram_is_symmetric_positive_semidefinite_diagonal() {
        // Diagonal entries Gⱼⱼ = ‖A·,ⱼ‖² must be the column norms-squared.
        let g = fixture().gram();
        // column 0 of A is (1, 4) ⇒ 17; column 2 is (3, 6) ⇒ 45.
        assert_eq!(g.get(0, 0), 17.0);
        assert_eq!(g.get(2, 2), 45.0);
        // Symmetry.
        assert_eq!(g.get(0, 2), g.get(2, 0));
    }

    #[test]
    fn gram_matches_column_products_in_both_precisions() {
        fn check<F: Scalar>() {
            for (rows, cols) in [(0, 0), (0, 3), (3, 0), (3, 1), (19, 17)] {
                let a = DenseMatrix::from_fn(rows, cols, |i, j| {
                    let value = ((13 * i + 7 * j) % 29) as f64 / 23.0 - 0.6;
                    F::from_f64(value).unwrap()
                });
                let gram = a.gram();
                assert_eq!((gram.nrows(), gram.ncols()), (cols, cols));
                for i in 0..cols {
                    for j in 0..cols {
                        let expected = (0..rows).fold(F::zero(), |sum, k| {
                            sum + a.get(k, i) * a.get(k, j)
                        });
                        assert_eq!(gram.get(i, j), expected);
                    }
                }
            }
        }

        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn gram_propagates_non_finite_products_to_both_triangles() {
        let a = DenseMatrix::from_row_slice(1, 2, &[0.0, f64::INFINITY]);
        let gram = a.gram();
        assert_eq!(gram.get(0, 0), 0.0);
        assert_eq!(gram.get(1, 1), f64::INFINITY);
        assert!(gram.get(0, 1).is_nan());
        assert!(gram.get(1, 0).is_nan());
    }

    #[test]
    fn add_diagonal_vector_adds_to_diagonal_only() {
        let mut a = DenseMatrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        a.add_diagonal_vector_in_place(&vec![10.0, 20.0]);
        assert_eq!(
            a,
            DenseMatrix::from_row_slice(2, 2, &[11.0, 2.0, 3.0, 24.0])
        );
    }

    #[test]
    #[should_panic(expected = "add_diagonal_vector_in_place")]
    fn add_diagonal_vector_rejects_non_square() {
        let mut a = fixture(); // 2×3
        a.add_diagonal_vector_in_place(&vec![1.0, 1.0]);
    }

    #[test]
    fn solve_spd_round_trips() {
        // [[4, 1], [1, 3]] x = (1, 2) ⇒ x = (1/11, 7/11).
        let a: DenseMatrix =
            DenseMatrix::from_row_slice(2, 2, &[4.0, 1.0, 1.0, 3.0]);
        let x = a.solve_spd(&vec![1.0, 2.0]).unwrap();
        assert!((x[0] - 1.0 / 11.0).abs() < 1e-12, "x[0] = {}", x[0]);
        assert!((x[1] - 7.0 / 11.0).abs() < 1e-12, "x[1] = {}", x[1]);
    }

    #[test]
    fn solve_spd_rejects_non_positive_definite() {
        // Indefinite matrix ⇒ NotPositiveDefinite.
        let a: DenseMatrix =
            DenseMatrix::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 1.0]);
        assert_eq!(
            a.solve_spd(&vec![1.0, 1.0]),
            Err(LinearSolveError::NotPositiveDefinite)
        );
    }

    /// The damped normal-equations path LM exercises: `gram()`, then
    /// `add_diagonal_vector_in_place`, then `solve_spd`, end to end.
    #[test]
    fn gram_damp_solve_pipeline() {
        // A 3×2 Jacobian with rank 2 ⇒ AᵀA is 2×2 SPD.
        let j: DenseMatrix =
            DenseMatrix::from_row_slice(3, 2, &[1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        let mut g = j.gram(); // [[2, 1], [1, 2]]
        assert_eq!(g, DenseMatrix::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]));
        g.add_diagonal_vector_in_place(&vec![1.0, 1.0]); // [[3, 1], [1, 3]]
        let x = g.solve_spd(&vec![1.0, 0.0]).unwrap();
        // [[3, 1], [1, 3]] x = (1, 0) ⇒ x = (3/8, -1/8).
        assert!((x[0] - 3.0 / 8.0).abs() < 1e-12, "x[0] = {}", x[0]);
        assert!((x[1] + 1.0 / 8.0).abs() < 1e-12, "x[1] = {}", x[1]);
    }
}
