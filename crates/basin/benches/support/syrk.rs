//! Benchmark-only LP64 BLAS Gram matrix adapter.

use basin::{GramMatrix, MatTransposeVec, MatVec};
use nalgebra::DMatrix;
use ndarray::Array2;

unsafe extern "C" {
    fn cblas_dsyrk(
        layout: i32,
        triangle: i32,
        transpose: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
}

fn gram(values: &[f64], rows: usize, cols: usize, row_major: bool) -> Vec<f64> {
    let mut gram = vec![0.0; cols.checked_mul(cols).unwrap()];
    if rows == 0 || cols == 0 {
        return gram;
    }
    assert_eq!(values.len(), rows.checked_mul(cols).unwrap());
    let n = i32::try_from(cols).unwrap();
    let k = i32::try_from(rows).unwrap();
    const ROW_MAJOR: i32 = 101;
    const COLUMN_MAJOR: i32 = 102;
    const UPPER: i32 = 121;
    const LOWER: i32 = 122;
    const TRANSPOSE: i32 = 112;
    // Both choices write the same triangle in the flat buffer.
    let (layout, triangle, lda) = if row_major {
        (ROW_MAJOR, UPPER, n)
    } else {
        (COLUMN_MAJOR, LOWER, k)
    };
    // SAFETY: The input and output are disjoint, initialized, and contiguous
    // in the declared order. The dimensions and leading strides match them.
    unsafe {
        cblas_dsyrk(
            layout,
            triangle,
            TRANSPOSE,
            n,
            k,
            1.0,
            values.as_ptr(),
            lda,
            0.0,
            gram.as_mut_ptr(),
            n,
        );
    }
    for i in 0..cols {
        for j in i + 1..cols {
            gram[j * cols + i] = gram[i * cols + j];
        }
    }
    gram
}

#[derive(Clone)]
pub(crate) struct Syrk<M>(pub(crate) M);

impl GramMatrix<DMatrix<f64>> for Syrk<DMatrix<f64>> {
    fn gram(&self) -> DMatrix<f64> {
        let n = self.0.ncols();
        let data = gram(self.0.as_slice(), self.0.nrows(), n, false);
        DMatrix::from_vec(n, n, data)
    }
}

impl GramMatrix<Array2<f64>> for Syrk<Array2<f64>> {
    fn gram(&self) -> Array2<f64> {
        let (m, n) = self.0.dim();
        let data =
            gram(self.0.as_slice().expect("row-major fixture"), m, n, true);
        Array2::from_shape_vec((n, n), data).unwrap()
    }
}

impl<V, M: MatVec<V>> MatVec<V> for Syrk<M> {
    fn matvec(&self, x: &V) -> V {
        self.0.matvec(x)
    }
}

impl<V, M: MatTransposeVec<V>> MatTransposeVec<V> for Syrk<M> {
    fn mat_transpose_vec(&self, x: &V) -> V {
        self.0.mat_transpose_vec(x)
    }

    fn mat_transpose_vec_to(&self, x: &V, out: &mut V) {
        self.0.mat_transpose_vec_to(x, out);
    }
}
