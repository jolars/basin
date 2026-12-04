//! Round-robin one-sided Jacobi sweeps. See Brent and Luk (1985),
//! <https://doi.org/10.1137/0906007>.

use std::any::Any;

use rayon::prelude::*;

use super::{
    JACOBI_SWEEP_LIMIT, JacobiSweeps, Scalar, jacobi_rotation, rotate_columns,
    sum_of_squares_norm,
};

pub(super) fn kernel<F: Scalar>(
    rows: usize,
    cols: usize,
) -> Option<JacobiSweeps<F>> {
    // Measure the factored matrix's size after any QR compression. Small
    // rounds spend too much time synchronizing the worker pool.
    if cols < 64 || rows.saturating_mul(cols) < 32_768 {
        return None;
    }
    // Scalar need not be Send or Sync. Dispatch the built-in scalar types to
    // Rayon without adding bounds to callers of the serial kernel.
    let f32_sweeps: JacobiSweeps<f32> = sweeps;
    let f64_sweeps: JacobiSweeps<f64> = sweeps;
    let kernels: [&dyn Any; 2] = [&f32_sweeps, &f64_sweeps];
    let kernel = kernels
        .into_iter()
        .find_map(|kernel| kernel.downcast_ref::<JacobiSweeps<F>>().copied())?;
    (rayon::current_num_threads() > 1).then_some(kernel)
}

struct Column<'a, F> {
    values: &'a mut [F],
    right: &'a mut [F],
    norm: &'a mut F,
}

fn sweeps<F: Scalar + Send + Sync>(
    values: &mut [F],
    right: &mut [F],
    norms: &mut [F],
    tol: F,
) -> bool {
    let cols = norms.len();
    let rows = values.len() / cols;
    let mut columns: Vec<_> = values
        .chunks_exact_mut(rows)
        .zip(right.chunks_exact_mut(cols))
        .zip(norms)
        .map(|((values, right), norm)| Column {
            values,
            right,
            norm,
        })
        .collect();
    let bye = cols % 2;
    let first_moving = 1 - bye;
    // Enter the active pool once for the whole factorization.
    rayon::scope(|_| {
        // Count entries in one column of each pair. A minimum per task
        // limits scheduling overhead when the pool has many workers.
        let grain = (cols / 2 / rayon::current_num_threads())
            .max(2048_usize.div_ceil(rows));
        for _ in 0..JACOBI_SWEEP_LIMIT {
            let mut changed = false;
            for _ in first_moving..cols {
                let (left, right) = columns.split_at_mut(cols.div_ceil(2));
                changed |= left[bye..]
                    .par_iter_mut()
                    .zip(right.par_iter_mut().rev())
                    .with_min_len(grain)
                    .map(|(p, q)| {
                        let Some((c, s)) = jacobi_rotation(
                            p.values, q.values, *p.norm, *q.norm, tol, false,
                        ) else {
                            return false;
                        };
                        rotate_columns(p.values, q.values, c, s);
                        *p.norm = sum_of_squares_norm(p.values.iter().copied());
                        *q.norm = sum_of_squares_norm(q.values.iter().copied());
                        rotate_columns(p.right, q.right, c, s);
                        true
                    })
                    .reduce(|| false, |a, b| a | b);
                // Move the column references only. With an even number of
                // columns the first stays fixed. With an odd number the first
                // sits out this round and all references rotate.
                columns[first_moving..].rotate_left(1);
            }
            if !changed {
                return true;
            }
        }
        false
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::math::dense_svd::pack_columns;

    #[test]
    fn kernel_requires_a_large_matrix_and_multiple_workers() {
        for workers in [1, 4] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    assert!(kernel::<f64>(1024, 32).is_none());
                    assert!(kernel::<f64>(64, 64).is_none());
                    assert_eq!(kernel::<f32>(256, 128).is_some(), workers > 1);
                    assert_eq!(kernel::<f64>(256, 128).is_some(), workers > 1);
                });
        }
    }

    #[test]
    fn even_and_odd_sweeps_preserve_the_factorization() {
        fn check<F: Scalar + Send + Sync>(cols: usize) {
            let rows = 768;
            let scalar = |x| F::from_f64(x).unwrap();
            let a: Vec<_> = (0..rows * cols)
                .map(|k| {
                    let (i, j) = (k / cols, (k % cols).saturating_sub(1));
                    // The first two columns share a diagonal pivot. The
                    // other columns are independent with off-diagonal coupling.
                    scalar(
                        f64::from(i == j) + ((i + j * 13) % 17) as f64 / 64.0,
                    )
                })
                .collect();
            let mut columns = pack_columns(&a, cols);
            let mut norms: Vec<_> = columns
                .chunks_exact(rows)
                .map(|column| sum_of_squares_norm(column.iter().copied()))
                .collect();
            let mut right = vec![F::zero(); cols * cols];
            for j in 0..cols {
                right[j * cols + j] = F::one();
            }
            let tol = F::epsilon() * scalar(rows as f64).sqrt();
            assert!(sweeps(&mut columns, &mut right, &mut norms, tol));
            let cutoff = scalar(rows as f64) * F::epsilon();
            assert_eq!(norms.iter().filter(|&&s| s <= cutoff).count(), 1);
            for (j, column) in columns.chunks_exact(rows).enumerate() {
                let v = &right[j * cols..][..cols];
                for (row, &entry) in a.chunks_exact(cols).zip(column) {
                    let expected: F =
                        row.iter().zip(v).map(|(&x, &v)| x * v).sum();
                    assert!(
                        (entry - expected).abs() <= scalar(64.0) * F::epsilon()
                    );
                }
                for (k, other) in columns.chunks_exact(rows).enumerate().take(j)
                {
                    if norms[j] > cutoff && norms[k] > cutoff {
                        let corr: F = column
                            .iter()
                            .zip(other)
                            .map(|(&x, &y)| (x / norms[j]) * (y / norms[k]))
                            .sum();
                        assert!(corr.abs() <= scalar(2.0) * tol);
                    }
                }
            }
        }

        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                for cols in [12, 13] {
                    check::<f32>(cols);
                    check::<f64>(cols);
                }
            });
    }
}
