//! Householder reduction for tall, full-rank least-squares models.

use std::any::TypeId;

use crate::core::math::primitive_float;

use super::{DenseSvd, Scalar, pack_columns, sum_of_squares_norm};

pub(super) fn should_compress<F: Scalar>(rows: usize, cols: usize) -> bool {
    let aspect = rows / cols;
    // Narrow, very tall models also benefit from short Jacobi sweeps. Use
    // the higher cutoff in single precision to preserve narrow-fit rounding.
    (cols >= 12 && aspect >= 4)
        || (cols >= 2
            && aspect >= 8
            && TypeId::of::<F>() == TypeId::of::<f64>())
}

fn apply_reflector<F: Scalar>(column: &mut [F], tail: &[F], tau: F) {
    let (first, rest) = column.split_first().unwrap();
    let dot = tail
        .iter()
        .zip(rest)
        .fold(*first, |sum, (&v, &x)| sum + v * x);
    update_reflector(column, tail, dot * tau);
}

#[inline]
fn update_reflector<F: Scalar>(column: &mut [F], tail: &[F], dot: F) {
    if dot == F::zero() {
        return;
    }
    let (first, rest) = column.split_first_mut().unwrap();
    *first = *first - dot;
    for (x, &v) in rest.iter_mut().zip(tail) {
        *x = *x - v * dot;
    }
}

fn apply_reflector_block<F: Scalar>(
    block: &mut [F],
    rows: usize,
    k: usize,
    tail: &[F],
    tau: F,
) {
    let (a, block) = block.split_at_mut(rows);
    let (b, block) = block.split_at_mut(rows);
    let (c, d) = block.split_at_mut(rows);
    let (a, b, c, d) = (&mut a[k..], &mut b[k..], &mut c[k..], &mut d[k..]);

    // Interleave independent dots while keeping the original addition order
    // within each column.
    let (mut dot_a, mut dot_b, mut dot_c, mut dot_d) = (a[0], b[0], c[0], d[0]);
    for ((((&v, &x), &y), &z), &w) in tail
        .iter()
        .zip(&a[1..])
        .zip(&b[1..])
        .zip(&c[1..])
        .zip(&d[1..])
    {
        dot_a = dot_a + v * x;
        dot_b = dot_b + v * y;
        dot_c = dot_c + v * z;
        dot_d = dot_d + v * w;
    }
    update_reflector(a, tail, dot_a * tau);
    update_reflector(b, tail, dot_b * tau);
    update_reflector(c, tail, dot_c * tau);
    update_reflector(d, tail, dot_d * tau);
}

pub(super) fn factor<F: Scalar>(
    a: &[F],
    cols: usize,
    rhs: &[F],
    scale: F,
    rank_guard: F,
    parallel: bool,
) -> Option<(DenseSvd<F>, Vec<F>)> {
    let rows = rhs.len();
    let mut columns = pack_columns(a, cols);
    let mut rhs = rhs.to_vec();
    // The globally scaled input has a unit entry. Its largest singular
    // value is at least one and at least as large as any diagonal of R.
    let mut largest_diagonal = F::one();
    let mut smallest_diagonal = F::infinity();
    for k in 0..cols {
        let (column, trailing) = columns[k * rows..].split_at_mut(rows);
        let length = sum_of_squares_norm(column[k..].iter().copied());
        if !length.is_finite() {
            return None;
        }
        largest_diagonal = largest_diagonal.max(length);
        smallest_diagonal = smallest_diagonal.min(length);
        // The smallest singular value is at most any absolute diagonal
        // of a triangular matrix (consider the diagonal of its inverse).
        if smallest_diagonal <= rank_guard * largest_diagonal {
            return None;
        }

        let (first, tail) = column[k..].split_first_mut().unwrap();
        let diagonal = -length.copysign(*first);
        let leading = *first - diagonal;
        let tau = -leading / diagonal;
        *first = diagonal;
        for value in tail.iter_mut() {
            *value = *value / leading;
        }
        let trailing = if primitive_float::<F>() && tail.len() >= 32 {
            let mut blocks = trailing.chunks_exact_mut(4 * rows);
            for block in blocks.by_ref() {
                apply_reflector_block(block, rows, k, tail, tau);
            }
            blocks.into_remainder()
        } else {
            trailing
        };
        for column in trailing.chunks_exact_mut(rows) {
            apply_reflector(&mut column[k..], tail, tau);
        }
        apply_reflector(&mut rhs[k..], tail, tau);
    }
    let mut r = vec![F::zero(); cols * cols];
    for (j, column) in columns.chunks_exact(rows).enumerate() {
        for i in 0..=j {
            r[i * cols + j] = column[i];
        }
    }
    if r.iter().chain(&rhs).any(|x| !x.is_finite()) {
        return None;
    }
    // Keep the Jacobi tolerance of the original augmented model.
    let svd = DenseSvd::jacobi(cols, cols, r, rows, parallel)?;
    let largest = svd.singular.iter().copied().fold(F::zero(), F::max);
    if svd.singular.iter().any(|&s| s <= rank_guard * largest) {
        return None;
    }
    rhs.truncate(cols);
    Some((svd.rescale(scale)?, rhs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::math::dense_svd::{
        TrustRegionSubproblem, default_rank_cutoff, norm, tests,
    };

    fn tall_matrix<F: Scalar>(rows: usize, cols: usize, scale: F) -> Vec<F> {
        (0..rows * cols)
            .map(|k| {
                let (i, j) = (k / cols, k % cols);
                let entry = ((i * 37 + j * 19 + 7) as f64 * 0.731).sin()
                    + if i == j { 4.0 } else { 0.0 };
                scale * F::from_f64(entry).unwrap()
            })
            .collect()
    }

    #[test]
    fn reflector_block_preserves_each_columns_addition_order() {
        fn check<F: Scalar>() {
            let k = 3;
            let one = F::one();
            let large = F::from_f64(4.0).unwrap() / F::epsilon();
            let tau = F::from_f64(1.25).unwrap();
            for len in [32, 63, 128] {
                let rows = k + 1 + len;
                let tail = vec![one; len];
                let mut block = tall_matrix(rows, 4, one);
                block[k..rows].fill(F::zero());
                block[k..k + 5].copy_from_slice(&[
                    one,
                    large,
                    one,
                    -large,
                    F::from_f64(0.125).unwrap(),
                ]);
                block[rows + k..2 * rows].fill(-F::zero());

                let mut expected = block.clone();
                for column in expected.chunks_exact_mut(rows) {
                    apply_reflector(&mut column[k..], &tail, tau);
                }
                apply_reflector_block(&mut block, rows, k, &tail, tau);
                for (actual, expected) in block.into_iter().zip(expected) {
                    assert_eq!(
                        actual.to_f64().unwrap().to_bits(),
                        expected.to_f64().unwrap().to_bits()
                    );
                }
            }
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn compression_requires_enough_columns_and_rows() {
        assert!(!should_compress::<f64>(256, 1));
        assert!(!should_compress::<f64>(23, 3));
        assert!(should_compress::<f64>(24, 3));
        assert!(!should_compress::<f32>(256, 3));
        assert!(!should_compress::<f32>(47, 12));
        assert!(should_compress::<f32>(48, 12));
    }

    #[test]
    fn compressed_steps_match_direct_svd_across_scales() {
        fn check<F: Scalar>(rows: usize, cols: usize) {
            for scale in [
                F::min_positive_value().sqrt(),
                F::one(),
                F::max_value().sqrt(),
            ] {
                let a = tall_matrix(rows, cols, scale);
                let rhs: Vec<_> = (0..rows)
                    .map(|i| {
                        scale * F::from_f64((i as f64 * 0.17).cos()).unwrap()
                    })
                    .collect();
                let direct = tests::factor(rows, cols, a.clone()).unwrap();
                let compressed = TrustRegionSubproblem::factor(
                    a,
                    cols,
                    rhs.clone(),
                    None,
                    None,
                    false,
                )
                .unwrap();
                assert_eq!(compressed.svd.rows, cols);
                assert_eq!(compressed.rank_cutoff, default_rank_cutoff(rows));
                for radius in [0.1, 100.0] {
                    let radius = F::from_f64(radius).unwrap();
                    let expected =
                        direct.trust_step(&rhs, radius, None, 50).unwrap();
                    let step = compressed.trust_step(radius, 50).unwrap();
                    let error = expected
                        .iter()
                        .zip(&step)
                        .fold(F::zero(), |s, (&x, &y)| s.hypot(x - y));
                    let tolerance = F::from_f64(512.0).unwrap() * F::epsilon();
                    assert!(error <= tolerance * norm(&expected), "{error:?}");
                }
            }
        }
        check::<f32>(160, 12);
        check::<f64>(160, 12);
        check::<f64>(80, 3);
    }

    #[test]
    fn rank_loss_retries_the_original_model_in_both_precisions() {
        fn check<F: Scalar>() {
            let (rows, cols) = (128, 12);
            let unit = F::one();
            let mut duplicate = tall_matrix(rows, cols, unit);
            for row in duplicate.chunks_exact_mut(cols) {
                row[cols - 1] = row[cols - 2];
            }
            // All diagonals clear the early rank guard. The singular values
            // of this triangular matrix still trigger the fallback.
            let mut triangular = vec![F::zero(); rows * cols];
            for j in 0..cols {
                triangular[j * cols + j] = F::from_f64(0.1).unwrap();
                if j + 1 < cols {
                    triangular[j * cols + j + 1] = unit;
                }
            }
            let rhs: Vec<_> = (0..rows)
                .map(|i| F::from_f64((i as f64).cos()).unwrap())
                .collect();
            for a in [duplicate, triangular] {
                let direct = tests::factor(rows, cols, a.clone()).unwrap();
                let fallback = TrustRegionSubproblem::factor(
                    a,
                    cols,
                    rhs.clone(),
                    None,
                    None,
                    false,
                )
                .unwrap();
                assert_eq!(fallback.rhs, rhs);
                assert_eq!(fallback.svd.singular, direct.singular);
                assert_eq!(fallback.svd.u, direct.u);
                assert_eq!(fallback.svd.v, direct.v);
            }
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn backend_factorization_has_priority_on_tall_models() {
        fn native(
            rows: usize,
            cols: usize,
            a: &[f64],
        ) -> Option<DenseSvd<f64>> {
            DenseSvd::jacobi(rows, cols, a.to_vec(), rows, false)
        }

        let (rows, cols) = (160, 12);
        let a = tall_matrix(rows, cols, 1.0_f64);
        let rhs = vec![1.0; rows];
        let backend = TrustRegionSubproblem::factor(
            a.clone(),
            cols,
            rhs.clone(),
            Some(native),
            None,
            false,
        )
        .unwrap();
        assert_eq!(backend.svd.rows, rows);
        assert_eq!(backend.rhs, rhs);
        let portable = TrustRegionSubproblem::factor(
            a,
            cols,
            rhs,
            Some(|_, _, _| None),
            None,
            false,
        )
        .unwrap();
        assert_eq!(portable.svd.rows, cols);
    }

    #[test]
    fn compression_honors_an_explicit_rank_cutoff() {
        let (rows, cols) = (120, 12);
        let mut a = vec![0.0_f64; rows * cols];
        for i in 0..cols {
            a[i * cols + i] = if i == 0 { 0.25 } else { 1.0 };
        }
        let rhs = vec![1.0; rows];
        let compressed = TrustRegionSubproblem::factor(
            a.clone(),
            cols,
            rhs.clone(),
            None,
            Some(0.2),
            false,
        )
        .unwrap();
        assert_eq!(compressed.svd.rows, cols);
        assert_eq!(compressed.rank_cutoff, 0.2);
        let fallback =
            TrustRegionSubproblem::factor(a, cols, rhs, None, Some(0.3), false)
                .unwrap();
        assert_eq!(fallback.svd.rows, rows);
        assert_eq!(fallback.trust_step(100.0, 50).unwrap()[0], 0.0);
    }
}
