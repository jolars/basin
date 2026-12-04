use super::{Scalar, dense_svd::DenseSvd};

type GesddFn<F> = unsafe fn(
    u8,
    i32,
    i32,
    &mut [F],
    i32,
    &mut [F],
    &mut [F],
    i32,
    &mut [F],
    i32,
    &mut [F],
    i32,
    &mut [i32],
    &mut i32,
);

pub(super) trait Gesdd: Scalar {
    const GESDD: GesddFn<Self>;
}

impl Gesdd for f32 {
    const GESDD: GesddFn<Self> = lapack::sgesdd;
}

impl Gesdd for f64 {
    const GESDD: GesddFn<Self> = lapack::dgesdd;
}

pub(super) fn factor<F: Gesdd>(
    rows: usize,
    cols: usize,
    matrix: &[F],
) -> Option<DenseSvd<F>> {
    if cols == 0 || rows < cols || matrix.len() != rows.checked_mul(cols)? {
        return None;
    }

    // Keep packed offsets and the quadratic work size in the LP64 range.
    let square_len = cols.checked_mul(cols)?;
    let min_work = square_len
        .checked_mul(4)?
        .checked_add(cols.checked_mul(7)?)?;
    i32::try_from(matrix.len().checked_add(min_work)?).ok()?;
    let m = i32::try_from(rows).ok()?;
    let n = i32::try_from(cols).ok()?;

    let mut a = Vec::with_capacity(matrix.len());
    for j in 0..cols {
        a.extend(matrix.chunks_exact(cols).map(|row| row[j]));
    }
    let mut singular = vec![F::zero(); cols];
    let mut left = vec![F::zero(); matrix.len()];
    let mut right = vec![F::zero(); square_len];
    let mut iwork = vec![0; 8 * cols];
    let mut info = 0;
    let mut run = |work: &mut [F], lwork| {
        // SAFETY: For job S on a tall matrix, A and U are m-by-n with
        // leading dimension m, Vᵀ is n-by-n with leading dimension n, and
        // S and IWORK have n and 8*n entries. WORK has one entry for the
        // workspace query or lwork entries for the factorization.
        unsafe {
            F::GESDD(
                b'S',
                m,
                n,
                &mut a,
                m,
                &mut singular,
                &mut left,
                m,
                &mut right,
                n,
                work,
                lwork,
                &mut iwork,
                &mut info,
            );
        }
        (info == 0).then_some(())
    };

    let mut query = [F::zero()];
    run(&mut query, -1)?;
    let lwork = query[0].to_f64()?.ceil();
    if !(1.0..=f64::from(i32::MAX)).contains(&lwork) {
        return None;
    }
    let lwork = lwork as i32;
    let mut work = vec![F::zero(); lwork as usize];
    run(&mut work, lwork)?;

    // Reuse the overwritten input for row-major U. Column-major Vᵀ
    // already has the layout of row-major V.
    for (i, row) in a.chunks_exact_mut(cols).enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = left[j * rows + i];
        }
    }
    DenseSvd::from_factors(rows, singular, a, right)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_trust_step<F: Gesdd>(rows: usize, cols: usize) {
        let half = F::from_f64(0.5).unwrap();
        let one = F::one();
        for deficient in [false, true] {
            let expected: Vec<F> = (0..cols)
                .map(|j| {
                    if deficient {
                        // The minimum-norm pair is parallel to [1, 0.5].
                        let scale = F::from_usize(j / 2 + 1).unwrap()
                            / F::from_usize(cols).unwrap();
                        if j % 2 == 0 { scale } else { half * scale }
                    } else {
                        F::from_usize(j + 1).unwrap()
                            / F::from_usize(cols).unwrap()
                    }
                })
                .collect();
            let mut matrix = vec![F::zero(); rows * cols];
            for (i, row) in matrix.chunks_exact_mut(cols).enumerate() {
                if deficient {
                    let j = 2 * (i % (cols / 2));
                    row[j] = one;
                    row[j + 1] = half;
                } else {
                    row[i % cols] = one;
                    row[(i + 1) % cols] = half;
                }
            }
            let rhs: Vec<F> = matrix
                .chunks_exact(cols)
                .map(|row| {
                    row.iter().zip(&expected).map(|(&a, &x)| a * -x).sum()
                })
                .collect();
            let svd = factor(rows, cols, &matrix).expect("LAPACK thin SVD");
            let step = svd
                .trust_step(&rhs, F::from_f64(10.0).unwrap(), None, 50)
                .expect("minimum-norm step");
            let tolerance = F::from_f64(64.0).unwrap() * F::epsilon();
            for (&value, expected) in step.iter().zip(expected) {
                assert!((value - expected).abs() <= tolerance, "{step:?}");
            }
        }
    }

    #[test]
    fn thin_svd_recovers_full_rank_and_minimum_norm_steps() {
        for (rows, cols) in [(32, 16), (48, 8), (160, 32)] {
            check_trust_step::<f32>(rows, cols);
            check_trust_step::<f64>(rows, cols);
        }
    }
}
