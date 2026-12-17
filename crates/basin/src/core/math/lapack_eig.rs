use core::any::Any;

use super::Scalar;

type Eigen<F> = fn(usize, &mut [F]) -> Option<Vec<F>>;
type Syev<F> =
    unsafe fn(u8, u8, i32, &mut [F], i32, &mut [F], &mut [F], i32, &mut i32);

trait SymmetricEigen: Scalar {
    const SYEV: Syev<Self>;
}

impl SymmetricEigen for f32 {
    const SYEV: Syev<Self> = lapack::ssyev;
}

impl SymmetricEigen for f64 {
    const SYEV: Syev<Self> = lapack::dsyev;
}

pub(super) fn kernel<F: Scalar>() -> Option<Eigen<F>> {
    let single: Eigen<f32> = factor::<f32>;
    let double: Eigen<f64> = factor::<f64>;
    let kernels: [&dyn Any; 2] = [&single, &double];
    kernels
        .into_iter()
        .find_map(|kernel| kernel.downcast_ref::<Eigen<F>>().copied())
}

/// Read the lower triangle in row-major storage and replace the entire input
/// with the column-major eigenvector matrix.
fn factor<F: SymmetricEigen>(order: usize, a: &mut [F]) -> Option<Vec<F>> {
    if order == 0 || order.checked_mul(order) != Some(a.len()) {
        return None;
    }
    // Keep packed offsets in the LP64 range.
    i32::try_from(a.len()).ok()?;
    let n = i32::try_from(order).ok()?;
    if !a
        .chunks_exact(order)
        .enumerate()
        .all(|(i, row)| row[..=i].iter().all(|entry| entry.is_finite()))
    {
        return None;
    }

    let mut eigenvalues = vec![F::zero(); order];
    let mut info = 0;
    let mut run = |work: &mut [F], lwork| {
        // SAFETY: A is packed with n*n entries and a leading dimension of n.
        // W has n entries. WORK has one entry for the query or lwork entries
        // for the factorization. The three buffers do not overlap.
        // LAPACK sees the transpose, so U selects the input's lower triangle.
        unsafe {
            F::SYEV(
                b'V',
                b'U',
                n,
                a,
                n,
                &mut eigenvalues,
                work,
                lwork,
                &mut info,
            );
        }
        (info == 0).then_some(())
    };

    let mut query = [F::zero()];
    run(&mut query, -1)?;
    let lwork = query[0].to_f64()?.ceil();
    if !(f64::from(3 * n - 1)..=f64::from(i32::MAX)).contains(&lwork) {
        return None;
    }
    let lwork = lwork as i32;
    let mut work = vec![F::zero(); lwork as usize];
    run(&mut work, lwork)?;
    (eigenvalues
        .iter()
        .chain(a.iter())
        .all(|value| value.is_finite()))
    .then_some(eigenvalues)
}
