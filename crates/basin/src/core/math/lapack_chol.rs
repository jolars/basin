use core::any::Any;

use super::{LinearSolveError, Scalar};

pub(super) type Solve<F> =
    fn(u8, &mut [F], &mut [F]) -> Option<Result<(), LinearSolveError>>;

type Potrf<F> = unsafe fn(u8, i32, &mut [F], i32, &mut i32);
type Potrs<F> = unsafe fn(u8, i32, i32, &[F], i32, &mut [F], i32, &mut i32);

trait Cholesky: Scalar {
    const POTRF: Potrf<Self>;
    const POTRS: Potrs<Self>;
}

impl Cholesky for f32 {
    const POTRF: Potrf<Self> = lapack::spotrf;
    const POTRS: Potrs<Self> = lapack::spotrs;
}

impl Cholesky for f64 {
    const POTRF: Potrf<Self> = lapack::dpotrf;
    const POTRS: Potrs<Self> = lapack::dpotrs;
}

pub(super) fn kernel<F: Scalar>() -> Option<Solve<F>> {
    let single: Solve<f32> = solve::<f32>;
    let double: Solve<f64> = solve::<f64>;
    let kernels: [&dyn Any; 2] = [&single, &double];
    kernels
        .into_iter()
        .find_map(|kernel| kernel.downcast_ref::<Solve<F>>().copied())
}

/// Solve with a packed column-major factor and one RHS. `None` requests the
/// Rust solver for non-finite arithmetic or an unusable LAPACK buffer.
fn solve<F: Cholesky>(
    triangle: u8,
    a: &mut [F],
    x: &mut [F],
) -> Option<Result<(), LinearSolveError>> {
    let order = x.len();
    if order == 0
        || order.checked_mul(order) != Some(a.len())
        || i32::try_from(a.len()).is_err()
    {
        return None;
    }
    let n = order as i32;

    let finite = a.chunks_exact(order).enumerate().all(|(j, column)| {
        let entries = if triangle == b'U' {
            &column[..=j]
        } else {
            &column[j..]
        };
        entries.iter().all(|value| value.is_finite())
    });
    if !finite || !x.iter().all(|value| value.is_finite()) {
        return None;
    }

    let mut info = 0;
    // SAFETY: A is a packed n-by-n matrix and X is one column of length n.
    // Their leading dimensions are n and their storage does not overlap.
    unsafe { F::POTRF(triangle, n, a, n, &mut info) };
    if info != 0 {
        let pivot = usize::try_from(info.checked_sub(1)?).ok()?;
        return a
            .get(pivot.checked_mul(order + 1)?)?
            .is_finite()
            .then_some(Err(LinearSolveError::NotPositiveDefinite));
    }
    // SAFETY: The same packed buffers now hold a Cholesky factor and the RHS.
    unsafe { F::POTRS(triangle, n, 1, a, n, x, n, &mut info) };
    (info == 0 && x.iter().all(|value| value.is_finite())).then_some(Ok(()))
}
