//! Thin SVD for dense least-squares models, with a portable Jacobi kernel.
//!
//! The Jacobi kernel orthogonalizes columns directly to preserve conditioning.
//! See Drmač, "Implementation of Jacobi rotations for accurate singular value
//! computation in floating point arithmetic", SIAM J. Sci. Comput. 18 (1997),
//! 1200–1222, <https://doi.org/10.1137/S1064827594265095>, and LAPACK's DGESVJ.
//! This is a cyclic implementation, not DGESVJ's pivoted/blocked algorithm.

use super::{Scalar, norm_l2};

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
mod parallel;
mod qr;

const JACOBI_SWEEP_LIMIT: usize = 100;
type JacobiSweeps<F> = fn(&mut [F], &mut [F], &mut [F], F) -> bool;

pub(crate) fn norm<F: Scalar>(values: &[F]) -> F {
    values.iter().fold(F::zero(), |s, &x| s.hypot(x))
}

// Backends receive a finite, globally scaled matrix in row-major order.
pub type ThinSvdKernel<F> = fn(usize, usize, &[F]) -> Option<DenseSvd<F>>;

fn pack_columns<F: Scalar>(a: &[F], cols: usize) -> Vec<F> {
    let mut columns = Vec::with_capacity(a.len());
    for j in 0..cols {
        columns.extend(a.chunks_exact(cols).map(|row| row[j]));
    }
    columns
}

fn scaled_column_norm<F: Scalar>(column: &[F]) -> F {
    // The matrix is globally scaled. Fall back to a safe norm when squaring
    // the entries could cause undue underflow or the sum overflowed.
    let squared: F = column.iter().map(|&x| x * x).sum();
    if squared >= F::min_positive_value() / F::epsilon() && squared.is_finite()
    {
        squared.sqrt()
    } else {
        norm_l2(column.iter().copied())
    }
}

fn scale_matrix<F: Scalar>(a: &mut [F]) -> Option<F> {
    if a.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let scale = a.iter().fold(F::zero(), |s, x| s.max(x.abs()));
    if scale > F::zero() {
        for x in a {
            *x = *x / scale;
        }
    }
    Some(scale)
}

fn default_rank_cutoff<F: Scalar>(rows: usize) -> F {
    F::epsilon() * F::from_usize(rows).unwrap()
}

fn column_pair<F>(
    columns: &mut [F],
    rows: usize,
    p: usize,
    q: usize,
) -> (&mut [F], &mut [F]) {
    let (left, right) = columns.split_at_mut(q * rows);
    (&mut left[p * rows..][..rows], &mut right[..rows])
}

fn rotate_columns<F: Scalar>(p: &mut [F], q: &mut [F], c: F, s: F) {
    for (x, y) in p.iter_mut().zip(q) {
        let (old_x, old_y) = (*x, *y);
        *x = c * old_x - s * old_y;
        *y = s * old_x + c * old_y;
    }
}

fn jacobi_rotation<F: Scalar>(
    p: &[F],
    q: &[F],
    pn: F,
    qn: F,
    tol: F,
    small_model: bool,
) -> Option<(F, F)> {
    if pn == F::zero() || qn == F::zero() {
        return None;
    }
    let entries = p.iter().zip(q);
    let corr: F = if !small_model
        && pn >= F::min_positive_value()
        && qn >= F::min_positive_value()
    {
        let p_inv = F::one() / pn;
        let q_inv = F::one() / qn;
        entries.map(|(&x, &y)| (x * p_inv) * (y * q_inv)).sum()
    } else {
        // A subnormal norm may have an infinite reciprocal.
        entries.map(|(&x, &y)| (x / pn) * (y / qn)).sum()
    };
    if corr.abs() <= tol {
        return None;
    }
    // Normalize before computing the rotation to avoid squaring large norms
    // or dividing by an unrepresentable tangent.
    let mx = pn.max(qn);
    let ap = pn / mx;
    let aq = qn / mx;
    let cross = corr * ap * aq;
    if cross == F::zero() {
        return None;
    }
    let delta = (aq * aq - ap * ap) / (F::one() + F::one());
    let t = if delta == F::zero() {
        F::one()
    } else {
        cross / (delta + delta.hypot(cross).copysign(delta))
    };
    let c = F::one() / F::one().hypot(t);
    let s = c * t;
    (s != F::zero()).then_some((c, s))
}

fn jacobi_column_norm<F: Scalar>(column: &[F], small_model: bool) -> F {
    // Preserve the arithmetic on tiny models, where rounding can change the
    // TRF stopping decision near a fit at single precision.
    if small_model {
        norm(column)
    } else {
        scaled_column_norm(column)
    }
}

fn cyclic_sweeps<F: Scalar>(
    columns: &mut [F],
    v: &mut [F],
    norms: &mut [F],
    tol: F,
) -> bool {
    let cols = norms.len();
    let rows = columns.len() / cols;
    let small_model = cols <= 3;
    for _ in 0..JACOBI_SWEEP_LIMIT {
        let mut changed = false;
        for p in 0..cols {
            for q in p + 1..cols {
                let (p_column, q_column) = column_pair(columns, rows, p, q);
                let Some((c, s)) = jacobi_rotation(
                    p_column,
                    q_column,
                    norms[p],
                    norms[q],
                    tol,
                    small_model,
                ) else {
                    continue;
                };
                rotate_columns(p_column, q_column, c, s);
                // Remeasure after rotation to avoid cancellation in the
                // norms of nearly dependent columns.
                norms[p] = jacobi_column_norm(p_column, small_model);
                norms[q] = jacobi_column_norm(q_column, small_model);
                let (p_right, q_right) = column_pair(v, cols, p, q);
                rotate_columns(p_right, q_right, c, s);
                changed = true;
            }
        }
        if !changed {
            return true;
        }
    }
    false
}

#[derive(Clone, Debug)]
pub struct DenseSvd<F> {
    pub(crate) singular: Vec<F>,
    u: Vec<F>,
    v: Vec<F>,
    rows: usize,
}

pub(crate) struct TrustRegionSubproblem<F> {
    svd: DenseSvd<F>,
    rhs: Vec<F>,
    rank_cutoff: F,
}

impl<F: Scalar> TrustRegionSubproblem<F> {
    /// Factor the row-major model, keeping the right-hand side in the same
    /// basis as the left singular vectors.
    pub(crate) fn factor(
        mut a: Vec<F>,
        cols: usize,
        rhs: Vec<F>,
        native: Option<ThinSvdKernel<F>>,
        rank_tolerance: Option<F>,
        parallel: bool,
    ) -> Option<Self> {
        let rows = rhs.len();
        assert!(rows >= cols && cols > 0);
        assert_eq!(a.len(), rows * cols);
        let rank_cutoff =
            rank_tolerance.unwrap_or_else(|| default_rank_cutoff(rows));
        let scale = scale_matrix(&mut a)?;
        let native_svd = if scale > F::zero() {
            native.and_then(|factor| factor(rows, cols, &a))
        } else {
            None
        };
        if native_svd.is_none()
            && scale > F::zero()
            && qr::should_compress(rows, cols)
        {
            let guard = F::epsilon().sqrt().max(rank_cutoff);
            if let Some((svd, rhs)) =
                qr::factor(&a, cols, &rhs, scale, guard, parallel)
            {
                return Some(Self {
                    svd,
                    rhs,
                    rank_cutoff,
                });
            }
        }
        let svd = native_svd
            .or_else(|| DenseSvd::jacobi(rows, cols, a, rows, parallel))?
            .rescale(scale)?;
        Some(Self {
            svd,
            rhs,
            rank_cutoff,
        })
    }

    pub(crate) fn trust_step(
        &self,
        radius: F,
        max_iter: usize,
    ) -> Option<Vec<F>> {
        self.svd
            .trust_step(&self.rhs, radius, Some(self.rank_cutoff), max_iter)
    }
}

impl<F: Scalar> DenseSvd<F> {
    fn rescale(mut self, scale: F) -> Option<Self> {
        for value in &mut self.singular {
            *value = *value * scale;
            if !value.is_finite() {
                return None;
            }
        }
        Some(self)
    }

    fn jacobi(
        rows: usize,
        cols: usize,
        mut a: Vec<F>,
        tolerance_rows: usize,
        parallel: bool,
    ) -> Option<Self> {
        // A sweep accesses two whole columns at a time. Pack the workspace
        // by column and reuse the input buffer for the row-major left factor.
        let tol = F::epsilon() * F::from_usize(tolerance_rows).unwrap().sqrt();
        let try_sweeps = |sweeps: JacobiSweeps<F>| {
            let mut columns = pack_columns(&a, cols);
            let mut norms: Vec<_> = columns
                .chunks_exact(rows)
                .map(|column| jacobi_column_norm(column, cols <= 3))
                .collect();
            let mut v = vec![F::zero(); cols * cols];
            for i in 0..cols {
                v[i * cols + i] = F::one();
            }
            sweeps(&mut columns, &mut v, &mut norms, tol)
                .then_some((columns, v, norms))
        };
        let threaded = if parallel {
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            {
                parallel::kernel(rows, cols).and_then(try_sweeps)
            }
            #[cfg(not(all(
                feature = "parallel",
                not(target_arch = "wasm32")
            )))]
            None
        } else {
            None
        };
        // Retry from the original matrix if the round-robin order reaches
        // the sweep limit.
        let (columns, mut v, column_norms) =
            threaded.or_else(|| try_sweeps(cyclic_sweeps))?;
        for (j, column) in columns.chunks_exact(rows).enumerate() {
            let length = column_norms[j];
            let divisor = if length > F::zero() { length } else { F::one() };
            for (row, &x) in a.chunks_exact_mut(cols).zip(column) {
                row[j] = x / divisor;
            }
        }
        // Convert the accumulated right factor to row-major order as well.
        for i in 0..cols {
            for j in i + 1..cols {
                v.swap(i * cols + j, j * cols + i);
            }
        }
        Self::from_factors(rows, column_norms, a, v)
    }

    pub(crate) fn from_factors(
        rows: usize,
        singular: Vec<F>,
        u: Vec<F>,
        v: Vec<F>,
    ) -> Option<Self> {
        debug_assert_eq!(u.len(), rows * singular.len());
        debug_assert_eq!(v.len(), singular.len() * singular.len());
        singular
            .iter()
            .chain(&u)
            .chain(&v)
            .all(|x| x.is_finite())
            .then_some(Self {
                singular,
                u,
                v,
                rows,
            })
    }

    /// Minimum-norm interior step or a boundary step from a safeguarded
    /// secular solve. Damping is measured in units of the largest singular
    /// value squared, so that neither normal equations nor squared large
    /// singular values are necessary.
    pub(crate) fn trust_step(
        &self,
        rhs: &[F],
        radius: F,
        rank_tolerance: Option<F>,
        max_iter: usize,
    ) -> Option<Vec<F>> {
        assert_eq!(rhs.len(), self.rows);
        let n = self.singular.len();
        let largest = self.singular.iter().copied().fold(F::zero(), F::max);
        if !radius.is_finite()
            || radius <= F::zero()
            || rhs.iter().any(|x| !x.is_finite())
        {
            return None;
        }
        if largest == F::zero() {
            return Some(vec![F::zero(); n]);
        }
        let cutoff = rank_tolerance
            .unwrap_or_else(|| default_rank_cutoff(self.rows.max(n)));
        let mut s = vec![F::zero(); n];
        let mut coeff = vec![F::zero(); n];
        let mut z = vec![F::zero(); n];
        for j in 0..n {
            s[j] = self.singular[j] / largest;
            if s[j] <= cutoff {
                s[j] = F::zero();
                continue;
            }
            let uf: F =
                (0..self.rows).map(|i| self.u[i * n + j] * rhs[i]).sum();
            coeff[j] = s[j] * (uf / largest);
            z[j] = -uf / self.singular[j];
        }
        if coeff.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let length = norm(&z);
        if length <= radius {
            return self.rotate(&z);
        }
        let mut high = norm(&coeff) / radius;
        if !high.is_finite() || high <= F::zero() {
            return None;
        }
        let derivative = |z: &[F], length: F, alpha: F| -> F {
            (0..n)
                .filter(|&j| coeff[j] != F::zero())
                .map(|j| (z[j] / length).powi(2) / (s[j] * s[j] + alpha))
                .sum()
        };
        // The step norm is decreasing and convex in damping, so its Newton
        // step at zero bounds the root from below on the retained subspace.
        let mut low = F::zero();
        if length.is_finite() {
            let lower = (F::one() - radius / length)
                / derivative(&z, length, F::zero());
            if lower.is_finite() {
                low = lower.max(low).min(high);
            }
        }
        // Keep a fraction of the upper bound so that large roots also start
        // within a few Newton steps of the solution.
        let mut alpha =
            (low.sqrt() * high.sqrt()).max(F::from_f64(0.001).unwrap() * high);
        let half = F::from_f64(0.5).unwrap();
        for _ in 0..max_iter {
            for j in 0..n {
                z[j] = if coeff[j] == F::zero() {
                    F::zero()
                } else {
                    -coeff[j] / (s[j] * s[j] + alpha)
                };
            }
            let length = norm(&z);
            if !length.is_finite() || length == F::zero() {
                return None;
            }
            if (length / radius - F::one()).abs() <= F::from_f64(0.01).unwrap()
            {
                for x in &mut z {
                    *x = (*x / length) * radius;
                }
                return self.rotate(&z);
            }
            if length > radius {
                low = alpha;
            } else {
                high = alpha;
            }
            let newton = alpha
                + (F::one() - radius / length) / derivative(&z, length, alpha);
            alpha = if newton.is_finite() && newton > low && newton < high {
                newton
            } else if low > F::zero() {
                // A geometric midpoint closes brackets spanning many orders
                // of magnitude without halving all the way to a tiny root.
                low.sqrt() * high.sqrt()
            } else {
                half * low + half * high
            };
        }
        None
    }

    fn rotate(&self, z: &[F]) -> Option<Vec<F>> {
        let n = z.len();
        let result: Vec<F> = (0..n)
            .map(|i| (0..n).map(|j| self.v[i * n + j] * z[j]).sum())
            .collect();
        result.iter().all(|x| x.is_finite()).then_some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn factor<F: Scalar>(
        rows: usize,
        cols: usize,
        mut a: Vec<F>,
    ) -> Option<DenseSvd<F>> {
        let scale = scale_matrix(&mut a)?;
        DenseSvd::jacobi(rows, cols, a, rows, false)?.rescale(scale)
    }

    #[test]
    fn larger_deficient_models_reconstruct_and_solve() {
        for n in 2..12 {
            let m = n + 3;
            let a: Vec<f64> = (0..m)
                .flat_map(|i| {
                    (0..n).map(move |j| {
                        (i as f64).sin() * (j as f64).cos()
                            + (0.3 * i as f64).cos() * (0.9 * j as f64).sin()
                    })
                })
                .collect();
            let svd = factor(m, n, a.clone())
                .expect("rank-deficient SVD must converge");
            let rhs: Vec<f64> =
                a.chunks(n).map(|row| -row.iter().sum::<f64>()).collect();
            let p = svd.trust_step(&rhs, 100.0, None, 50).unwrap();
            for (i, row) in a.chunks(n).enumerate() {
                let residual: f64 =
                    row.iter().zip(&p).map(|(a, p)| a * p).sum::<f64>()
                        + rhs[i];
                assert!(residual.abs() < 1e-12, "n={n}, residual={residual}");
                for (j, &entry) in row.iter().enumerate() {
                    let got: f64 = (0..n)
                        .map(|k| {
                            svd.u[i * n + k]
                                * svd.singular[k]
                                * svd.v[j * n + k]
                        })
                        .sum();
                    assert!((got - entry).abs() < 1e-13);
                }
            }
        }
    }

    #[test]
    fn reconstruction_orthogonality_and_small_singular_values() {
        for a in [
            vec![1.0, 1.0, 0.0, 1e-10, 0.0, 0.0],
            vec![1e150, 1e150, 0.0, 1e140, 0.0, 0.0],
        ] {
            let svd = factor(3, 2, a.clone()).unwrap();
            let scale = a[0];
            for i in 0..3 {
                for j in 0..2 {
                    let got: f64 = (0..2)
                        .map(|k| {
                            svd.u[i * 2 + k]
                                * svd.singular[k]
                                * svd.v[j * 2 + k]
                        })
                        .sum();
                    assert!((got - a[i * 2 + j]).abs() / scale < 1e-14);
                }
            }
            for i in 0..2 {
                for j in 0..2 {
                    let dot: f64 = (0..3)
                        .map(|k| svd.u[k * 2 + i] * svd.u[k * 2 + j])
                        .sum();
                    assert!((dot - f64::from(i == j)).abs() < 1e-14);
                }
            }
            let smallest =
                svd.singular.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(
                (smallest / scale / (1e-10 / 2.0_f64.sqrt()) - 1.0).abs()
                    < 1e-6
            );
        }
    }

    #[test]
    fn scaled_norms_preserve_tiny_correlated_columns() {
        fn check<F: Scalar>() {
            let zero = F::zero();
            let tiny = F::min_positive_value().sqrt() * F::epsilon();
            let mut matrix = vec![zero; 16];
            matrix[0] = F::one();
            matrix[5] = tiny;
            matrix[6] = tiny;
            matrix[10] = tiny;
            let svd = factor(4, 4, matrix).unwrap();
            let mut singular = svd.singular;
            singular.sort_by(|a, b| a.partial_cmp(b).unwrap());

            // The tiny block is a scaled [[1, 1], [0, 1]].
            let phi = F::from_f64(1.618_033_988_749_895).unwrap();
            let tol = F::from_f64(8.0).unwrap() * F::epsilon();
            assert_eq!(singular[0], zero);
            assert!((singular[1] / tiny - F::one() / phi).abs() <= tol);
            assert!((singular[2] / tiny - phi).abs() <= tol);
            assert_eq!(singular[3], F::one());
        }

        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn subnormal_column_norms_can_still_be_normalized() {
        fn check<F: Scalar>() {
            let zero = F::zero();
            let one = F::one();
            let tiny = F::min_positive_value() * F::from_f64(0.125).unwrap();
            assert!(!(one / tiny).is_finite());
            let mut matrix = vec![zero; 16];
            matrix[0] = one;
            matrix[5] = tiny;
            matrix[6] = tiny;
            let mut singular = factor(4, 4, matrix).unwrap().singular;
            singular.sort_by(|a, b| a.partial_cmp(b).unwrap());

            assert_eq!(singular[0], zero);
            assert_eq!(singular[1], zero);
            let expected = tiny * (one + one).sqrt();
            assert!(
                (singular[2] / expected - one).abs()
                    <= F::from_f64(16.0).unwrap() * F::epsilon()
            );
            assert_eq!(singular[3], one);
        }

        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn rank_deficient_minimum_norm_and_boundary_kkt() {
        let svd = factor(2, 2, vec![1.0_f64, 1.0, 2.0, 2.0]).unwrap();
        let p = svd.trust_step(&[-1.0, -2.0], 10.0, None, 50).unwrap();
        assert!((p[0] - 0.5).abs() < 1e-14 && (p[1] - 0.5).abs() < 1e-14);
        let p = svd.trust_step(&[-1.0, -2.0], 0.1, None, 50).unwrap();
        assert!((norm(&p) - 0.1).abs() < 1e-14);
        assert!((p[0] - p[1]).abs() < 1e-14);
        let svd = factor(2, 2, vec![1.0_f64, 0.0, 0.0, 3.0]).unwrap();
        let p = svd.trust_step(&[1.0, 1.0], 0.2, None, 50).unwrap();
        let alpha = (-1.0 - p[0]) / p[0];
        assert!(alpha > 0.0);
        assert!((3.0 + (9.0 + alpha) * p[1]).abs() < 0.03);
    }

    #[test]
    fn small_secular_roots_reach_the_boundary() {
        for small in [1e-4_f64, 1e-8, 1e-10, 1e-14] {
            for deficient in [false, true] {
                let last = if deficient { 0.0 } else { 1.0 };
                let svd = factor(
                    3,
                    3,
                    vec![1.0, 0.0, 0.0, 0.0, small, 0.0, 0.0, 0.0, last],
                )
                .unwrap();
                let p = svd
                    .trust_step(&[-1.0, -10.0 * small, 0.0], 2.0, None, 50)
                    .expect("small retained singular values must converge");
                assert!((norm(&p) - 2.0).abs() < 1e-14);
                // The first coordinate is nearly one, leaving sqrt(3) of
                // the radius for the weak singular direction.
                assert!((p[0] - 1.0).abs() < 0.02, "{small}: {p:?}");
                assert!((p[1] - 3.0_f64.sqrt()).abs() < 0.02);
                assert_eq!(p[2], 0.0);
                let alpha = small * small * (10.0 / p[1] - 1.0);
                assert!(alpha > 0.0);
                assert!(((1.0 + alpha) * p[0] - 1.0).abs() < 0.02);
            }
        }
    }

    #[test]
    fn large_secular_roots_reach_the_boundary() {
        let svd = factor(1, 1, vec![1.0_f64]).unwrap();
        for (rhs, radius) in [(-1e100, 1.0), (-1.0, 1e-100)] {
            let p = svd.trust_step(&[rhs], radius, None, 50).unwrap();
            assert!((p[0] / radius - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn zero_nonfinite_and_exhaustion() {
        let svd = factor(2, 2, vec![0.0; 4]).unwrap();
        assert_eq!(
            svd.trust_step(&[1.0, 1.0], 1.0, None, 50).unwrap(),
            vec![0.0; 2]
        );
        assert!(factor(1, 1, vec![f64::NAN]).is_none());
        let svd = factor(2, 2, vec![1.0, 0.0, 0.0, 3.0]).unwrap();
        assert!(svd.trust_step(&[1.0, 1.0], 0.001, None, 1).is_none());
    }
}
