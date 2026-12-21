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
    ClampInPlace, ComponentDivAssign, ComponentMaxAssign, ComponentMulAssign,
    ComponentZip, Dot, FloorZerosInPlace, NegInPlace, NormInfinity,
    NormSquared, ScaleInPlace, ScaledAdd, ScaledAddOutcome, VectorIndex,
    VectorLen,
};

impl<F: Scalar> ScaledAdd<F> for Vec<F> {
    fn scaled_add(&mut self, scalar: F, other: &Self) {
        assert_eq!(self.len(), other.len(), "scaled_add: length mismatch");
        for (x, y) in self.iter_mut().zip(other.iter()) {
            *x = *x + scalar * *y;
        }
    }

    fn assign_scaled_add(&mut self, source: &Self, scalar: F, other: &Self) {
        assert_eq!(source.len(), other.len(), "scaled_add: length mismatch");
        self.resize(source.len(), F::zero());
        for ((out, &x), &direction) in self.iter_mut().zip(source).zip(other) {
            *out = x + scalar * direction;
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
        assert_eq!(self.len(), other.len(), "scaled_add: length mismatch");
        for (x, y) in self.iter_mut().zip(other.iter()) {
            let next = *x + scalar * *y;
            changed |= next != *x;
            finite &= next.is_finite();
            *x = next;
        }
        ScaledAddOutcome::from_components(changed, finite)
    }
}

impl<F: Scalar> NormSquared<F> for Vec<F> {
    fn norm_squared(&self) -> F {
        self.iter().map(|x| *x * *x).sum()
    }

    fn norm_l2(&self) -> F {
        super::norm_l2(self.iter().copied())
    }
}

impl<F: Scalar> NormInfinity<F> for Vec<F> {
    fn norm_infinity(&self) -> F {
        super::norm_infinity(self.iter().copied())
    }
}

impl<F: Scalar> Dot<F> for Vec<F> {
    fn dot(&self, other: &Self) -> F {
        assert_eq!(self.len(), other.len(), "dot: length mismatch");
        if cfg!(any(not(target_arch = "wasm32"), target_feature = "simd128"))
            && self.len() >= 32
            && super::primitive_float::<F>()
        {
            let sum = super::dot_with_accumulators::<F, 16>(self, other);
            if sum.is_finite() {
                return sum;
            }
            // Recompute in input order if a partial sum may have overflowed.
        }
        self.iter().zip(other.iter()).map(|(a, b)| *a * *b).sum()
    }
}

impl<F: Scalar> NegInPlace for Vec<F> {
    fn neg_in_place(&mut self) {
        for x in self.iter_mut() {
            *x = -*x;
        }
    }
}

impl<F: Scalar> ScaleInPlace<F> for Vec<F> {
    fn scale_in_place(&mut self, scalar: F) {
        for x in self.iter_mut() {
            *x = *x * scalar;
        }
    }
}

impl<F: Scalar> ComponentMulAssign for Vec<F> {
    fn component_mul_assign(&mut self, other: &Self) {
        assert_eq!(
            self.len(),
            other.len(),
            "component_mul_assign: length mismatch"
        );
        for (x, y) in self.iter_mut().zip(other.iter()) {
            *x = *x * *y;
        }
    }
}

impl<F: Scalar> ComponentMaxAssign for Vec<F> {
    fn component_max_assign(&mut self, other: &Self) {
        assert_eq!(
            self.len(),
            other.len(),
            "component_max_assign: length mismatch"
        );
        for (x, y) in self.iter_mut().zip(other.iter()) {
            *x = x.max(*y);
        }
    }
}

impl<F: Scalar> FloorZerosInPlace<F> for Vec<F> {
    fn floor_zeros_in_place(&mut self, value: F) {
        for x in self.iter_mut() {
            if *x <= F::zero() {
                *x = value;
            }
        }
    }
}

impl<F: Scalar> ComponentDivAssign for Vec<F> {
    fn component_div_assign(&mut self, other: &Self) {
        assert_eq!(
            self.len(),
            other.len(),
            "component_div_assign: length mismatch"
        );
        for (x, y) in self.iter_mut().zip(other.iter()) {
            *x = *x / *y;
        }
    }
}

impl<F: Scalar> ComponentZip<F> for Vec<F> {
    fn all_zip(
        &self,
        other: &Self,
        mut predicate: impl FnMut(F, F) -> bool,
    ) -> bool {
        assert_eq!(self.len(), other.len(), "all_zip: length mismatch");
        self.iter()
            .zip(other.iter())
            .all(|(x, y)| predicate(*x, *y))
    }
}

impl<F: Scalar> VectorLen for Vec<F> {
    fn vec_len(&self) -> usize {
        self.len()
    }

    fn residual_buffer() -> Option<Self> {
        Some(Vec::new())
    }
}

impl<F: Scalar> VectorIndex<F> for Vec<F> {
    fn get_scalar(&self, i: usize) -> F {
        self[i]
    }
    fn set_scalar(&mut self, i: usize, value: F) {
        self[i] = value;
    }
}

impl<F: Scalar> SampleStandardNormal for Vec<F>
where
    StandardNormal: Distribution<F>,
{
    fn sample_standard_normal<R: Rng + ?Sized>(
        template: &Self,
        rng: &mut R,
    ) -> Self {
        let n = template.len();
        let mut out = Self::with_capacity(n);
        for _ in 0..n {
            out.push(StandardNormal.sample(rng));
        }
        out
    }
}

impl<F: Scalar + SampleUniform> SampleUniformBox for Vec<F> {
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
        let n = lower.len();
        let mut out = Self::with_capacity(n);
        for i in 0..n {
            out.push(rng.random_range(lower[i]..=upper[i]));
        }
        out
    }
}

impl<F: Scalar> ClampInPlace for Vec<F> {
    fn clamp_in_place(&mut self, lower: &Self, upper: &Self) {
        assert_eq!(
            self.len(),
            lower.len(),
            "clamp_in_place: lower length mismatch"
        );
        assert_eq!(
            self.len(),
            upper.len(),
            "clamp_in_place: upper length mismatch"
        );
        for ((x, &lo), &hi) in
            self.iter_mut().zip(lower.iter()).zip(upper.iter())
        {
            // `Float` has no `clamp`; `max(lo).min(hi)` matches the
            // `f64::clamp` result on finite, ordered bounds.
            *x = (*x).max(lo).min(hi);
        }
    }
}

impl<F: Scalar> BoxAffineScaling<F> for Vec<F> {
    fn compute_cl_scaling(
        &self,
        gradient: &Self,
        lower: &Self,
        upper: &Self,
        d_sq: &mut Self,
        c_diag: &mut Self,
    ) {
        let n = self.len();
        assert_eq!(
            n,
            gradient.len(),
            "compute_cl_scaling: gradient length mismatch"
        );
        assert_eq!(n, lower.len(), "compute_cl_scaling: lower length mismatch");
        assert_eq!(n, upper.len(), "compute_cl_scaling: upper length mismatch");
        assert_eq!(n, d_sq.len(), "compute_cl_scaling: d_sq length mismatch");
        assert_eq!(
            n,
            c_diag.len(),
            "compute_cl_scaling: c_diag length mismatch"
        );
        for i in 0..n {
            let (d_sq_i, c_i) =
                cl_scaling_pair::<F>(self[i], gradient[i], lower[i], upper[i]);
            d_sq[i] = d_sq_i;
            c_diag[i] = c_i;
        }
    }

    fn max_feasible_step(&self, step: &Self, lower: &Self, upper: &Self) -> F {
        let n = self.len();
        assert_eq!(n, step.len(), "max_feasible_step: step length mismatch");
        assert_eq!(n, lower.len(), "max_feasible_step: lower length mismatch");
        assert_eq!(n, upper.len(), "max_feasible_step: upper length mismatch");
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
        assert_eq!(self.len(), d_sq.len(), "cl_kkt_inf_norm: length mismatch");
        self.iter()
            .zip(d_sq.iter())
            .map(|(&v, &d)| v.abs() / d)
            .fold(F::zero(), |a, b| if b > a { b } else { a })
    }

    fn weighted_norm_squared(&self, weights: &Self) -> F {
        assert_eq!(
            self.len(),
            weights.len(),
            "weighted_norm_squared: length mismatch"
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
        let n = self.len();
        assert_eq!(
            n,
            lower.len(),
            "project_strictly_inside: lower length mismatch"
        );
        assert_eq!(
            n,
            upper.len(),
            "project_strictly_inside: upper length mismatch"
        );
        for i in 0..n {
            self[i] = project_strictly_inside_component::<F>(
                self[i], lower[i], upper[i], rstep,
            );
        }
    }
}

impl<F: Scalar> super::DenseMatrixFromFn<F> for Vec<F> {
    type Matrix = super::DenseMatrix<F>;
    fn dense_from_fn<G: FnMut(usize, usize) -> F>(
        rows: usize,
        cols: usize,
        f: G,
    ) -> Self::Matrix {
        super::DenseMatrix::from_fn(rows, cols, f)
    }
    fn dense_from_fn_into<G: FnMut(usize, usize) -> F>(
        rows: usize,
        cols: usize,
        f: G,
        out: &mut Self::Matrix,
    ) {
        out.fill_from_fn(rows, cols, f);
    }
}

impl<F: Scalar> super::DenseBackend<F> for Vec<F> {
    type Matrix = super::DenseMatrix<F>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn dot_handles_short_vectors_and_partial_blocks() {
        fn check<F: Scalar>() {
            let two = F::one() + F::one();
            for n in [0, 7, 31, 32, 33, 47, 48, 65, 273] {
                let left: Vec<_> =
                    (1..=n).map(|i| F::from_usize(i).unwrap()).collect();
                let right = vec![two; n];
                assert_eq!(
                    left.dot(&right),
                    F::from_usize(n * (n + 1)).unwrap()
                );
            }
        }

        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn dot_handles_non_finite_partial_sums() {
        fn check<F: Scalar>() {
            let right = vec![F::one(); 65];
            let mut left = vec![-F::zero(); right.len()];
            assert!(left.dot(&right).is_sign_negative());

            // Input order cancels each pair before either lane can overflow.
            left[0] = F::max_value();
            left[1] = -F::max_value();
            left[16] = F::max_value();
            left[17] = -F::max_value();
            left[64] = F::one();
            assert_eq!(left.dot(&right), F::one());

            left[2] = F::infinity();
            assert_eq!(left.dot(&right), F::infinity());
            left[2] = F::nan();
            assert!(left.dot(&right).is_nan());
        }

        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn assign_scaled_add_reuses_destination_and_resizes() {
        let mut point = vec![99.0; 4];
        let allocation = point.as_ptr();
        point.assign_scaled_add(&vec![1.0, 2.0], 0.5, &vec![2.0, -4.0]);
        assert_eq!(point, [2.0, 0.0]);
        assert_eq!(point.as_ptr(), allocation);

        point.assign_scaled_add(
            &vec![1.0, 2.0, 3.0, 4.0],
            1.0,
            &vec![2.0, -4.0, 0.0, 1.0],
        );
        assert_eq!(point, [3.0, -2.0, 3.0, 5.0]);
        assert_eq!(point.as_ptr(), allocation);
    }

    #[test]
    fn sample_uniform_box_stays_within_bounds() {
        let lower = vec![-1.0, 0.5, -10.0];
        let upper = vec![1.0, 0.5, 10.0]; // Middle component pinned (lo == hi).
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        for _ in 0..200 {
            let x = Vec::<f64>::sample_uniform_box(&lower, &upper, &mut rng);
            assert_eq!(x.len(), 3);
            for i in 0..3 {
                assert!(
                    x[i] >= lower[i] && x[i] <= upper[i],
                    "x[{i}] = {} not in [{}, {}]",
                    x[i],
                    lower[i],
                    upper[i]
                );
            }
            // Pinned coordinate is exactly its single bound.
            assert_eq!(x[1], 0.5);
        }
    }

    #[test]
    #[should_panic(expected = "sample_uniform_box requires finite bounds")]
    fn sample_uniform_box_rejects_non_finite_bounds() {
        // A `±∞` bound (e.g. a periodic coordinate left unbounded for
        // `BoundedLevenbergMarquardt` or `BoundedCmaEs` and then reused for `De`)
        // must surface a clear basin-level precondition panic naming the coordinate,
        // not `rand`'s opaque internal `NonFinite` unwrap. See issue #41.
        let lower = vec![0.0, f64::NEG_INFINITY, 0.0];
        let upper = vec![1.0, f64::INFINITY, 1.0];
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let _ = Vec::<f64>::sample_uniform_box(&lower, &upper, &mut rng);
    }

    #[test]
    fn sample_uniform_box_is_seed_reproducible() {
        let lower = vec![-1.0, -1.0];
        let upper = vec![1.0, 1.0];
        let mut rng_a = ChaCha8Rng::seed_from_u64(7);
        let mut rng_b = ChaCha8Rng::seed_from_u64(7);
        let a = Vec::<f64>::sample_uniform_box(&lower, &upper, &mut rng_a);
        let b = Vec::<f64>::sample_uniform_box(&lower, &upper, &mut rng_b);
        assert_eq!(a, b);
    }

    #[test]
    fn clamp_inside_box_is_identity() {
        let mut x = vec![0.5, -0.5, 1.5];
        x.clamp_in_place(&vec![-1.0, -1.0, 0.0], &vec![1.0, 1.0, 2.0]);
        assert_eq!(x, vec![0.5, -0.5, 1.5]);
    }

    #[test]
    fn clamp_partially_outside_pins_only_offending_components() {
        let mut x = vec![-2.0, 0.5, 3.0];
        x.clamp_in_place(&vec![-1.0, -1.0, -1.0], &vec![1.0, 1.0, 1.0]);
        assert_eq!(x, vec![-1.0, 0.5, 1.0]);
    }

    #[test]
    fn clamp_entirely_outside_pins_to_nearest_face() {
        let mut x = vec![-10.0, 10.0];
        x.clamp_in_place(&vec![-1.0, -1.0], &vec![1.0, 1.0]);
        assert_eq!(x, vec![-1.0, 1.0]);
    }

    #[test]
    fn clamp_with_equal_bounds_pins_to_value() {
        let mut x = vec![5.0, -5.0];
        x.clamp_in_place(&vec![1.0, 2.0], &vec![1.0, 2.0]);
        assert_eq!(x, vec![1.0, 2.0]);
    }

    #[test]
    fn cl_scaling_finite_bounds_negative_gradient_uses_upper() {
        // x = 0.5, g = -1, bounds [-2, 2].
        // Case (i): v = x - u = -1.5, |v| = 1.5, d_sq = 1/1.5, c = 1/1.5.
        let x: Vec<f64> = vec![0.5];
        let g: Vec<f64> = vec![-1.0];
        let lower: Vec<f64> = vec![-2.0];
        let upper: Vec<f64> = vec![2.0];
        let mut d_sq: Vec<f64> = vec![0.0];
        let mut c: Vec<f64> = vec![0.0];
        x.compute_cl_scaling(&g, &lower, &upper, &mut d_sq, &mut c);
        assert!((d_sq[0] - (1.0 / 1.5)).abs() < 1e-12);
        assert!((c[0] - (1.0 / 1.5)).abs() < 1e-12);
    }

    #[test]
    fn cl_scaling_finite_bounds_positive_gradient_uses_lower() {
        // x = 0.5, g = 2, bounds [-2, 2].
        // Case (ii): v = x - l = 2.5, |v| = 2.5, d_sq = 1/2.5, c = 2/2.5.
        let x: Vec<f64> = vec![0.5];
        let g: Vec<f64> = vec![2.0];
        let lower: Vec<f64> = vec![-2.0];
        let upper: Vec<f64> = vec![2.0];
        let mut d_sq: Vec<f64> = vec![0.0];
        let mut c: Vec<f64> = vec![0.0];
        x.compute_cl_scaling(&g, &lower, &upper, &mut d_sq, &mut c);
        assert!((d_sq[0] - (1.0 / 2.5)).abs() < 1e-12);
        assert!((c[0] - (2.0 / 2.5)).abs() < 1e-12);
    }

    #[test]
    fn cl_scaling_infinite_bounds_yields_unit_d_and_zero_c() {
        // Both bounds infinite: d_sq = 1, c = 0 (cases iii/iv).
        // Effectively reduces to LM (D = I, C = 0).
        let x: Vec<f64> = vec![0.0, 0.0];
        let g: Vec<f64> = vec![-1.0, 1.0];
        let lower: Vec<f64> = vec![f64::NEG_INFINITY, f64::NEG_INFINITY];
        let upper: Vec<f64> = vec![f64::INFINITY, f64::INFINITY];
        let mut d_sq: Vec<f64> = vec![0.0; 2];
        let mut c: Vec<f64> = vec![0.0; 2];
        x.compute_cl_scaling(&g, &lower, &upper, &mut d_sq, &mut c);
        assert_eq!(d_sq, vec![1.0, 1.0]);
        assert_eq!(c, vec![0.0, 0.0]);
    }

    #[test]
    fn max_feasible_step_finds_first_binding_component() {
        // x = (0, 0), step = (1, 2), bounds [-1, 1]^2.
        // Component 0: τ_0 = (1 - 0) / 1 = 1.
        // Component 1: τ_1 = (1 - 0) / 2 = 0.5.
        // τ_max = 0.5.
        let x: Vec<f64> = vec![0.0, 0.0];
        let step: Vec<f64> = vec![1.0, 2.0];
        let lower: Vec<f64> = vec![-1.0, -1.0];
        let upper: Vec<f64> = vec![1.0, 1.0];
        let tau = x.max_feasible_step(&step, &lower, &upper);
        assert!((tau - 0.5).abs() < 1e-12);
    }

    #[test]
    fn max_feasible_step_with_no_binding_bound_is_infinite() {
        // step is zero: no component reaches a bound.
        let x: Vec<f64> = vec![0.0, 0.0];
        let step: Vec<f64> = vec![0.0, 0.0];
        let lower: Vec<f64> = vec![-1.0, -1.0];
        let upper: Vec<f64> = vec![1.0, 1.0];
        assert_eq!(x.max_feasible_step(&step, &lower, &upper), f64::INFINITY);
    }

    #[test]
    fn cl_kkt_inf_norm_matches_max_abs_g_over_d_sq() {
        // g = (3, -8), d_sq = (1, 4) → |g| / d_sq = (3, 2) → ‖·‖_∞ = 3.
        let g: Vec<f64> = vec![3.0, -8.0];
        let d_sq: Vec<f64> = vec![1.0, 4.0];
        assert!((g.cl_kkt_inf_norm(&d_sq) - 3.0).abs() < 1e-12);
    }

    #[test]
    fn cl_kkt_inf_norm_vanishes_at_face_active_point() {
        // Face-active emulation: g_i bounded but d_sq_i = 1/|v_i| huge
        // (because v_i ≈ 0 near the boundary). The KKT metric should
        // go to zero, *not* blow up.
        let g: Vec<f64> = vec![-16.0, -20.0]; // gradients at corner (1, 1)
        let d_sq: Vec<f64> = vec![1e10, 1e10]; // d_sq → ∞ as iterate → boundary
        assert!(g.cl_kkt_inf_norm(&d_sq) < 1e-8);
    }
}
