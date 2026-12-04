#![cfg(all(feature = "nalgebra_all", feature = "problems"))]

//! L-Bfgs-B convergence tests over the nalgebra backend.
//!
//! Mirrors `tests/lbfgsb_vec.rs` to confirm
//! [`basin::backend::AsFloatSliceMut`]'s `DVector<f64>` impl plumbs
//! through correctly and parity with the Vec backend holds.

use crate::backend_aliases::nalgebra::DVector;
use basin::problems::BoothBoxed;
use basin::{
    Bfgs, CostFunction, Executor, FirstOrderState, Gradient, Lbfgsb,
    MoreThuente,
};

struct Rosen {
    l: DVector<f64>,
    u: DVector<f64>,
}

impl basin::Constraints for Rosen {
    type Set = basin::ConstraintSet<basin::BoxBounds<DVector<f64>>>;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new()
            .with_bounds(basin::BoxBounds::new(Some(&self.l), Some(&self.u)))
    }
}
impl CostFunction for Rosen {
    type Param = DVector<f64>;
    type Output = f64;
    type Error = std::convert::Infallible;
    fn cost(&self, x: &DVector<f64>) -> Result<f64, std::convert::Infallible> {
        Ok((1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2))
    }
}
impl Gradient for Rosen {
    type Gradient = DVector<f64>;
    fn gradient(
        &self,
        x: &DVector<f64>,
    ) -> Result<DVector<f64>, std::convert::Infallible> {
        Ok({
            let dfdx0 =
                -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]);
            let dfdx1 = 200.0 * (x[1] - x[0] * x[0]);
            DVector::from_vec(vec![dfdx0, dfdx1])
        })
    }
}

#[test]
fn unbounded_rosenbrock_2d_converges() {
    let problem = Rosen {
        l: DVector::from_element(2, f64::NEG_INFINITY),
        u: DVector::from_element(2, f64::INFINITY),
    };
    let state = FirstOrderState::new(DVector::from_vec(vec![-1.2, 1.0]));

    let result = Executor::new(
        problem,
        (Lbfgsb::new().with_m_capacity(5))
            .with_absolute_projected_gradient_tolerance(1e-8),
        state,
    )
    .max_iter(200)
    .run()
    .unwrap();

    assert!(
        result.current_record().unwrap().cost.unwrap() < 1e-10,
        "cost = {}",
        result.current_record().unwrap().cost.unwrap()
    );
    assert!(
        (result.param()[0] - 1.0).abs() < 1e-4
            && (result.param()[1] - 1.0).abs() < 1e-4,
        "x = ({}, {})",
        result.param()[0],
        result.param()[1]
    );
}

#[test]
fn booth_at_corner_converges() {
    let problem = BoothBoxed::<DVector<f64>>::new(
        DVector::from_vec(vec![-1.0, -1.0]),
        DVector::from_vec(vec![1.0, 1.0]),
    );
    let state = FirstOrderState::new(DVector::from_vec(vec![0.0, 0.0]));

    let result = Executor::new(
        problem,
        (Lbfgsb::new().with_m_capacity(5))
            .with_absolute_projected_gradient_tolerance(1e-8),
        state,
    )
    .max_iter(100)
    .run()
    .unwrap();

    assert!(
        (result.param()[0] - 1.0).abs() < 1e-5
            && (result.param()[1] - 1.0).abs() < 1e-5,
        "x = ({}, {})",
        result.param()[0],
        result.param()[1]
    );
    assert!(
        (result.current_record().unwrap().cost.unwrap() - 20.0).abs() < 1e-8,
        "cost = {}",
        result.current_record().unwrap().cost.unwrap()
    );
}

#[test]
fn booth_slack_bounds_recover_unconstrained_minimum() {
    let problem = BoothBoxed::<DVector<f64>>::new(
        DVector::from_vec(vec![-5.0, -5.0]),
        DVector::from_vec(vec![5.0, 5.0]),
    );
    let state = FirstOrderState::new(DVector::from_vec(vec![0.0, 0.0]));

    let result = Executor::new(
        problem,
        (Lbfgsb::new().with_m_capacity(5))
            .with_absolute_projected_gradient_tolerance(1e-10),
        state,
    )
    .max_iter(100)
    .run()
    .unwrap();

    assert!(
        (result.param()[0] - 1.0).abs() < 1e-4
            && (result.param()[1] - 3.0).abs() < 1e-4,
        "x = ({}, {})",
        result.param()[0],
        result.param()[1]
    );
    assert!(
        result.current_record().unwrap().cost.unwrap() < 1e-8,
        "cost = {}",
        result.current_record().unwrap().cost.unwrap()
    );
}

/// On the unbounded Rosenbrock, L-Bfgs-B with `m = 10` should
/// match Bfgs-with-MoreThuente's iteration count within a small
/// constant (limited-memory ≈ full-memory once `m ≥ 2` here). Both
/// must reach machine-precision cost.
#[test]
fn lbfgsb_matches_bfgs_more_thuente_on_unbounded_rosenbrock() {
    let initial = DVector::from_vec(vec![-1.2, 1.0]);
    let l = DVector::from_element(2, f64::NEG_INFINITY);
    let u = DVector::from_element(2, f64::INFINITY);

    let bfgs_result = Executor::new(
        basin::problems::Rosenbrock::<DVector<f64>>::default(),
        (Bfgs::with_line_search(MoreThuente::new()))
            .with_absolute_gradient_l2_tolerance(1e-8),
        FirstOrderState::new(initial.clone()),
    )
    .max_iter(200)
    .run()
    .unwrap();

    let lbfgsb_result = Executor::new(
        Rosen {
            l: l.clone(),
            u: u.clone(),
        },
        (Lbfgsb::new().with_m_capacity(10))
            .with_absolute_projected_gradient_tolerance(1e-8),
        FirstOrderState::new(initial),
    )
    .max_iter(200)
    .run()
    .unwrap();

    assert!(
        bfgs_result.current_record().unwrap().cost.unwrap() < 1e-12,
        "Bfgs cost = {}",
        bfgs_result.current_record().unwrap().cost.unwrap()
    );
    assert!(
        lbfgsb_result.current_record().unwrap().cost.unwrap() < 1e-10,
        "Lbfgsb cost = {}",
        lbfgsb_result.current_record().unwrap().cost.unwrap()
    );
    // L-Bfgs-B's per-iteration extra cost+grad eval (the
    // re-evaluation at the accepted step, see `next_iter`) inflates
    // its `cost_evals` slightly above Bfgs's. The iteration count
    // should be comparable, though. A constant-factor slowdown
    // would indicate a wiring bug rather than the m → ∞ limit.
    assert!(
        lbfgsb_result.iter() < bfgs_result.iter() + 30,
        "Lbfgsb iter {} vs Bfgs iter {}",
        lbfgsb_result.iter(),
        bfgs_result.iter()
    );
}

#[path = "support/backend_aliases.rs"]
mod backend_aliases;
