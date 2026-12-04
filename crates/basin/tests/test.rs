//! A small, self-contained tour of the linear-inequality and log-barrier API.
//!
//! Run with: `cargo test --features nalgebra --test test -- --nocapture`
//!
//! It minimizes `f(x) = ‖x − (2,2)‖²` subject to the linear inequality
//! `x₀ + x₁ ≤ 2`. The unconstrained minimum `(2,2)` is infeasible, so the
//! constrained optimum is the projection onto the line `x₀ + x₁ = 2` nearest
//! `(2,2)`, namely `(1, 1)`.
#![cfg(feature = "nalgebra_all")]

use crate::backend_aliases::nalgebra::{DMatrix, DVector};
use basin::{
    Backtracking, BarrierMethod, CostFunction, Executor, Gradient,
    GradientDescent, PointState, TerminationCode,
};

// 1. Define the problem. The objective and its gradient are the usual
//    `CostFunction`/`Gradient` traits; the constraints are the new
//    `LinearInequalityConstraints` trait, which just hands the solver the
//    matrix `A` and vector `b` of `A x ≤ b`.
struct MyProblem {
    a: DMatrix<f64>,
    b: DVector<f64>,
}

// 1a. The objective value, f(x) = (x₀−2)² + (x₁−2)².

impl basin::Constraints for MyProblem {
    type Set = basin::ConstraintSet<
        basin::NoBounds,
        basin::LinearBlocks<
            basin::NoLinearBlock,
            basin::LinearBlock<DMatrix<f64>, DVector<f64>>,
        >,
    >;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new()
            .with_linear_inequalities(basin::LinearBlock::new(&self.a, &self.b))
    }
}
impl CostFunction for MyProblem {
    type Param = DVector<f64>;
    type Output = f64;
    type Error = std::convert::Infallible;
    fn cost(&self, x: &DVector<f64>) -> Result<f64, std::convert::Infallible> {
        Ok((x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2))
    }
}

// 1b. Its gradient, ∇f(x) = 2(x − 2).
impl Gradient for MyProblem {
    type Gradient = DVector<f64>;
    fn gradient(
        &self,
        x: &DVector<f64>,
    ) -> Result<DVector<f64>, std::convert::Infallible> {
        Ok(DVector::from_vec(vec![
            2.0 * (x[0] - 2.0),
            2.0 * (x[1] - 2.0),
        ]))
    }
}

// 1c. The constraints, in standard form `A x ≤ b`. Implementing *this* trait
//     (and not a box-bounds trait) is what routes the problem to the barrier
//     method at compile time. `b` lives in ℝᵐ (one entry per constraint row).

#[test]
fn barrier_method_tour() {
    let problem = MyProblem {
        a: DMatrix::from_row_slice(1, 2, &[1.0, 1.0]), // one row: x₀ + x₁
        b: DVector::from_vec(vec![2.0]),               // ... ≤ 2
    };

    // 2. Choose an inner unconstrained solver. The barrier objective is +∞
    //    outside the feasible set, so the inner line search must reject such
    //    steps; Armijo backtracking does. (Strong-Wolfe searches or momentum
    //    can breach the barrier; see the `BarrierMethod` docs.)
    let inner = GradientDescent::with_line_search(Backtracking::new());

    // 3. Wrap it in the barrier method. The builder calls below are all
    //    defaults, shown explicitly for the tour.
    let solver = BarrierMethod::with_inner_solver(
        inner.with_absolute_gradient_l2_tolerance(1e-8),
    )
    .mu0(1.0) // initial barrier weight μ
    .with_reduction(10.0) // μ ← μ / 10 each outer iteration
    .with_absolute_phase_one_gap_tolerance(1e-8) // classify an empty strict interior
    .with_absolute_duality_gap_tolerance(1e-8) // stop once the duality gap m·μ ≤ tol
    .with_inner_max_iter(50); // budget per inner barrier solve (the cost lever)

    // 4. The start may be infeasible. Here (2,2) violates x₀+x₁≤2; Phase I
    //    finds a strict point, and Phase II continues to the constrained optimum.
    let x0 = PointState::new(DVector::from_vec(vec![2.0, 2.0]));

    // 5. Drive it with the usual `Executor`. `max_iter` is only an outer
    //    safety net; convergence comes from the gap test inside the solver.
    let result = Executor::new(problem, solver, x0)
        .max_iter(50)
        .run()
        .unwrap();

    // 6. Inspect the result.
    let x = result.param();
    println!(
        "reason = {:?}, optimum ≈ ({:.5}, {:.5}), f = {:.5}",
        result.report.code(),
        x[0],
        x[1],
        result.current_record().unwrap().cost.unwrap(),
    );

    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    assert!((x[0] - 1.0).abs() < 1e-4 && (x[1] - 1.0).abs() < 1e-4);
}

#[path = "support/backend_aliases.rs"]
mod backend_aliases;
