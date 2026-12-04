//! Public-API integration tests for the COBYLA solver.
//!
//! Exercises [`Cobyla`] through the framework: [`Executor`] over a
//! [`SelectedState`], with framework termination (`MaxEvaluations`,
//! [`RhoTolerance`]) and a problem carrying nonlinear inequality constraints via
//! [`NonlinearInequalityConstraints`]. These confirm the public wiring:
//! init/next_iter, the constraint evaluation + folding into the merit, the V↔Vec
//! bridge, count mirroring, feasibility of the returned point, and the
//! convergence/budget/early-stop termination paths.
//!
//! The constraint trait is *function-valued* (no matrix carrier), so the
//! backend-generic tests need only the parameter vector to be the backend type;
//! they guard the support-matrix ✓ for nalgebra/ndarray/faer the same way
//! `lincoa_public.rs` does for the linear-constrained family.

use basin::{Cobyla, CostFunction, Executor, SelectedState, TerminationCode};

/// `min x0·x1` s.t. `x0² + x1² ≤ 1` on `Vec<f64>` (default features). The
/// constrained optimum is `F* = −1/2` on the unit circle.
struct Disk;

impl basin::Constraints for Disk {
    type Set = basin::ConstraintSet<
        basin::NoBounds,
        basin::NoLinearConstraints,
        basin::NonlinearBlocks<basin::NoNonlinearBlock, basin::NonlinearBlock>,
    >;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new().with_nonlinear_inequalities(1)
    }
}
impl CostFunction for Disk {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = std::convert::Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, std::convert::Infallible> {
        Ok(x[0] * x[1])
    }
}

impl basin::NonlinearInequalityValues for Disk {
    type Param = Vec<f64>;
    type Values = Vec<f64>;
    type Error = std::convert::Infallible;
    fn nonlinear_inequalities(
        &self,
        x: &Self::Param,
    ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>> {
        { Ok(vec![x[0] * x[0] + x[1] * x[1] - 1.0]) }
            .map_err(basin::ConstraintSolveError::Evaluation)
    }
}

#[test]
fn converges_to_disk_optimum() {
    let result = Executor::new(
        Disk,
        Cobyla::new()
            .with_initial_radius(0.5)
            .with_final_radius(1e-6),
        SelectedState::new(vec![1.0, 1.0]),
    )
    .max_evaluations(basin::EvaluationKind::Cost, 2000)
    .run_with_solver()
    .unwrap();

    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    assert!(
        (result.selected_record().unwrap().cost.unwrap() - (-0.5)).abs() < 1e-3,
        "f = {}",
        result.selected_record().unwrap().cost.unwrap()
    );
    // The returned point is feasible: x0² + x1² ≤ 1.
    let x = result.selected_record().unwrap().param;
    assert!(x[0] * x[0] + x[1] * x[1] <= 1.0 + 1e-6, "infeasible {x:?}");
    assert!(
        result.cost_evals() < 2000,
        "cost_evals = {}",
        result.cost_evals()
    );
}

#[test]
fn respects_cost_eval_budget() {
    let result = Executor::new(
        Disk,
        Cobyla::new()
            .with_initial_radius(0.5)
            .with_final_radius(1e-12),
        SelectedState::new(vec![1.0, 1.0]),
    )
    .max_evaluations(basin::EvaluationKind::Cost, 15)
    .run_with_solver()
    .unwrap();

    assert_eq!(result.report.code(), TerminationCode::MaxEvaluations);
    assert!(
        result.cost_evals() >= 15,
        "cost_evals = {}",
        result.cost_evals()
    );
}

#[test]
fn callback_errors_abort_immediately_during_initialization_and_steps() {
    use std::cell::Cell;

    #[derive(Debug, PartialEq)]
    struct CallbackError(bool, usize);
    struct FallibleDisk<'a> {
        costs: &'a Cell<usize>,
        constraints: &'a Cell<usize>,
        fail_constraint: bool,
        fail_at: usize,
    }

    impl basin::Constraints for FallibleDisk<'_> {
        type Set = basin::ConstraintSet<
            basin::NoBounds,
            basin::NoLinearConstraints,
            basin::NonlinearBlocks<
                basin::NoNonlinearBlock,
                basin::NonlinearBlock,
            >,
        >;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new().with_nonlinear_inequalities(1)
        }
    }
    impl CostFunction for FallibleDisk<'_> {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = CallbackError;
        fn cost(&self, x: &Vec<f64>) -> Result<f64, Self::Error> {
            let call = self.costs.get();
            self.costs.set(call + 1);
            if !self.fail_constraint && call == self.fail_at {
                Err(CallbackError(false, call))
            } else {
                Ok(x[0] * x[1])
            }
        }
    }
    impl basin::NonlinearInequalityValues for FallibleDisk<'_> {
        type Param = Vec<f64>;
        type Values = Vec<f64>;
        type Error = CallbackError;
        fn nonlinear_inequalities(
            &self,
            x: &Self::Param,
        ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>>
        {
            {
                let call = self.constraints.get();
                self.constraints.set(call + 1);
                if self.fail_constraint && call == self.fail_at {
                    Err(CallbackError(true, call))
                } else {
                    Ok(vec![x[0] * x[0] + x[1] * x[1] - 1.0])
                }
            }
            .map_err(basin::ConstraintSolveError::Evaluation)
        }
    }

    for fail_constraint in [false, true] {
        for fail_at in 0..16 {
            let costs = Cell::new(0);
            let constraints = Cell::new(0);
            let result = Executor::from_start(
                FallibleDisk {
                    costs: &costs,
                    constraints: &constraints,
                    fail_constraint,
                    fail_at,
                },
                Cobyla::new()
                    .with_initial_radius(0.5)
                    .with_final_radius(1e-12),
                vec![1.0, 1.0],
            )
            .max_iter(1000)
            .run_with_solver();
            assert!(
                matches!(result, Err(basin::ConstraintSolveError::Evaluation(e)) if e == CallbackError(fail_constraint, fail_at))
            );
            assert_eq!(costs.get(), fail_at + 1);
            assert_eq!(
                constraints.get(),
                fail_at + usize::from(fail_constraint)
            );
        }
    }
}

#[test]
fn projected_callbacks_retain_their_hard_budget_and_box_feasibility() {
    use std::{cell::Cell, convert::Infallible};

    struct GuardedBox<'a> {
        calls: &'a Cell<u64>,
        projected: &'a Cell<u64>,
        budget: u64,
    }

    impl basin::Constraints for GuardedBox<'_> {
        type Set = basin::ConstraintSet<
            basin::NoBounds,
            basin::NoLinearConstraints,
            basin::NonlinearBlocks<
                basin::NoNonlinearBlock,
                basin::NonlinearBlock,
            >,
        >;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new().with_nonlinear_inequalities(2)
        }
    }
    impl CostFunction for GuardedBox<'_> {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = Infallible;
        fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
            if self.calls.get() == self.budget {
                return Ok(f64::INFINITY);
            }
            self.calls.set(self.calls.get() + 1);
            let projected = x[0].clamp(-1.0, 1.0);
            if x[0] != projected {
                self.projected.set(self.projected.get() + 1);
            }
            Ok((projected - 2.0).powi(2))
        }
    }
    impl basin::NonlinearInequalityValues for GuardedBox<'_> {
        type Param = Vec<f64>;
        type Values = Vec<f64>;
        type Error = Infallible;
        fn nonlinear_inequalities(
            &self,
            x: &Self::Param,
        ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>>
        {
            { Ok(vec![-1.0 - x[0], x[0] - 1.0]) }
                .map_err(basin::ConstraintSolveError::Evaluation)
        }
    }

    for budget in [1, 2, 3, 5, 8] {
        let calls = Cell::new(0);
        let projected = Cell::new(0);
        let result = Executor::from_start(
            GuardedBox {
                calls: &calls,
                projected: &projected,
                budget,
            },
            Cobyla::new()
                .with_initial_radius(0.5)
                .with_final_radius(1e-12),
            vec![1.0],
        )
        .max_iter(1000)
        .max_evaluations(basin::EvaluationKind::Cost, budget)
        .run_with_solver()
        .unwrap();
        assert_eq!(calls.get(), budget);
        assert_eq!(result.report.code(), TerminationCode::MaxEvaluations);
        assert!(
            result.selected_record().unwrap().param[0].abs()
                <= 1.0 + f64::EPSILON.sqrt()
        );
        assert!(
            (result.selected_record().unwrap().cost.unwrap() - 1.0).abs()
                < 1e-12
        );
        if budget >= 2 {
            assert!(projected.get() > 0);
        }
    }
}

#[test]
fn rho_tolerance_stops_early() {
    let result = Executor::new(
        Disk,
        (Cobyla::new()
            .with_initial_radius(0.5)
            .with_final_radius(1e-12))
        .with_absolute_radius_tolerance(1e-3),
        SelectedState::new(vec![1.0, 1.0]),
    )
    .max_evaluations(basin::EvaluationKind::Cost, 5000)
    .run_with_solver()
    .unwrap();

    assert_eq!(result.report.code(), TerminationCode::RhoTolerance);
    assert!(
        result.solver.rho().unwrap() <= 1e-3,
        "rho = {}",
        result.solver.rho().unwrap()
    );
}

/// Backend-generic: drive COBYLA on nalgebra `DVector`. Guards the
/// support-matrix ✓ for nalgebra; the param vector must satisfy
/// `VectorLen + Index + IndexMut`.
#[cfg(feature = "nalgebra_all")]
#[test]
fn backend_generic_nalgebra() {
    use crate::backend_aliases::nalgebra::DVector;

    struct Disk;

    impl basin::Constraints for Disk {
        type Set = basin::ConstraintSet<
            basin::NoBounds,
            basin::NoLinearConstraints,
            basin::NonlinearBlocks<
                basin::NoNonlinearBlock,
                basin::NonlinearBlock,
            >,
        >;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new().with_nonlinear_inequalities(1)
        }
    }
    impl CostFunction for Disk {
        type Param = DVector<f64>;
        type Output = f64;
        type Error = std::convert::Infallible;
        fn cost(
            &self,
            x: &DVector<f64>,
        ) -> Result<f64, std::convert::Infallible> {
            Ok(x[0] * x[1])
        }
    }
    impl basin::NonlinearInequalityValues for Disk {
        type Param = DVector<f64>;
        type Values = DVector<f64>;
        type Error = std::convert::Infallible;
        fn nonlinear_inequalities(
            &self,
            x: &Self::Param,
        ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>>
        {
            { Ok(DVector::from_vec(vec![x[0] * x[0] + x[1] * x[1] - 1.0])) }
                .map_err(basin::ConstraintSolveError::Evaluation)
        }
    }

    let result = Executor::new(
        Disk,
        Cobyla::new()
            .with_initial_radius(0.5)
            .with_final_radius(1e-6),
        SelectedState::new(DVector::from_vec(vec![1.0, 1.0])),
    )
    .max_evaluations(basin::EvaluationKind::Cost, 2000)
    .run_with_solver()
    .unwrap();

    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    assert!(
        (result.selected_record().unwrap().cost.unwrap() - (-0.5)).abs() < 1e-3,
        "f = {}",
        result.selected_record().unwrap().cost.unwrap()
    );
    let x = result.selected_record().unwrap().param;
    assert!(x[0] * x[0] + x[1] * x[1] <= 1.0 + 1e-6, "infeasible {x:?}");
}

/// Backend-generic: drive COBYLA on ndarray `Array1`. Guards the
/// support-matrix ✓ for ndarray.
#[cfg(feature = "ndarray_all")]
#[test]
fn backend_generic_ndarray() {
    use crate::backend_aliases::ndarray::Array1;

    struct Disk;

    impl basin::Constraints for Disk {
        type Set = basin::ConstraintSet<
            basin::NoBounds,
            basin::NoLinearConstraints,
            basin::NonlinearBlocks<
                basin::NoNonlinearBlock,
                basin::NonlinearBlock,
            >,
        >;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new().with_nonlinear_inequalities(1)
        }
    }
    impl CostFunction for Disk {
        type Param = Array1<f64>;
        type Output = f64;
        type Error = std::convert::Infallible;
        fn cost(
            &self,
            x: &Array1<f64>,
        ) -> Result<f64, std::convert::Infallible> {
            Ok(x[0] * x[1])
        }
    }
    impl basin::NonlinearInequalityValues for Disk {
        type Param = Array1<f64>;
        type Values = Array1<f64>;
        type Error = std::convert::Infallible;
        fn nonlinear_inequalities(
            &self,
            x: &Self::Param,
        ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>>
        {
            { Ok(Array1::from_vec(vec![x[0] * x[0] + x[1] * x[1] - 1.0])) }
                .map_err(basin::ConstraintSolveError::Evaluation)
        }
    }

    let result = Executor::new(
        Disk,
        Cobyla::new()
            .with_initial_radius(0.5)
            .with_final_radius(1e-6),
        SelectedState::new(Array1::from_vec(vec![1.0, 1.0])),
    )
    .max_evaluations(basin::EvaluationKind::Cost, 2000)
    .run_with_solver()
    .unwrap();

    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    assert!(
        (result.selected_record().unwrap().cost.unwrap() - (-0.5)).abs() < 1e-3,
        "f = {}",
        result.selected_record().unwrap().cost.unwrap()
    );
    let x = result.selected_record().unwrap().param;
    assert!(x[0] * x[0] + x[1] * x[1] <= 1.0 + 1e-6, "infeasible {x:?}");
}

/// Backend-generic: drive COBYLA on faer `Col`. Guards the support-matrix ✓ for
/// faer.
#[cfg(feature = "faer_all")]
#[test]
fn backend_generic_faer() {
    use crate::backend_aliases::faer::Col;

    struct Disk;

    impl basin::Constraints for Disk {
        type Set = basin::ConstraintSet<
            basin::NoBounds,
            basin::NoLinearConstraints,
            basin::NonlinearBlocks<
                basin::NoNonlinearBlock,
                basin::NonlinearBlock,
            >,
        >;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new().with_nonlinear_inequalities(1)
        }
    }
    impl CostFunction for Disk {
        type Param = Col<f64>;
        type Output = f64;
        type Error = std::convert::Infallible;
        fn cost(&self, x: &Col<f64>) -> Result<f64, std::convert::Infallible> {
            Ok(x[0] * x[1])
        }
    }
    impl basin::NonlinearInequalityValues for Disk {
        type Param = Col<f64>;
        type Values = Col<f64>;
        type Error = std::convert::Infallible;
        fn nonlinear_inequalities(
            &self,
            x: &Self::Param,
        ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>>
        {
            {
                let c = x[0] * x[0] + x[1] * x[1] - 1.0;
                Ok(Col::from_fn(1, |_| c))
            }
            .map_err(basin::ConstraintSolveError::Evaluation)
        }
    }

    let result = Executor::new(
        Disk,
        Cobyla::new()
            .with_initial_radius(0.5)
            .with_final_radius(1e-6),
        SelectedState::new(Col::from_fn(2, |_| 1.0)),
    )
    .max_evaluations(basin::EvaluationKind::Cost, 2000)
    .run_with_solver()
    .unwrap();

    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    assert!(
        (result.selected_record().unwrap().cost.unwrap() - (-0.5)).abs() < 1e-3,
        "f = {}",
        result.selected_record().unwrap().cost.unwrap()
    );
    let x = result.selected_record().unwrap().param;
    assert!(x[0] * x[0] + x[1] * x[1] <= 1.0 + 1e-6, "infeasible {x:?}");
}

#[path = "support/backend_aliases.rs"]
mod backend_aliases;

#[test]
fn reused_solver_resizes_scratch_and_keeps_best_snapshot_independent() {
    use basin::{Problem, Solver, State};
    use std::convert::Infallible;

    struct Sphere(usize);

    impl basin::Constraints for Sphere {
        type Set = basin::ConstraintSet<
            basin::NoBounds,
            basin::NoLinearConstraints,
            basin::NonlinearBlocks<
                basin::NoNonlinearBlock,
                basin::NonlinearBlock,
            >,
        >;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new().with_nonlinear_inequalities(self.0)
        }
    }
    impl CostFunction for Sphere {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = Infallible;
        fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
            Ok(x.iter().map(|v| v * v).sum())
        }
    }
    impl basin::NonlinearInequalityValues for Sphere {
        type Param = Vec<f64>;
        type Values = Vec<f64>;
        type Error = Infallible;
        fn nonlinear_inequalities(
            &self,
            x: &Self::Param,
        ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>>
        {
            { Ok((0..self.0).map(|i| x[i % x.len()] - 4.0).collect()) }
                .map_err(basin::ConstraintSolveError::Evaluation)
        }
    }

    let mut solver = Cobyla::new()
        .with_initial_radius(0.5)
        .with_final_radius(1e-6);
    for (n, m) in [(2, 3), (5, 0), (1, 2), (3, 1)] {
        let mut problem = Problem::new(Sphere(m));
        let mut state = SelectedState::new(vec![1.0; n]);
        assert!(solver.init(&mut problem, &mut state).unwrap().is_ready());
        state.publish_selection();
        let snapshot = state.selected_record().unwrap().param.clone();
        let snapshot_cost = state.selected_record().unwrap().cost.unwrap();
        // Solver callbacks reuse their own parameter buffer. The selected
        // snapshot remains unchanged until the executor publishes the boundary.
        let (_, _) = solver
            .next_iter(&mut problem, &mut state)
            .unwrap()
            .into_parts();
        assert_eq!(state.selected_record().unwrap().param, &snapshot);
        assert_eq!(
            state.selected_record().unwrap().cost.unwrap(),
            snapshot_cost
        );
        assert_eq!(state.param().len(), n);
        state.publish_selection();
        assert_eq!(state.selected_record().unwrap().param, state.param());
        assert_eq!(
            state.selected_record().unwrap().cost.unwrap(),
            state.current_record().unwrap().cost.unwrap()
        );
    }
}
