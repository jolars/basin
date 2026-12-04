//! Shared constrained first-order records and raw evaluation categories.

use basin::{ViolationMeasure, ViolationReport};

use basin::{
    CountsMirror, EvalCounts, GradientState, SelectedFirstOrderState, State,
};

#[test]
fn category_readers_do_not_fold_constraint_work() {
    let mut counts = EvalCounts::default();
    counts.cost_evals = 2;
    counts.gradient_evals = 3;
    counts.residual_evals = 5;
    counts.jacobian_evals = 7;
    counts.hessian_evals = 11;
    counts.hessian_product_evals = 13;
    let mut state = SelectedFirstOrderState::<Vec<f64>>::new(vec![0.0]);
    state.mirror(&counts);
    assert_eq!(state.cost_evals(), 2);
    assert_eq!(state.gradient_evals(), 3);
    assert_eq!(state.counts(), &counts);
}

#[test]
fn public_records_validate_dimensions_and_preserve_pending_selections() {
    let mut state = SelectedFirstOrderState::new(vec![0.0]);
    assert!(state.current().is_none());
    assert!(state.gradient().is_none());
    assert!(!state.select_current());
    state
        .replace(
            vec![0.0],
            0.0,
            vec![0.0],
            ViolationReport::new(1.0, ViolationMeasure::L1),
        )
        .unwrap();
    state.select_current();
    state.mirror(&{
        let mut counts = EvalCounts::default();
        counts.cost_evals = 1;
        counts.gradient_evals = 2;
        counts.residual_evals = 3;
        counts.jacobian_evals = 4;
        counts.hessian_evals = 5;
        counts.hessian_product_evals = 6;
        counts
    });
    state.publish_selection();
    state
        .replace(
            vec![1.0],
            1.0,
            vec![2.0],
            ViolationReport::new(0.0, ViolationMeasure::L1),
        )
        .unwrap();
    state.select_current();
    let unchanged = state.clone();
    let error = state
        .replace(
            vec![2.0],
            4.0,
            vec![],
            ViolationReport::new(1.0, ViolationMeasure::L1),
        )
        .unwrap_err();
    assert_eq!(error.param_len, 1);
    assert_eq!(error.gradient_len, 0);
    assert_eq!(state, unchanged);
    state
        .replace(
            vec![2.0],
            4.0,
            vec![4.0],
            ViolationReport::new(1.0, ViolationMeasure::L1),
        )
        .unwrap();
    state.increment_iter();
    let mut counts = EvalCounts::default();
    counts.cost_evals = 7;
    counts.gradient_evals = 8;
    counts.residual_evals = 9;
    counts.jacobian_evals = 10;
    counts.hessian_evals = 11;
    counts.hessian_product_evals = 12;
    state.mirror(&counts);
    state.publish_selection();
    assert_eq!(
        state.best(),
        Some((
            &vec![1.0],
            1.0,
            &ViolationReport::new(0.0, ViolationMeasure::L1)
        ))
    );
    assert_eq!(
        state.current(),
        Some((
            &vec![2.0],
            4.0,
            &vec![4.0],
            &ViolationReport::new(1.0, ViolationMeasure::L1)
        ))
    );
    assert_eq!(state.best_counts(), Some(&counts));
    assert_eq!(state.selected_record().unwrap().counts.cost_evals, 7);
    assert_eq!(state.best_gradient_evals(), 8);
    state.increment_iter();
    state.publish_selection();
    assert_eq!(state.selected_record().unwrap().iter, 1);
    state.reset();
    assert!(state.current().is_none());
    assert!(state.best().is_none());
    assert!(state.gradient().is_none());
    assert_eq!(state.param(), &vec![2.0]);
    assert_eq!(state.counts(), &EvalCounts::default());
}

struct Equality;

impl basin::Constraints for Equality {
    type Set = basin::ConstraintSet<
        basin::NoBounds,
        basin::NoLinearConstraints,
        basin::NonlinearBlocks<basin::NonlinearBlock, basin::NoNonlinearBlock>,
    >;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new().with_nonlinear_equalities(1)
    }
}
impl basin::CostFunction for Equality {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = std::convert::Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, Self::Error> {
        Ok(x.iter().map(|x| x * x).sum())
    }
}
impl basin::Gradient for Equality {
    type Gradient = Vec<f64>;
    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
        Ok(x.iter().map(|x| 2.0 * x).collect())
    }
}
impl basin::NonlinearEqualityValues for Equality {
    type Param = Vec<f64>;
    type Values = Vec<f64>;
    type Error = std::convert::Infallible;
    fn nonlinear_equalities(
        &self,
        x: &Self::Param,
    ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>> {
        { Ok(Some(vec![x[0] - 1.0])) }
            .map_err(basin::ConstraintSolveError::Evaluation)?
            .ok_or(basin::ConstraintSolveError::InvalidConstraints(
                basin::ConstraintError::DimensionMismatch {
                    block: basin::ConstraintBlock::NonlinearEqualities,
                    axis: basin::ConstraintAxis::Length,
                    expected: 1,
                    actual: 0,
                },
            ))
    }
}

impl basin::ConstraintJacobian for Equality {
    type Param = Vec<f64>;
    type Jacobian = basin::DenseMatrix;
    type Error = std::convert::Infallible;
    fn constraint_jacobian(
        &self,
        x: &Self::Param,
    ) -> Result<Self::Jacobian, basin::ConstraintSolveError<Self::Error>> {
        {
            let mut row = vec![0.0; x.len()];
            row[0] = 1.0;
            Ok(basin::DenseMatrix::from_row_slice(1, x.len(), &row))
        }
        .map_err(basin::ConstraintSolveError::Evaluation)
    }
}

#[test]
fn fresh_slsqp_rebuilds_diagnostics_and_reevaluates_progress() {
    use basin::{Executor, Slsqp};
    let used = Executor::from_start(Equality, Slsqp::new(), vec![0.0; 2])
        .max_iter(5)
        .run_with_solver()
        .unwrap();
    assert!(used.state.selected_record().unwrap().cost.unwrap() > 0.99);
    assert_eq!(used.state.current().unwrap().2, &vec![2.0, 0.0]);
    let mut state = used.state;
    state
        .replace(
            vec![0.0; 3],
            -100.0,
            vec![100.0; 3],
            ViolationReport::new(0.0, ViolationMeasure::L1),
        )
        .unwrap();
    let fresh = Executor::new(Equality, used.solver, state)
        .require_evaluated_state()
        .max_iter(0)
        .run_with_solver()
        .unwrap();
    assert_eq!(
        fresh.state.current(),
        Some((
            &vec![0.0; 3],
            0.0,
            &vec![0.0; 3],
            &ViolationReport::new(1.0, ViolationMeasure::L1)
                .with_transformation(
                    basin::ViolationTransformation::NonFiniteToInfinity
                )
        ))
    );
    assert_eq!(fresh.state.selected_record().unwrap().iter, 0);
    assert_eq!(fresh.iter(), 0);
    assert_eq!(fresh.state.counts(), &fresh.counts);
    assert_eq!(fresh.state.cost_evals(), 1);
    assert_eq!(fresh.state.gradient_evals(), 1);
    assert_eq!(fresh.solver.constraint_violation(), Some(1.0));
    assert_eq!(fresh.solver.failure(), None);
}

#[test]
fn qp_optimality_report_survives_repeated_boundary_checks() {
    use basin::{
        Executor, Measurement, Problem, Slsqp, Solver, Termination,
        TerminationStage,
    };

    let accuracy = 1e-8;
    let mut result = Executor::from_start(
        Equality,
        Slsqp::new().with_absolute_accuracy_tolerance(accuracy),
        vec![1.0, 0.0],
    )
    .run_with_solver()
    .unwrap();
    let expected = Termination::custom(
        "slsqp.qp_optimality",
        "The QP is consistent. Optimality = |g dot step| + sum |multiplier * residual|. Optimality and violation are each < accuracy, or exactly zero when accuracy is zero.",
        vec![
            Measurement {
                name: "optimality".into(),
                value: 0.0,
            },
            Measurement {
                name: "violation".into(),
                value: 0.0,
            },
            Measurement {
                name: "accuracy".into(),
                value: accuracy,
            },
        ],
    );
    assert_eq!(result.report.termination, expected);
    assert_eq!(result.report.stage, TerminationStage::Boundary);
    assert_eq!(result.report.iteration, 0);
    let problem = Problem::new(Equality);
    for _ in 0..2 {
        let stop = result.solver.check_convergence(&problem, &result.state);
        assert_eq!(stop.as_ref(), Some(&expected));
    }

    #[cfg(feature = "serde")]
    {
        let report = result.report.clone();
        let counts = result.counts;
        let point = result.state.param().clone();
        let checkpoint = result.into_checkpoint().unwrap();
        let bytes = postcard::to_allocvec(&checkpoint).unwrap();
        let rebuilt = Executor::resume_from_checkpoint(
            Equality,
            postcard::from_bytes::<
                basin::Checkpoint<
                    Slsqp<f64, Vec<f64>>,
                    SelectedFirstOrderState<Vec<f64>>,
                >,
            >(&bytes)
            .unwrap(),
        )
        .run()
        .unwrap();
        assert_eq!(rebuilt.report, report);
        assert_eq!(rebuilt.counts, counts);
        assert_eq!(rebuilt.state.param(), &point);
    }
}
