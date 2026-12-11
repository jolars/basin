use std::{cell::Cell, convert::Infallible};

use basin::{
    ApplicationStop, BoxBounds, ConstraintDescription, ConstraintSet,
    Constraints, CostFunction, EvaluatedCost, Executor, NelderMead, Problem,
    RunControl, SimplexProgress, SolisWets, Termination, TerminationCode,
    run_loop_with_control,
};

#[derive(Default)]
struct Linear {
    calls: Cell<u64>,
}

impl CostFunction for Linear {
    type Param = [f64; 2];
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &Self::Param) -> Result<f64, Self::Error> {
        assert!(x.iter().all(|v| (0.0..=1.0).contains(v)));
        self.calls.set(self.calls.get() + 1);
        Ok(5.0 * x[0] + 10.0 * x[1])
    }
}

impl Constraints for Linear {
    type Set = ConstraintSet<BoxBounds<[f64; 2]>>;

    fn constraints(
        &self,
    ) -> <Self::Set as ConstraintDescription>::Borrowed<'_> {
        ConstraintSet::new()
            .with_bounds(BoxBounds::new(Some(&[0.0; 2]), Some(&[1.0; 2])))
    }
}

fn simplex() -> SimplexProgress<[f64; 2]> {
    SimplexProgress::from_simplex(vec![[0.0; 2], [0.2, 0.0], [0.0, 0.2]])
}

fn strict_sd_control() -> RunControl<SimplexProgress<[f64; 2]>> {
    RunControl::new().max_iter(10).stop_when(
        |state: &SimplexProgress<[f64; 2]>| {
            let costs = state.costs();
            if costs.len() < 2
                || costs.iter().any(|c| !c.is_finite() || *c == f64::MAX)
            {
                return None;
            }
            let n = costs.len() as f64;
            let mean = costs.iter().sum::<f64>() / n;
            let variance =
                costs.iter().map(|c| (c - mean).powi(2)).sum::<f64>()
                    / (n - 1.0);
            (variance.sqrt() < 1.0)
                .then(|| ApplicationStop::new("strict_cost_sd"))
        },
    )
}

#[test]
fn projected_restart_preserves_the_strict_stop_and_saves_a_callback() {
    let make_solver = || {
        NelderMead::new()
            .with_absolute_simplex_size_tolerance(None)
            .with_relative_simplex_size_tolerance(None)
            .with_absolute_simplex_cost_tolerance(None)
            .with_relative_simplex_cost_tolerance(None)
            .projected()
    };
    let mut reference_problem = Problem::new(Linear::default());
    let reference = run_loop_with_control(
        &mut reference_problem,
        simplex(),
        &mut make_solver(),
        &mut strict_sd_control(),
    )
    .unwrap();
    // Initial costs 0, 1, 2 have sample SD exactly 1, so a strict stop takes a step.
    assert_eq!(reference.iter(), 1);
    assert!(
        matches!(&reference.report.termination, Termination::Application(stop) if stop.code == "strict_cost_sd")
    );

    let mut problem = Problem::new(Linear::default());
    let point = [0.0; 2];
    let probe = problem.cost(&point).unwrap();
    let mut solver =
        make_solver().with_initial_evaluation(EvaluatedCost::new(point, probe));
    let result = run_loop_with_control(
        &mut problem,
        simplex(),
        &mut solver,
        &mut strict_sd_control(),
    )
    .unwrap();

    assert_eq!(
        result.state.evaluated_vertices(),
        reference.state.evaluated_vertices()
    );
    assert_eq!(result.report, reference.report);
    assert_eq!(result.cost_evals() + 1, reference.cost_evals());
    assert_eq!(problem.counts().cost_evals, reference.cost_evals());
    assert_eq!(problem.inner().calls.get(), reference.cost_evals());

    let fresh = run_loop_with_control(
        &mut problem,
        simplex(),
        &mut solver,
        &mut strict_sd_control(),
    )
    .unwrap();
    assert_eq!(fresh.state, reference.state);
    assert_eq!(fresh.report, reference.report);
}

#[test]
fn projected_solver_matches_the_vertex_that_would_reach_the_callback() {
    let run = |evaluation| {
        Executor::new(
            Linear::default(),
            NelderMead::new()
                .projected()
                .with_initial_evaluation(evaluation),
            SimplexProgress::from_simplex(vec![
                [-0.5, 0.0],
                [0.2, 0.0],
                [0.0, 0.2],
            ]),
        )
        .max_iter(0)
        .run()
        .unwrap()
    };
    let matching = run(EvaluatedCost::new([0.0; 2], 0.0));
    assert_eq!(matching.cost_evals(), 2);
    let clipped = run(EvaluatedCost::new([-0.5, 0.0], -2.5));
    assert_eq!(clipped.cost_evals(), 3);
    assert_eq!(
        matching.state.evaluated_vertices(),
        clipped.state.evaluated_vertices()
    );
    // Matching a different vertex cannot move the point/cost pair before sorting.
    assert_eq!(run(EvaluatedCost::new([0.2, 0.0], 1.0)).cost_evals(), 3);
    assert_eq!(
        run(EvaluatedCost::new([0.0; 2], f64::INFINITY)).cost_evals(),
        3
    );
}

struct SignedCost;

impl CostFunction for SignedCost {
    type Param = Vec<f32>;
    type Output = f32;
    type Error = Infallible;

    fn cost(&self, x: &Self::Param) -> Result<f32, Self::Error> {
        Ok(if x[0].is_sign_negative() { 1.0 } else { 2.0 })
    }
}

#[test]
fn solis_wets_matches_signed_zero_and_dimension_at_the_starting_point() {
    let run = |evaluation| {
        Executor::from_start(
            SignedCost,
            SolisWets::new(17).with_initial_evaluation(evaluation),
            vec![-0.0],
        )
        .max_iter(0)
        .run()
        .unwrap()
    };
    let matching = run(EvaluatedCost::new(vec![-0.0], 1.0));
    assert_eq!(matching.cost_evals(), 0);
    assert_eq!(matching.current_record().unwrap().cost, Some(1.0));
    for (point, cost) in [(vec![0.0], 2.0), (vec![-0.0, 0.0], 1.0)] {
        let mismatch = run(EvaluatedCost::new(point, cost));
        assert_eq!(mismatch.cost_evals(), 1);
        assert_eq!(mismatch.current_record().unwrap().cost, Some(1.0));
    }
}

#[test]
fn solis_wets_checkpoint_keeps_the_trajectory_and_callback_counts() {
    let start = || vec![1.0];
    let reference =
        Executor::from_start(SignedCost, SolisWets::new(17), start())
            .max_iter(8)
            .run()
            .unwrap();
    let checkpoint = Executor::from_start(
        SignedCost,
        SolisWets::new(17)
            .with_initial_evaluation(EvaluatedCost::new(start(), 2.0)),
        start(),
    )
    .max_iter(2)
    .run_with_solver()
    .unwrap()
    .into_checkpoint()
    .unwrap();
    #[cfg(feature = "serde")]
    let checkpoint = postcard::from_bytes::<
        basin::Checkpoint<
            basin::WithInitialEvaluation<
                SolisWets<Vec<f32>, f32>,
                EvaluatedCost<Vec<f32>, f32>,
            >,
            basin::PointState<Vec<f32>, f32>,
        >,
    >(&postcard::to_allocvec(&checkpoint).unwrap())
    .unwrap();
    let resumed = Executor::resume_from_checkpoint(SignedCost, checkpoint)
        .max_iter(8)
        .run()
        .unwrap();
    assert_eq!(resumed.param(), reference.param());
    assert_eq!(
        resumed.current_record().unwrap().cost,
        reference.current_record().unwrap().cost
    );
    assert_eq!(resumed.report, reference.report);
    assert_eq!(resumed.cost_evals() + 1, reference.cost_evals());
}

#[test]
fn unbounded_nelder_mead_only_reuses_the_first_vertex() {
    let result = Executor::new(
        SignedCost,
        NelderMead::new()
            .with_initial_evaluation(EvaluatedCost::new(vec![-0.0], 1.0)),
        SimplexProgress::from_simplex(vec![vec![-0.0], vec![-0.0]]),
    )
    .max_iter(0)
    .run()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::MaxIter);
    assert_eq!(result.cost_evals(), 1);
    assert_eq!(result.state.costs(), &[1.0, 1.0]);
}

#[test]
fn callback_error_consumes_the_supplied_evaluation() {
    struct FailOnce(Cell<bool>);

    impl CostFunction for FailOnce {
        type Param = [f64; 1];
        type Output = f64;
        type Error = &'static str;

        fn cost(&self, x: &Self::Param) -> Result<f64, Self::Error> {
            if x[0] == 1.0 && self.0.replace(false) {
                return Err("failed at the second vertex");
            }
            Ok(x[0])
        }
    }

    let mut problem = Problem::new(FailOnce(Cell::new(true)));
    let point = [0.0];
    let cost = problem.cost(&point).unwrap();
    let mut solver = NelderMead::new()
        .with_initial_evaluation(EvaluatedCost::new(point, cost));
    let seed = || SimplexProgress::from_simplex(vec![point, [1.0]]);
    let mut control = RunControl::new().max_iter(0);
    let result =
        run_loop_with_control(&mut problem, seed(), &mut solver, &mut control);
    assert!(matches!(result, Err("failed at the second vertex")));
    assert_eq!(problem.counts().cost_evals, 2);

    let retry =
        run_loop_with_control(&mut problem, seed(), &mut solver, &mut control)
            .unwrap();
    assert_eq!(retry.cost_evals(), 2);
    assert_eq!(retry.state.costs(), &[0.0, 1.0]);
    assert_eq!(problem.counts().cost_evals, 4);
}
