//! COBYLA's selected progress, callback accounting, and model lifetime.

use basin::CountsMirror as _;
use basin::{
    ApplicationStop, CancellationToken, Cobyla, Convergence,
    ConvergenceCriterion, ConvergenceTest, CostFunction, EvaluationKind,
    Executor, Problem, RunControl, SelectedState, Solver, SolverInit,
    SolverStep, State, StepOutcome, Termination, TerminationCode,
    TerminationStage, ViolationMeasure, ViolationTransformation,
    WithConvergenceCheck, run_loop_with_control, run_loop_with_solver_stop,
};
use std::cell::RefCell;
use std::convert::Infallible;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

struct LowerBound;

impl basin::Constraints for LowerBound {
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
impl CostFunction for LowerBound {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(x.iter().map(|x| x * x).sum())
    }
}
impl basin::NonlinearInequalityValues for LowerBound {
    type Param = Vec<f64>;
    type Values = Vec<f64>;
    type Error = Infallible;
    fn nonlinear_inequalities(
        &self,
        x: &Self::Param,
    ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>> {
        { Ok(vec![1.0 - x[0]]) }
            .map_err(basin::ConstraintSolveError::Evaluation)
    }
}

#[test]
fn fresh_run_resets_iteration_history() {
    let prior = Executor::from_start(LowerBound, Cobyla::new(), vec![0.0, 0.0])
        .max_iter(4)
        .run_with_solver()
        .unwrap();
    assert_eq!(prior.iter(), 4);
    let fresh = Executor::new(LowerBound, prior.solver, prior.state)
        .max_iter(0)
        .run_with_solver()
        .unwrap();
    assert_eq!(fresh.iter(), 0);
    assert_eq!(fresh.counts.cost_evals, 3);
}

#[test]
fn inequality_callbacks_are_constraint_value_evaluations() {
    let mut problem = Problem::new(LowerBound);
    let mut solver = Cobyla::new();
    assert!(
        solver
            .init(&mut problem, &mut SelectedState::new(vec![0.0, 0.0]))
            .unwrap()
            .is_ready()
    );
    assert_eq!(problem.counts().cost_evals, 3);
    assert_eq!(problem.counts().constraint_value_evals, 3);
    assert_eq!(problem.counts().residual_evals, 0);
}

#[test]
fn selection_preserves_feasibility_and_stamps_only_changes() {
    let mut stepper = Executor::from_start(
        LowerBound,
        Cobyla::new()
            .with_initial_radius(0.1)
            .with_feasible_trial_tolerance(f64::EPSILON.sqrt()),
        vec![0.0, 0.0],
    )
    .require_evaluated_state()
    .max_iter(100)
    .into_stepper()
    .unwrap();
    assert!(stepper.solver().best_feasible_trial().is_none());
    let initial_cost = stepper.state().current_record().unwrap().cost.unwrap();
    let mut unchanged = 0;
    while stepper.finished().is_none() {
        let previous = stepper.state().clone();
        stepper.step().unwrap();
        let state = stepper.state();
        let (x, cost, violation) = state.current().unwrap();
        assert_eq!(cost, x.iter().map(|x| x * x).sum::<f64>());
        assert_eq!(violation.value, (1.0 - x[0]).max(0.0));
        assert_eq!(state.current(), state.best());
        assert_eq!(state.counts(), stepper.counts());
        assert_eq!(state.cost_evals(), state.counts().cost_evals);
        assert_eq!(
            state.counts().constraint_value_evals,
            state.counts().cost_evals
        );
        if state.current() == previous.current() {
            unchanged += 1;
            assert_eq!(
                state.selected_record().unwrap().iter,
                previous.selected_record().unwrap().iter
            );
            assert_eq!(state.best_counts(), previous.best_counts());
        } else {
            assert_eq!(state.selected_record().unwrap().iter, state.iter());
            assert_eq!(state.best_counts(), Some(state.counts()));
        }
    }
    assert!(unchanged > 0);
    assert!(
        stepper.state().current_record().unwrap().cost.unwrap() > initial_cost
    );
    assert!(stepper.state().current().unwrap().2.value < 1e-8);
    let (param, cost, violation) =
        stepper.solver().best_feasible_trial().unwrap();
    assert_eq!(cost, param.iter().map(|x| x * x).sum::<f64>());
    assert_eq!(violation.value, (1.0 - param[0]).max(0.0));
    assert!(violation.value <= f64::EPSILON.sqrt());
}

#[test]
fn feasible_trial_can_differ_from_filter_selection_at_a_radius_stop() {
    let radius = f64::EPSILON.sqrt() / 4.0;
    let start = 1.0 - radius;
    let solver = || {
        Cobyla::new()
            .with_initial_radius(radius)
            .with_final_radius(radius / 10.0)
            .with_absolute_radius_tolerance(radius)
    };
    let run = |solver| {
        Executor::from_start(LowerBound, solver, vec![start])
            .run_with_solver()
            .unwrap()
    };

    let untracked = run(solver());
    let strict = run(solver().with_feasible_trial_tolerance(0.0));
    assert!(untracked.solver.best_feasible_trial().is_none());
    let Termination::Converged(evidence) = &strict.report.termination else {
        panic!("expected a radius stop, got {:?}", strict.report);
    };
    assert_eq!(evidence.criteria()[0].test, ConvergenceTest::Radius);
    assert_eq!(strict.iter(), 0);
    assert_eq!(strict.state, untracked.state);
    assert_eq!(strict.counts, untracked.counts);
    assert_eq!(strict.report, untracked.report);
    assert_eq!(strict.counts.cost_evals, 2);
    assert_eq!(strict.counts.constraint_value_evals, 2);

    let (selected, _, violation) = strict.state.best().unwrap();
    assert_eq!(selected.as_slice(), &[start]);
    assert_eq!(violation.value, radius);
    let relaxed = run(solver().with_feasible_trial_tolerance(radius));
    let (relaxed_trial, _, violation) =
        relaxed.solver.best_feasible_trial().unwrap();
    assert_eq!(relaxed_trial, selected);
    assert_eq!(violation.value, radius);

    let (feasible, cost, violation) =
        strict.solver.best_feasible_trial().unwrap();
    assert_eq!(feasible.as_slice(), &[1.0]);
    assert_eq!(cost, 1.0);
    assert_eq!(violation.value, 0.0);
    assert_eq!(*violation.measure(), ViolationMeasure::LInf);
    assert_eq!(
        *violation.transformation(),
        ViolationTransformation::Identity
    );

    #[cfg(feature = "serde")]
    {
        let strict_bytes = postcard::to_allocvec(&strict.solver).unwrap();
        assert_eq!(
            strict_bytes,
            postcard::to_allocvec(&untracked.solver).unwrap()
        );
        let restored: Cobyla<Vec<f64>> =
            postcard::from_bytes(&strict_bytes).unwrap();
        assert!(restored.best_feasible_trial().is_none());
    }

    let resumed = Executor::resume_from_checkpoint(
        LowerBound,
        strict.into_checkpoint().unwrap(),
    )
    .run_with_solver()
    .unwrap();
    assert_eq!(resumed.counts, untracked.counts);
    assert_eq!(
        resumed.solver.best_feasible_trial().unwrap().0.as_slice(),
        &[1.0]
    );

    let fresh =
        Executor::from_start(LowerBound, resumed.solver, vec![start, 1.0])
            .run_with_solver()
            .unwrap();
    let (param, cost, _) = fresh.solver.best_feasible_trial().unwrap();
    assert_eq!(param.as_slice(), &[1.0, 1.0]);
    assert_eq!(cost, 2.0);
}

#[test]
fn fresh_runs_rebuild_the_model_for_new_dimensions() {
    let prior = Executor::from_start(LowerBound, Cobyla::new(), vec![0.0; 2])
        .max_iter(6)
        .run_with_solver()
        .unwrap();
    let restarted = Executor::new(
        LowerBound,
        prior.solver,
        SelectedState::new(vec![0.0; 3]),
    )
    .max_iter(15)
    .run_with_solver()
    .unwrap();
    let expected =
        Executor::from_start(LowerBound, Cobyla::new(), vec![0.0; 3])
            .max_iter(15)
            .run_with_solver()
            .unwrap();
    assert_eq!(restarted.state, expected.state);
    assert_eq!(restarted.counts, expected.counts);
    assert_eq!(restarted.solver.rho(), expected.solver.rho());
}

#[test]
fn owned_checkpoints_preserve_filter_and_radius_history() {
    let make = || {
        Executor::from_start(
            LowerBound,
            Cobyla::new()
                .with_initial_radius(0.1)
                .with_final_radius(1e-12),
            vec![0.0; 2],
        )
    };
    let expected = make().max_iter(30).run_with_solver().unwrap();
    for split in [0, 1, 7, 19, 29] {
        let checkpoint = make()
            .max_iter(split)
            .run_with_solver()
            .unwrap()
            .into_checkpoint()
            .unwrap();
        let resumed = Executor::resume_from_checkpoint(LowerBound, checkpoint)
            .require_evaluated_state()
            .max_iter(30)
            .run_with_solver()
            .unwrap();
        assert_eq!(resumed.state, expected.state, "split at {split}");
        assert_eq!(resumed.counts, expected.counts);
        assert_eq!(resumed.solver.rho(), expected.solver.rho());
    }
}

#[test]
fn radius_stop_samples_only_new_resolutions() {
    let make = || {
        Executor::from_start(
            LowerBound,
            Cobyla::new().with_initial_radius(0.1),
            vec![0.0; 2],
        )
    };
    let sample = |state: &SelectedState<Vec<f64>>, rho| {
        (
            state.iter(),
            rho,
            state.current_record().unwrap().cost,
            *state.counts(),
        )
    };
    let mut reference = make().into_stepper().unwrap();
    let initial_radius = reference.solver().rho().unwrap();
    let mut expected = vec![sample(reference.state(), initial_radius)];
    let mut unchanged = 0;
    while let StepOutcome::Continue = reference.step().unwrap() {
        let rho = reference.solver().rho().unwrap();
        if expected.last().unwrap().1 == rho {
            unchanged += 1;
        } else {
            expected.push(sample(reference.state(), rho));
        }
    }
    assert!(unchanged > 0);
    assert!(expected.len() > 2);

    let samples = Rc::new(RefCell::new(Vec::new()));
    let capture = Rc::clone(&samples);
    let mut previous_radius = None;
    let result = make()
        .into_local()
        .stop_when_solver(move |state, solver| {
            let rho = solver.rho()?;
            if previous_radius.replace(rho) != Some(rho) {
                capture.borrow_mut().push(sample(state, rho));
            }
            None
        })
        .run()
        .unwrap();
    assert_eq!(*samples.borrow(), expected);
    assert_eq!(&result.state, reference.state());
    assert_eq!(&result.counts, reference.counts());
    assert_eq!(Some(&result.report), reference.finished());

    let first_change = expected[1];
    let stopped = make()
        .stop_when_solver(move |state, solver| {
            let rho = solver.rho()?;
            (rho != initial_radius).then(|| {
                assert_eq!(sample(state, rho), first_change);
                ApplicationStop::new("radius changed")
            })
        })
        .run()
        .unwrap();
    assert_eq!(
        stopped.report.termination,
        Termination::Application(ApplicationStop::new("radius changed"))
    );
    assert_eq!(stopped.report.stage, TerminationStage::Boundary);
    assert_eq!(stopped.iter(), first_change.0);
    assert_eq!(stopped.counts, first_change.3);
}

#[test]
fn solver_stops_run_in_order_after_controls_and_before_solver_convergence() {
    let make = || {
        Executor::from_start(
            LowerBound,
            Cobyla::new().with_absolute_radius_tolerance(1.0),
            vec![0.0; 2],
        )
    };
    let skipped = |_: &SelectedState<Vec<f64>>, _: &Cobyla<Vec<f64>>| {
        panic!("a higher-priority stop should skip the solver callback")
    };
    let cancelled = CancellationToken::new();
    cancelled.cancel();
    for (result, code) in [
        (
            make()
                .with_cancellation_token(cancelled)
                .stop_when_solver(skipped)
                .run()
                .unwrap(),
            TerminationCode::Cancelled,
        ),
        (
            make()
                .max_evaluations(EvaluationKind::Cost, 3)
                .stop_when_solver(skipped)
                .run()
                .unwrap(),
            TerminationCode::MaxEvaluations,
        ),
    ] {
        assert_eq!(result.report.termination.code(), code);
    }
    let result = make()
        .stop_when_solver(skipped)
        .stop_when(|_| Some(ApplicationStop::new("state")))
        .run()
        .unwrap();
    assert_eq!(
        result.report.termination,
        Termination::Application(ApplicationStop::new("state"))
    );

    let order = Arc::new(Mutex::new(Vec::new()));
    let first = Arc::clone(&order);
    let second = Arc::clone(&order);
    let result = make()
        .stop_when_solver(move |_, _| {
            first.lock().unwrap().push(1);
            None
        })
        .stop_when_solver(move |_, _| {
            second.lock().unwrap().push(2);
            Some(ApplicationStop::new("radius"))
        })
        .into_local()
        .stop_when_solver(skipped)
        .run()
        .unwrap();
    assert_eq!(*order.lock().unwrap(), [1, 2]);
    assert_eq!(
        result.report.termination,
        Termination::Application(ApplicationStop::new("radius"))
    );
    assert_eq!(result.report.stage, TerminationStage::Boundary);
    assert_eq!(result.iter(), 0);
    assert_eq!(result.counts.cost_evals, 3);
}

#[test]
fn borrowed_solver_stop_matches_owned_stop_at_radius_reduction() {
    let make = || Cobyla::new().with_initial_radius(0.1);
    let seed = || SelectedState::new(vec![0.0, 0.37]);
    let stop = |solver: &Cobyla<Vec<f64>>| {
        (solver.rho()? < 0.1).then(|| ApplicationStop::new("radius changed"))
    };
    let expected = Executor::new(LowerBound, make(), seed())
        .stop_when_solver(move |_, solver| stop(solver))
        .run()
        .unwrap();
    assert_eq!(
        expected.report.termination.code(),
        TerminationCode::UserRequested
    );

    let mut last_checked = None;
    let mut problem = Problem::new(LowerBound);
    let mut solver = make();
    let mut control = RunControl::new();
    let actual = run_loop_with_solver_stop(
        &mut problem,
        seed(),
        &mut solver,
        &mut control,
        |state, solver| {
            last_checked = Some(state.iter());
            stop(solver)
        },
    )
    .unwrap();
    assert_eq!(actual.report, expected.report);
    assert_eq!(actual.counts, expected.counts);
    assert_eq!(actual.state, expected.state);
    assert_eq!(last_checked, Some(expected.iter()));

    let mut state_check = None;
    let mut control = control.into_scoped().stop_when(|state| {
        state_check = Some(state.iter());
        Some(ApplicationStop::new("state first"))
    });
    let stopped = run_loop_with_solver_stop(
        &mut problem,
        seed(),
        &mut solver,
        &mut control,
        |_, _| panic!("the state check already stopped the run"),
    )
    .unwrap();
    assert_eq!(
        stopped.report.termination,
        Termination::Application(ApplicationStop::new("state first"))
    );
    drop(control);
    assert_eq!(state_check, Some(0));
}

// EGObox compares feasible objective values at successive radius reductions
// and requires strict improvement before applying its objective tolerance.
#[derive(Default)]
struct RadiusStageCheck {
    radius: Option<f64>,
    cost: Option<f64>,
}

impl RadiusStageCheck {
    fn check(
        &mut self,
        solver: &Cobyla<Vec<f64>>,
        state: &SelectedState<Vec<f64>>,
        tolerance: f64,
    ) -> Option<Convergence<f64>> {
        let rho = solver.rho()?;
        if self
            .radius
            .replace(rho)
            .is_none_or(|previous| rho >= previous)
        {
            return None;
        }
        let (_, current, violation) = state.current()?;
        if !current.is_finite() || violation.value > 0.0 {
            return None;
        }
        let previous = self.cost.replace(current)?;
        let change = previous - current;
        let scale = (previous.abs() + current.abs()) / 2.0;
        let bound = tolerance * scale;
        (change > 0.0 && change < bound).then(|| {
            Convergence::new(ConvergenceCriterion::upper_bound(
                ConvergenceTest::RelativeCostChange,
                change,
                bound,
                tolerance,
                Some(scale),
            ))
        })
    }
}

struct CobylaWithTolerance<'a> {
    solver: &'a mut Cobyla<Vec<f64>>,
    history: RadiusStageCheck,
    tolerance: f64,
}

impl Solver<LowerBound, SelectedState<Vec<f64>>> for CobylaWithTolerance<'_> {
    type Error = basin::ConstraintSolveError<Infallible>;

    fn init(
        &mut self,
        problem: &mut Problem<LowerBound>,
        state: &mut SelectedState<Vec<f64>>,
    ) -> Result<SolverInit, Self::Error> {
        self.solver.init(problem, state)
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<LowerBound>,
        state: &mut SelectedState<Vec<f64>>,
    ) -> Result<SolverStep, Self::Error> {
        self.solver.next_iter(problem, state)
    }

    fn check_convergence(
        &mut self,
        problem: &Problem<LowerBound>,
        state: &SelectedState<Vec<f64>>,
    ) -> Option<Termination> {
        self.solver.check_convergence(problem, state).or_else(|| {
            self.history
                .check(self.solver, state, self.tolerance)
                .map(Termination::Converged)
        })
    }
}

#[test]
fn convergence_extension_matches_egobox_radius_stage_adapter() {
    let tolerance = 0.01;
    let make = || Cobyla::new().with_initial_radius(0.1);
    let seed = || SelectedState::new(vec![0.0, 0.37]);
    let mut reference = make();
    let expected = run_loop_with_control(
        &mut Problem::new(LowerBound),
        seed(),
        &mut CobylaWithTolerance {
            solver: &mut reference,
            history: RadiusStageCheck::default(),
            tolerance,
        },
        &mut RunControl::new(),
    )
    .unwrap();
    let Termination::Converged(evidence) = &expected.report.termination else {
        panic!("expected convergence, got {:?}", expected.report);
    };
    assert_eq!(
        evidence.criteria()[0].test,
        ConvergenceTest::RelativeCostChange
    );
    assert_eq!(expected.report.stage, TerminationStage::Boundary);

    let tolerance = &tolerance;
    let mut solver = WithConvergenceCheck::new(make(), || {
        let mut history = RadiusStageCheck::default();
        move |solver: &Cobyla<Vec<f64>>, state: &SelectedState<Vec<f64>>| {
            history.check(solver, state, *tolerance)
        }
    });
    let mut problem = Problem::new(LowerBound);
    let mut control = RunControl::new();
    for _ in 0..2 {
        let actual = run_loop_with_control(
            &mut problem,
            seed(),
            &mut solver,
            &mut control,
        )
        .unwrap();
        assert_eq!(actual.report, expected.report);
        assert_eq!(actual.counts, expected.counts);
        assert_eq!(actual.state, expected.state);
        assert_eq!(solver.solver().rho(), reference.rho());
    }
}

#[test]
fn radius_stop_samples_the_restored_boundary_on_a_worker() {
    let result = Executor::from_start(
        LowerBound,
        Cobyla::new().with_initial_radius(0.1),
        vec![0.0; 2],
    )
    .max_iter(12)
    .run_with_solver()
    .unwrap();
    let expected = (result.iter(), result.solver.rho().unwrap(), result.counts);
    assert!(expected.1 < 0.1);
    let executor = Executor::resume_from_checkpoint(
        LowerBound,
        result.into_checkpoint().unwrap(),
    )
    .stop_when_solver(move |state, solver| {
        assert_eq!(
            (state.iter(), solver.rho().unwrap(), *state.counts()),
            expected
        );
        Some(ApplicationStop::new("restored"))
    });
    let resumed = std::thread::spawn(move || executor.run())
        .join()
        .unwrap()
        .unwrap();
    assert_eq!(
        resumed.report.termination,
        Termination::Application(ApplicationStop::new("restored"))
    );
    assert_eq!(resumed.iter(), expected.0);
    assert_eq!(resumed.counts, expected.2);
}

#[cfg(feature = "serde")]
#[test]
fn serde_accepts_a_parameter_type_without_a_default() {
    #[derive(serde::Serialize, serde::Deserialize)]
    struct Param;

    let bytes = postcard::to_allocvec(&Cobyla::<Param>::new()).unwrap();
    let solver: Cobyla<Param> = postcard::from_bytes(&bytes).unwrap();
    assert!(solver.best_feasible_trial().is_none());
}

#[cfg(feature = "serde")]
#[test]
fn serialized_checkpoints_preserve_every_model_buffer() {
    type Checkpoint =
        basin::Checkpoint<Cobyla<Vec<f64>>, SelectedState<Vec<f64>>>;
    let make = || {
        Executor::from_start(
            LowerBound,
            Cobyla::new()
                .with_initial_radius(0.1)
                .with_final_radius(1e-12)
                .with_feasible_trial_tolerance(f64::EPSILON.sqrt()),
            vec![0.0; 2],
        )
    };
    let expected = make().max_iter(30).run_with_solver().unwrap();
    let checkpoint = make()
        .max_iter(9)
        .run_with_solver()
        .unwrap()
        .into_checkpoint()
        .unwrap();
    assert!(checkpoint.solver().best_feasible_trial().is_some());
    let bytes = postcard::to_allocvec(&checkpoint).unwrap();
    let restored: Checkpoint = postcard::from_bytes(&bytes).unwrap();
    assert!(restored.solver().best_feasible_trial().is_none());
    let resumed = Executor::resume_from_checkpoint(LowerBound, restored)
        .max_iter(30)
        .run_with_solver()
        .unwrap();
    assert_eq!(resumed.state, expected.state);
    assert_eq!(resumed.counts, expected.counts);
    assert!(resumed.solver.best_feasible_trial().is_none());
    assert_eq!(
        postcard::to_allocvec(&resumed.solver).unwrap(),
        postcard::to_allocvec(&expected.solver).unwrap()
    );
    let fresh = Executor::new(
        LowerBound,
        resumed.solver,
        SelectedState::new(vec![0.0; 2]),
    )
    .max_iter(0)
    .run_with_solver()
    .unwrap();
    let initialized = make().max_iter(0).run_with_solver().unwrap();
    assert_eq!(fresh.state, initialized.state);
    assert_eq!(
        postcard::to_allocvec(&fresh.solver).unwrap(),
        postcard::to_allocvec(&initialized.solver).unwrap()
    );
}

#[test]
fn constraint_budget_uses_cumulative_counts_after_resume() {
    let make = || Executor::from_start(LowerBound, Cobyla::new(), vec![0.0; 2]);
    let checkpoint = make()
        .max_iter(0)
        .run_with_solver()
        .unwrap()
        .into_checkpoint()
        .unwrap();
    let kind = EvaluationKind::ConstraintValues;
    let fresh = make().max_evaluations(kind, 4).run().unwrap();
    let resumed = Executor::resume_from_checkpoint(LowerBound, checkpoint)
        .max_evaluations(kind, 4)
        .run()
        .unwrap();

    assert_eq!(resumed.counts, fresh.counts);
    assert_eq!(resumed.state, fresh.state);
    assert_eq!(resumed.state.counts(), &resumed.counts);
    assert_eq!(resumed.counts.constraint_value_evals, 4);
    assert_eq!(resumed.counts.cost_evals, 4);
    assert_eq!(
        resumed.report.termination,
        Termination::Limit(vec![basin::ExecutionLimit::Evaluations {
            kind,
            observed: 4,
            limit: 4,
        }])
    );
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum CallbackError {
    Inequality,
    Equality,
}

struct FullForm {
    failure: Option<CallbackError>,
}

impl basin::Constraints for FullForm {
    type Set = basin::ConstraintSet<
        basin::NoBounds,
        basin::NoLinearConstraints,
        basin::NonlinearBlocks<basin::NonlinearBlock, basin::NonlinearBlock>,
    >;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new()
            .with_nonlinear_equalities(1)
            .with_nonlinear_inequalities(1)
    }
}
impl CostFunction for FullForm {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = CallbackError;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, CallbackError> {
        Ok(x.iter().map(|x| x * x).sum())
    }
}
impl basin::NonlinearInequalityValues for FullForm {
    type Param = Vec<f64>;
    type Values = Vec<f64>;
    type Error = CallbackError;
    fn nonlinear_inequalities(
        &self,
        x: &Self::Param,
    ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>> {
        {
            if self.failure == Some(CallbackError::Inequality) {
                Err(CallbackError::Inequality)
            } else {
                Ok(vec![1.0 - x[0]])
            }
        }
        .map_err(basin::ConstraintSolveError::Evaluation)
    }
}
impl basin::NonlinearEqualityValues for FullForm {
    type Param = Vec<f64>;
    type Values = Vec<f64>;
    type Error = CallbackError;
    fn nonlinear_equalities(
        &self,
        x: &Self::Param,
    ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>> {
        {
            if self.failure == Some(CallbackError::Equality) {
                Err(CallbackError::Equality)
            } else {
                Ok(Some(vec![x[1]]))
            }
        }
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

#[test]
fn folded_callbacks_count_each_block_including_failure_attempts() {
    for failure in [
        None,
        Some(CallbackError::Inequality),
        Some(CallbackError::Equality),
    ] {
        let mut problem = Problem::new(FullForm { failure });
        let mut solver = Cobyla::new().with_feasible_trial_tolerance(0.0);
        let output =
            solver.init(&mut problem, &mut SelectedState::new(vec![0.0; 2]));
        match failure {
            None => {
                assert!(output.is_ok());
                assert_eq!(problem.counts().cost_evals, 3);
                assert_eq!(problem.counts().constraint_value_evals, 6);
            }
            Some(error) => {
                assert!(solver.best_feasible_trial().is_none());
                assert_eq!(
                    output.unwrap_err(),
                    basin::ConstraintSolveError::Evaluation(error)
                );
                assert_eq!(problem.counts().cost_evals, 1);
                assert_eq!(
                    problem.counts().constraint_value_evals,
                    if error == CallbackError::Inequality {
                        1
                    } else {
                        2
                    }
                );
            }
        }
    }
}

#[test]
fn published_records_keep_the_drivers_nonfinite_moderation() {
    struct CallbackValues {
        cost: f64,
        constraint: f64,
    }

    impl basin::Constraints for CallbackValues {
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
    impl CostFunction for CallbackValues {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = Infallible;
        fn cost(&self, _: &Vec<f64>) -> Result<f64, Infallible> {
            Ok(self.cost)
        }
    }
    impl basin::NonlinearInequalityValues for CallbackValues {
        type Param = Vec<f64>;
        type Values = Vec<f64>;
        type Error = Infallible;
        fn nonlinear_inequalities(
            &self,
            _: &Self::Param,
        ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>>
        {
            { Ok(vec![self.constraint]) }
                .map_err(basin::ConstraintSolveError::Evaluation)
        }
    }

    let limit = 2_f64.powi(100);
    for ((raw_cost, raw_constraint), (cost, violation), feasible_cost) in [
        ((f64::NAN, f64::NAN), (limit, limit), None),
        ((f64::INFINITY, f64::INFINITY), (limit, limit), None),
        ((f64::NEG_INFINITY, f64::NEG_INFINITY), (-limit, 0.0), None),
        ((0.0, f64::NEG_INFINITY), (0.0, 0.0), None),
        ((-2.0 * limit, 0.0), (-limit, 0.0), Some(-2.0 * limit)),
    ] {
        let result = Executor::from_start(
            CallbackValues {
                cost: raw_cost,
                constraint: raw_constraint,
            },
            Cobyla::new().with_feasible_trial_tolerance(0.0),
            vec![0.0; 2],
        )
        .require_evaluated_state()
        .max_iter(0)
        .run_with_solver()
        .unwrap();
        let (_, actual_cost, actual_violation) =
            result.state.current().unwrap();
        assert_eq!(actual_cost, cost);
        assert_eq!(actual_violation.value, violation);
        assert_eq!(result.state.current(), result.state.best());
        assert_eq!(result.state.best_counts(), Some(&result.counts));
        assert_eq!(
            result.solver.best_feasible_trial().map(|(_, cost, _)| cost),
            feasible_cost
        );
    }
}

#[test]
fn folded_checkpoints_preserve_constraint_counts_and_selected_records() {
    let problem = || FullForm { failure: None };
    let make = || {
        Executor::from_start(
            problem(),
            Cobyla::new().with_initial_radius(0.1),
            vec![0.0; 2],
        )
    };
    let expected = make().max_iter(25).run_with_solver().unwrap();
    let checkpoint = make()
        .max_iter(8)
        .run_with_solver()
        .unwrap()
        .into_checkpoint()
        .unwrap();
    let resumed = Executor::resume_from_checkpoint(problem(), checkpoint)
        .max_iter(25)
        .run_with_solver()
        .unwrap();
    assert_eq!(resumed.state, expected.state);
    assert_eq!(resumed.counts, expected.counts);
    assert_eq!(
        resumed.counts.constraint_value_evals,
        2 * resumed.counts.cost_evals
    );
}
