//! Opt-in recovery of published progress after a callback declines more work.

use std::{
    cell::RefCell,
    rc::Rc,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

use basin::{
    ApplicationStop, BasinHopping, BoxBounds, CallbackStop,
    CallbackStopOutcome, CheckpointSink, ConstraintDescription, ConstraintSet,
    ConstraintSolveError, Constraints, CostFunction, De, EvalCounts,
    EvaluationKind, Executor, FirstOrderState, Gradient, Lbfgs, Lbfgsb,
    ObservationEvent, ObserverMode, PointState, PopulationProgress, Problem,
    RunControl, Solver, SolverInit, SolverStep, State, Termination,
    TerminationStage, run_loop_with_callback_stop,
};

fn callback_stop<S: State, Progress>(
    outcome: CallbackStopOutcome<S, Progress>,
) -> CallbackStop<Progress, S::Float> {
    let CallbackStopOutcome::CallbackStopped(stop) = outcome else {
        panic!("expected a callback stop");
    };
    stop
}

#[derive(Debug, PartialEq, Eq)]
enum CallbackError {
    WorkLimit,
    Failed,
}

fn classify(error: &CallbackError) -> Option<ApplicationStop> {
    (*error == CallbackError::WorkLimit)
        .then(|| ApplicationStop::new("work_limit"))
}

fn classify_bounded(
    error: &ConstraintSolveError<CallbackError>,
) -> Option<ApplicationStop> {
    match error {
        ConstraintSolveError::Evaluation(error) => classify(error),
        _ => None,
    }
}

struct Rosenbrock {
    limit: usize,
    work: AtomicUsize,
    fail: bool,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl Rosenbrock {
    fn limited(limit: usize) -> Self {
        Self {
            limit,
            work: AtomicUsize::new(0),
            fail: false,
            lower: vec![-5.0; 2],
            upper: vec![5.0; 2],
        }
    }

    fn reserve_work(&self) -> Result<(), CallbackError> {
        self.work
            .fetch_update(Relaxed, Relaxed, |work| {
                (work < self.limit).then(|| work + 1)
            })
            .map_err(|_| CallbackError::WorkLimit)?;
        if self.fail {
            return Err(CallbackError::Failed);
        }
        Ok(())
    }

    fn value(x: &[f64]) -> f64 {
        (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2)
    }

    fn derivative(x: &[f64]) -> Vec<f64> {
        let residual = x[1] - x[0].powi(2);
        vec![
            2.0 * (x[0] - 1.0) - 400.0 * x[0] * residual,
            200.0 * residual,
        ]
    }
}

impl Constraints for Rosenbrock {
    type Set = ConstraintSet<BoxBounds<Vec<f64>>>;

    fn constraints(
        &self,
    ) -> <Self::Set as ConstraintDescription>::Borrowed<'_> {
        ConstraintSet::new()
            .with_bounds(BoxBounds::new(Some(&self.lower), Some(&self.upper)))
    }
}

impl CostFunction for Rosenbrock {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = CallbackError;

    fn cost(&self, x: &Vec<f64>) -> Result<f64, CallbackError> {
        self.reserve_work()?;
        Ok(Self::value(x))
    }
}

impl Gradient for Rosenbrock {
    type Gradient = Vec<f64>;

    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, CallbackError> {
        self.reserve_work()?;
        Ok(Self::derivative(x))
    }

    fn cost_and_gradient(
        &self,
        x: &Vec<f64>,
    ) -> Result<(f64, Vec<f64>), CallbackError> {
        self.reserve_work()?;
        Ok((Self::value(x), Self::derivative(x)))
    }
}

#[test]
fn fused_limit_during_initialization_or_line_search() {
    let start = vec![-1.2, 1.0];
    for limit in 0..=2 {
        let problem = Rosenbrock::limited(limit);
        let outcome = Executor::new(
            &problem,
            Lbfgsb::new(),
            FirstOrderState::new(start.clone()),
        )
        .require_evaluated_state()
        .run_with_callback_stop(Clone::clone, classify_bounded)
        .unwrap();
        let stop = callback_stop(outcome);

        assert_eq!(problem.work.load(Relaxed), limit);
        assert_eq!(stop.counts.cost_evals, limit as u64 + 1);
        assert_eq!(stop.counts.gradient_evals, limit as u64 + 1);
        assert_eq!(
            stop.report.termination,
            Termination::Application(ApplicationStop::new("work_limit"))
        );
        assert_eq!(stop.report.iteration, 0);
        if limit == 0 {
            assert_eq!(
                stop.report.stage,
                TerminationStage::Initialization { resumable: false }
            );
            assert!(stop.progress.is_none());
        } else {
            assert_eq!(
                stop.report.stage,
                TerminationStage::Step { completed: false }
            );
            let progress = stop.progress.unwrap();
            let (point, cost, gradient) = progress.current().unwrap();
            assert_eq!(point, &start);
            assert_eq!(cost, Rosenbrock::value(&start));
            assert_eq!(gradient, &Rosenbrock::derivative(&start));
            assert_eq!(progress.counts().cost_evals, 1);
            assert_eq!(
                progress.selected_record().unwrap().counts.cost_evals,
                1
            );
        }
    }
}

#[test]
fn unrelated_callback_errors_still_abort() {
    let mut problem = Problem::new(Rosenbrock {
        fail: true,
        ..Rosenbrock::limited(1)
    });
    let Err(error) = run_loop_with_callback_stop(
        &mut problem,
        FirstOrderState::new(vec![-1.2, 1.0]),
        &mut Lbfgsb::new(),
        &mut RunControl::new(),
        Clone::clone,
        classify_bounded,
    ) else {
        panic!("expected a callback error");
    };
    assert_eq!(
        error,
        ConstraintSolveError::Evaluation(CallbackError::Failed)
    );
    assert_eq!(problem.counts().cost_evals, 1);
    assert_eq!(problem.counts().gradient_evals, 1);
}

#[test]
fn inner_refusal_returns_the_published_outer_progress() {
    let start = vec![-1.2, 1.0];
    let mut problem = Problem::new(Rosenbrock::limited(1));
    problem.counts_mut().cost_evals = 3;
    let mut solver = BasinHopping::new(Lbfgs::new(), 73).with_inner_max_iter(0);
    let outcome = run_loop_with_callback_stop(
        &mut problem,
        PointState::new(start.clone()),
        &mut solver,
        &mut RunControl::new(),
        |state| {
            let (point, cost) = state.current().unwrap();
            (point.clone(), cost, *state.counts())
        },
        classify,
    )
    .unwrap();
    let stop = callback_stop(outcome);

    assert_eq!(problem.inner().work.load(Relaxed), 1);
    assert_eq!(stop.counts.cost_evals, 2);
    assert_eq!(stop.counts.gradient_evals, 2);
    assert_eq!(problem.counts().cost_evals, 5);
    assert_eq!(
        stop.report.stage,
        TerminationStage::Step { completed: false }
    );
    let (point, cost, counts) = stop.progress.unwrap();
    assert_eq!(cost, Rosenbrock::value(&start));
    assert_eq!(point, start);
    assert_eq!(counts.cost_evals, 1);
}

#[test]
fn refusal_preserves_progress_published_during_a_partial_step() {
    struct Partial;

    impl Solver<Rosenbrock, PointState<Vec<f64>>> for Partial {
        type Error = CallbackError;

        fn init(
            &mut self,
            problem: &mut Problem<Rosenbrock>,
            state: &mut PointState<Vec<f64>>,
        ) -> Result<SolverInit, Self::Error> {
            let point = state.param().clone();
            let cost = problem.cost(&point)?;
            state.replace(point, cost);
            Ok(SolverInit::Ready)
        }

        fn next_iter(
            &mut self,
            problem: &mut Problem<Rosenbrock>,
            state: &mut PointState<Vec<f64>>,
        ) -> Result<SolverStep, Self::Error> {
            let point = vec![1.0, 1.0];
            let cost = problem.cost(&point)?;
            state.replace(point, cost);
            Ok(SolverStep::partial())
        }
    }

    struct Checkpoints(Rc<RefCell<Vec<u64>>>);

    impl CheckpointSink<Partial, PointState<Vec<f64>>> for Checkpoints {
        fn save(
            &mut self,
            _: &Partial,
            _: &PointState<Vec<f64>>,
            counts: &EvalCounts,
        ) {
            self.0.borrow_mut().push(counts.cost_evals);
        }
    }

    let checkpoints = Rc::new(RefCell::new(Vec::new()));
    let events = Rc::new(RefCell::new(Vec::new()));
    let observed = events.clone();
    let outcome = Executor::new(
        Rosenbrock::limited(2),
        Partial,
        PointState::new(vec![-1.2, 1.0]),
    )
    .require_evaluated_state()
    .into_local()
    .checkpoint_with(
        Checkpoints(checkpoints.clone()),
        ObserverMode::SelectionChanged,
    )
    .observe_solver(
        move |state, _, event| {
            observed.borrow_mut().push((
                state.counts().cost_evals,
                matches!(event, ObservationEvent::Final(_)),
            ))
        },
        ObserverMode::SelectionChanged,
    )
    .run_with_callback_stop(Clone::clone, classify)
    .unwrap();
    let stop = callback_stop(outcome);

    assert_eq!(stop.report.iteration, 0);
    assert_eq!(stop.counts.cost_evals, 3);
    let progress = stop.progress.unwrap();
    assert_eq!(progress.current(), Some((&vec![1.0, 1.0], 0.0)));
    assert_eq!(progress.counts().cost_evals, 2);
    let selected = progress.selected_record().unwrap();
    assert_eq!(selected.iter, 0);
    assert_eq!(selected.counts.cost_evals, 2);
    assert_eq!(*checkpoints.borrow(), [1, 2]);
    assert_eq!(*events.borrow(), [(1, false), (1, false), (2, false)]);
}

fn assert_batch_stop<So>(mut solver: So)
where
    So: Solver<
            Rosenbrock,
            PopulationProgress<Vec<f64>>,
            Error = ConstraintSolveError<CallbackError>,
        >,
{
    let mut problem = Problem::new(Rosenbrock::limited(5));
    let outcome = run_loop_with_callback_stop(
        &mut problem,
        PopulationProgress::empty(),
        &mut solver,
        &mut RunControl::new(),
        Clone::clone,
        classify_bounded,
    )
    .unwrap();
    let stop = callback_stop(outcome);

    assert_eq!(problem.inner().work.load(Relaxed), 5);
    assert_eq!(stop.counts.cost_evals, 8);
    assert_eq!(
        stop.report.stage,
        TerminationStage::Step { completed: false }
    );
    let progress = stop.progress.unwrap();
    assert_eq!(progress.iter(), 0);
    assert_eq!(progress.counts().cost_evals, 4);
    for (x, &cost) in progress.candidates().iter().zip(progress.costs()) {
        assert_eq!(cost, Rosenbrock::value(x));
    }
}

#[test]
fn serial_batches_charge_submissions_and_retain_the_previous_generation() {
    assert_batch_stop(De::new(73).with_pop_size(4));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_batches_reserve_application_work_before_starting_it() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        assert_batch_stop(
            De::new(73).with_pop_size(4).with_parallel_evaluation(),
        )
    });
}

#[test]
fn boundary_budget_still_allows_initialization_to_exceed_it() {
    let problem = Rosenbrock::limited(10);
    let outcome = Executor::new(
        &problem,
        De::new(73).with_pop_size(4),
        PopulationProgress::empty(),
    )
    .max_evaluations(EvaluationKind::Cost, 1)
    .run_with_callback_stop(
        |_| panic!("a boundary stop must not capture progress"),
        classify_bounded,
    )
    .unwrap();

    let CallbackStopOutcome::Finished(result) = outcome else {
        panic!("expected a boundary-budget stop");
    };
    assert_eq!(result.report.stage, TerminationStage::Boundary);
    assert!(matches!(result.report.termination, Termination::Limit(_)));
    assert_eq!(result.counts.cost_evals, 4);
    assert_eq!(problem.work.load(Relaxed), 4);
}

#[test]
fn resumed_run_can_return_progress_from_its_checkpoint() {
    let state = FirstOrderState::new(vec![-1.2, 1.0]);
    let first = Executor::new(Rosenbrock::limited(1), Lbfgsb::new(), state)
        .max_iter(0)
        .run_with_solver()
        .unwrap();
    let expected = first.state.clone();
    let checkpoint = first.into_checkpoint().unwrap();
    let outcome =
        Executor::resume_from_checkpoint(Rosenbrock::limited(0), checkpoint)
            .run_with_callback_stop(Clone::clone, classify_bounded)
            .unwrap();
    let stop = callback_stop(outcome);
    assert_eq!(stop.progress, Some(expected));
    assert_eq!(stop.counts.cost_evals, 2);
    assert_eq!(stop.counts.gradient_evals, 2);
}
