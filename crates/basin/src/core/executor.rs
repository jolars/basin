//! Iteration driver. The high-level entry point is [`Executor`];
//! [`Stepper`] exposes one-iteration-at-a-time control, and [`run_loop_with_control`]
//! is the borrowed-problem variant used by composed solvers.
//!
//! # Canonical iteration ordering
//!
//! [`Executor::run`] (and the equivalent [`Stepper`]/[`run_loop_with_control`]
//! paths) drive the solver through this exact sequence, and every
//! contract elsewhere in the framework cross-links here:
//!
//! 1. Convergence history resets, then [`Solver::init`] is called **once**. The
//!    executor publishes the initialized state and counts. A stop from `init`
//!    ends the run at [`TerminationStage::Initialization`] before cancellation,
//!    execution controls, or convergence checks.
//! 2. Then, repeatedly, before each [`Solver::next_iter`] call
//!    (including the first):
//!    1. An executor-attached [`CancellationToken`] is checked, when
//!       configured. Cancellation stops the run with
//!       [`Termination::Cancelled`]. The borrowed [`run_loop_with_control`] path
//!       has no attached token and skips this step.
//!    2. Execution controls check iteration, evaluation budgets, elapsed time,
//!       target cost, improvement stall, and acceptance stall, followed by
//!       state-based application hooks in registration order. See [`RunControl`].
//!    3. Solver-aware application hooks check the published state and solver.
//!       Register them with [`Executor::stop_when_solver`] or pass one to
//!       [`run_loop_with_solver_stop`].
//!    4. [`Solver::check_convergence`] evaluates solver-owned convergence.
//!       The first stop ends the run.
//! 3. If nothing fired, [`Solver::next_iter`] returns a [`SolverStep`]. The
//!    executor publishes counts and coherent progress, increments the iteration
//!    counter when `completed` is true, and updates the incumbent.
//! 4. A step with `termination` stops with a report tagged
//!    [`TerminationStage::Step`]. Otherwise execution returns to step 2.
//!
//! Because checks happen *before* iter 0, an already-optimal initial
//! point exits immediately with the corresponding reason rather than
//! taking one redundant step.
//!
//! With [`Executor::require_evaluated_state`], each successful `init` or
//! `next_iter` return is checked for a complete record before bookkeeping or
//! observation, including initialization and mid-step stops. Restored
//! checkpoints are also validated before observation. Missing records panic as
//! solver contract violations. Hard problem errors bypass publication and
//! validation.
//!
//! [`Executor::resume_from_checkpoint`] restores the solver, state, and
//! evaluation counters from a [`Checkpoint`] and skips `init`.
//! Capture a checkpoint with [`Stepper::into_checkpoint`] on a paused run or
//! [`OptimizationResultWithSolver::into_checkpoint`] after
//! [`Executor::run_with_solver`].

use crate::core::checkpoint::{Checkpoint, CheckpointSink};
use crate::core::convergence::NativeConvergenceTest;
use crate::core::observer::{
    ObservationEvent, Observe, ObserveSolver, ObserverMode, SolverCallback,
    StateObserver,
};
use crate::core::problem::{EvalCounts, Problem};
use crate::core::run_control::{
    HookMode, LocalHooks, RunControl, ScopedHooks, SendHooks, StopCallback,
    StoreObserver, StoreSink, StoreSolverStop, StoreStop,
};
use crate::core::solver::{Solver, SolverInit};
use crate::core::state::{CountsMirror, State};
use crate::core::termination::{
    ApplicationStop, Termination, TerminationReport, TerminationStage,
};
use crate::{Scalar, SolverStep};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// Shared, one-shot signal for stopping an [`Executor`] between iterations.
///
/// Clones refer to the same lock-free flag, so a UI or worker thread can keep
/// one handle while the executor owns another. Calling [`cancel`](Self::cancel)
/// is idempotent; a token cannot be reset.
///
/// Cancellation is cooperative. The executor checks before each top-level
/// iteration, starting at iteration zero after successful initialization
/// that returns a ready state. For cancellation during a problem evaluation,
/// return a typed error from the problem method.
///
/// # Example
///
/// ```
/// use basin::CancellationToken;
///
/// let token = CancellationToken::new();
/// let cancel_handle = token.clone();
/// assert!(!token.is_cancelled());
///
/// cancel_handle.cancel();
/// assert!(token.is_cancelled());
/// ```
#[derive(Clone, Debug, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    /// Create a token in the active (not cancelled) state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation. Calling this more than once has no further
    /// effect.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// Whether cancellation has been requested through this token or any of
    /// its clones.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

/// Outcome of an optimization run.
///
/// Owns the final progress, authoritative evaluation counts, and stopping report.
/// Delegates progress and iteration readers to the underlying state so
/// callers don't need to import `State` for the common reads.
/// Use [`Executor::run_with_solver`] to retain the final solver as well
/// in an [`OptimizationResultWithSolver`].
/// Construct results with [`Self::new`]; destructuring patterns must include `..`.
#[non_exhaustive]
pub struct OptimizationResult<S: State> {
    /// Authoritative evaluation counts in this run's scope.
    pub counts: EvalCounts,
    /// Final solver state at termination.
    pub state: S,
    /// Why the executor stopped.
    pub report: TerminationReport<S::Float>,
}

impl<S: State> OptimizationResult<S> {
    /// Borrow the final published point and its available evaluations.
    pub fn current_record(
        &self,
    ) -> Option<crate::CurrentRef<'_, S::Param, S::Float>> {
        self.state.current_record()
    }

    /// Borrow the selected point and its original publication metadata.
    pub fn selected_record(
        &self,
    ) -> Option<crate::SelectedRef<'_, S::Param, S::Float>> {
        self.state.selected_record()
    }

    /// Construct a result from final progress, authoritative counts, and a report.
    pub fn new(
        state: S,
        counts: EvalCounts,
        report: TerminationReport<S::Float>,
    ) -> Self {
        Self {
            state,
            counts,
            report,
        }
    }

    /// Final iterate.
    pub fn param(&self) -> &S::Param {
        self.state.param()
    }

    /// Number of fully completed iterations.
    pub fn iter(&self) -> u64 {
        self.state.iter()
    }

    /// Cost-function requests recorded in this run's authoritative counts.
    pub fn cost_evals(&self) -> u64 {
        self.counts.cost_evals
    }

    /// Consume the result and return the final state.
    pub fn into_state(self) -> S {
        self.state
    }
}

/// Outcome of an optimization run that retains the final solver by ownership.
///
/// Returned by [`Executor::run_with_solver`] and
/// [`Stepper::run_to_end_with_solver`]. The solver retains its final model,
/// history, and other evolving machinery. Neither it nor the state needs to
/// implement `Clone` or serialization.
///
/// Convenience readers use the same semantics as [`OptimizationResult`].
/// [`counts`](Self::counts) always contains the authoritative per-category counters.
/// Construct results with [`Self::new`]; destructuring patterns must include `..`.
#[non_exhaustive]
pub struct OptimizationResultWithSolver<S: State, So> {
    /// Final solver state at termination.
    pub state: S,
    /// Final solver, including its evolving machinery and convergence history.
    pub solver: So,
    /// Authoritative evaluation counters, including counts restored on resume.
    pub counts: EvalCounts,
    /// Why the executor stopped.
    pub report: TerminationReport<S::Float>,
    checkpointable: bool,
}

impl<S: State, So> OptimizationResultWithSolver<S, So> {
    /// Borrow the final published point and its available evaluations.
    pub fn current_record(
        &self,
    ) -> Option<crate::CurrentRef<'_, S::Param, S::Float>> {
        self.state.current_record()
    }

    /// Borrow the selected point and its original publication metadata.
    pub fn selected_record(
        &self,
    ) -> Option<crate::SelectedRef<'_, S::Param, S::Float>> {
        self.state.selected_record()
    }

    /// Construct a result that also owns the final solver.
    pub fn new(
        state: S,
        solver: So,
        counts: EvalCounts,
        report: TerminationReport<S::Float>,
    ) -> Self {
        Self {
            state,
            solver,
            counts,
            checkpointable: report.stage.permits_checkpoint(),
            report,
        }
    }

    /// Native criteria from this stopping event, without consulting retained
    /// solver history. Shared and native criteria can both appear in a report.
    pub fn native_convergence_tests(&self) -> Vec<NativeConvergenceTest> {
        self.report.termination.native_convergence_tests()
    }
}

impl<S: State, So> OptimizationResultWithSolver<S, So> {
    /// Consume the result and return the final state, dropping the solver.
    pub fn into_state(self) -> S {
        self.state
    }

    /// Consume the result and retain ordinary progress and its stop reason.
    ///
    /// Drops the solver while preserving the report and authoritative counts.
    pub fn into_result(self) -> OptimizationResult<S> {
        OptimizationResult::new(self.state, self.counts, self.report)
    }

    /// Whether this result supports exact checkpoint continuation.
    pub fn can_checkpoint(&self) -> bool {
        self.checkpointable
    }

    /// Consume the result into a checkpoint for exact continuation.
    ///
    /// Moves the solver and state without cloning or serialization and
    /// discards the termination reason. Pass the checkpoint to
    /// [`Executor::resume_from_checkpoint`] with the same problem and newly
    /// configured execution policy to continue from this boundary. Returns
    /// `None` if initialization stopped before the solver was ready to step.
    /// Use [`Self::can_checkpoint`] to check before consuming the result.
    pub fn into_checkpoint(self) -> Option<Checkpoint<So, S>> {
        self.can_checkpoint().then(|| {
            Checkpoint::from_parts(self.solver, self.state, self.counts)
        })
    }
}

impl<S: State, So> OptimizationResultWithSolver<S, So> {
    /// Final iterate.
    pub fn param(&self) -> &S::Param {
        self.state.param()
    }

    /// Number of fully completed iterations.
    pub fn iter(&self) -> u64 {
        self.state.iter()
    }

    /// Cost-function requests recorded in this run's authoritative counts.
    pub fn cost_evals(&self) -> u64 {
        self.counts.cost_evals
    }
}

/// Outcome from a run that opted into recognizing callback stop errors.
#[non_exhaustive]
pub enum CallbackStopOutcome<S: State, Progress> {
    /// The solver finished through its usual termination path.
    Finished(OptimizationResult<S>),
    /// The driver recognized a callback error as an application stop.
    CallbackStopped(CallbackStop<Progress, S::Float>),
}

/// Progress and request counts after a recognized callback stop.
///
/// A solver may have changed its working state before the callback returned.
/// To continue exactly, resume from a checkpoint saved before the interruption.
#[non_exhaustive]
pub struct CallbackStop<Progress, F: Scalar = f64> {
    /// Snapshot of the last published progress, captured before the interrupted
    /// step. This is `None` when a callback interrupted initialization.
    pub progress: Option<Progress>,
    /// Raw request counts through the interruption, including failed attempts.
    /// Borrowed runs report the difference from their counts at entry.
    pub counts: EvalCounts,
    /// Application stop reason, stage, and completed iteration count.
    pub report: TerminationReport<F>,
}

/// Outcome of a single [`Stepper::step`] call.
///
/// `Stopped` carries the same [`TerminationReport`] the executor would
/// have returned. After `Stopped` is returned once, subsequent calls to
/// `step` keep returning the same `Stopped(reason)` so callers don't
/// have to track whether they're done.
#[derive(Debug, Clone, PartialEq)]
pub enum StepOutcome<F: Scalar = f64> {
    /// Execution may continue after this step's publication. Read the state
    /// iteration count to distinguish completed iterations from partial steps.
    Continue,
    /// Termination fired with the given reason. Subsequent
    /// [`Stepper::step`] calls keep returning this same outcome.
    Stopped(TerminationReport<F>),
}

impl<F: Scalar> StepOutcome<F> {
    /// Borrow the report when this step stopped the run.
    pub fn report(&self) -> Option<&TerminationReport<F>> {
        match self {
            Self::Continue => None,
            Self::Stopped(report) => Some(report),
        }
    }
}

type Observers<S, So, H> =
    Vec<(Box<<H as HookMode>::Observer<S, So>>, ObserverMode)>;
type CheckpointSinks<S, So, H> =
    Vec<(Box<<H as HookMode>::Sink<S, So>>, ObserverMode)>;
type SolverStops<S, So, H> = Vec<Box<<H as HookMode>::SolverStop<S, So>>>;

/// Drive a solver one iteration at a time.
///
/// Owns the problem, state, solver, and execution controls, runs
/// `solver.init` exactly once on construction, and exposes
/// [`step`](Self::step)/[`run_to_end`](Self::run_to_end) so callers can
/// interleave their own work between iterations: recording trajectories,
/// animating from a UI, pausing on a button press, evaluating a custom
/// budget, etc.
///
/// [`Executor::run`] is `self.into_stepper().run_to_end()`; the stepper
/// is the building block, the executor is the convenience wrapper.
///
/// Initialization callbacks run on the thread that calls
/// [`Executor::into_stepper`]. When a `Send` stepper moves to another thread,
/// subsequent callbacks run on the thread driving it. Move the executor
/// before calling `into_stepper` to run every callback on the same worker.
///
/// # Example
///
/// ```ignore
/// let solver = solver.with_absolute_gradient_l2_tolerance(1e-6);
/// let mut stepper = Executor::new(problem, solver, state)
///     .max_iter(100)
///     .into_stepper()?;
///
/// let reason = loop {
///     match stepper.step()? {
///         StepOutcome::Continue => { /* observe `stepper.state()` */ }
///         StepOutcome::Stopped(reason) => break reason,
///     }
/// };
/// ```
pub struct Stepper<P, S: State, So, H: HookMode = SendHooks> {
    problem: Problem<P>,
    // A hard error discards the partially updated state.
    state: Option<S>,
    solver: So,
    control: RunControl<S, H>,
    solver_stops: SolverStops<S, So, H>,
    observers: Observers<S, So, H>,
    checkpoints: CheckpointSinks<S, So, H>,
    cancellation_token: Option<CancellationToken>,
    finished: Option<TerminationReport<S::Float>>,
}

impl<P, S, So, H: HookMode> Stepper<P, S, So, H>
where
    S: State + CountsMirror,
    So: Solver<P, S>,
{
    /// Read-only access to the current state, between steps.
    ///
    /// # Panics
    ///
    /// Panics after [`step`](Self::step) returns `Err`, because the
    /// stepper discarded the partially updated state.
    pub fn state(&self) -> &S {
        self.state
            .as_ref()
            .expect("state slot is Some between steps")
    }

    /// Read the solver's current model and diagnostics between steps.
    /// For registered logging, use [`Executor::observe_solver`] or
    /// [`Executor::observe_solver_with`].
    ///
    /// This borrows the solver without cloning it or performing evaluations.
    /// After a hard error its contents are diagnostic only; exact continuation
    /// requires a successfully published solver-and-state checkpoint.
    pub fn solver(&self) -> &So {
        &self.solver
    }

    /// Wrapper-side evaluation counters. These are authoritative:
    /// solvers can only call into the user's problem through the
    /// wrapper, so every cost/gradient/residual/Jacobian /
    /// Hessian call is reflected here. The state mirror under
    /// [`state`](Self::state) is refreshed after every successful
    /// [`Solver::init`] /
    /// [`Solver::next_iter`];
    /// on the typed-`Err` path the state slot is dropped (see
    /// [`step`](Self::step)) but `counts` is still readable here for
    /// diagnostics.
    pub fn counts(&self) -> &EvalCounts {
        self.problem.counts()
    }

    /// Termination reason if the stepper has stopped, else `None`.
    pub fn finished(&self) -> Option<&TerminationReport<S::Float>> {
        self.finished.as_ref()
    }

    /// Total iterations that have completed so far. Convenience read
    /// equivalent to `self.state().iter()`.
    ///
    /// # Panics
    ///
    /// Panics after [`step`](Self::step) returns `Err`, as
    /// [`state`](Self::state) does.
    pub fn iter(&self) -> u64 {
        self.state().iter()
    }

    /// Run one solver step. Once a `Stopped` outcome has been returned
    /// the stepper is sticky: subsequent calls keep returning the same
    /// `Stopped(reason)` without touching the state or solver.
    ///
    /// Registered observers fire here:
    /// [`observe_iter`](Observe::observe_iter) after completed iterations,
    /// including completed stopping steps, gated by each observer's
    /// [`ObserverMode`]; [`observe_final`](Observe::observe_final) once
    /// when this call first stops the run. For an initialization stop, the
    /// final hook has already fired in [`Executor::into_stepper`]. See the
    /// [`observer`](crate::core::observer) module for the lifecycle.
    ///
    /// Returns `Err` when the underlying problem returns `Err` from any
    /// cost/gradient/residual/Jacobian/Hessian call during the
    /// step. A hard error discards the state and may leave solver machinery
    /// partially updated. It does not set [`finished`](Self::finished).
    /// Callers can inspect [`counts`](Self::counts), then drop the stepper or
    /// call [`into_checkpoint`](Self::into_checkpoint), which returns `None`.
    /// State access and further stepping are not supported after the error.
    /// Observers and checkpoint sinks do not fire on the failed transition.
    pub fn step(&mut self) -> Result<StepOutcome<S::Float>, So::Error> {
        if let Some(report) = &self.finished {
            return Ok(StepOutcome::Stopped(report.clone()));
        }
        self.step_active::<true>(|_| ())
    }

    fn step_active<const RETAIN_REPORT: bool>(
        &mut self,
        before_step: impl FnOnce(&S),
    ) -> Result<StepOutcome<S::Float>, So::Error> {
        let state = self
            .state
            .as_ref()
            .expect("state slot is Some between steps");
        let notify = !self.checkpoints.is_empty() || !self.observers.is_empty();
        let starting_iter = notify.then(|| state.iter());
        let mut selection = None;
        let outcome = if self
            .cancellation_token
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            StepOutcome::Stopped(TerminationReport::new(
                Termination::Cancelled,
                TerminationStage::Boundary,
                starting_iter.unwrap_or_else(|| state.iter()),
            ))
        } else if let Some(report) = check_boundary(
            &self.problem,
            None,
            state,
            &mut self.solver,
            &mut self.control,
            |state, solver| {
                self.solver_stops
                    .iter_mut()
                    .find_map(|check| check(state, solver))
            },
        ) {
            StepOutcome::Stopped(report)
        } else {
            // Discard unpublished state on a typed error or during unwinding.
            struct DiscardOnFailure<'a, S>(&'a mut Option<S>);
            impl<S> Drop for DiscardOnFailure<'_, S> {
                fn drop(&mut self) {
                    *self.0 = None;
                }
            }

            let guard = DiscardOnFailure(&mut self.state);
            let state = guard.0.as_mut().unwrap();
            before_step(state);
            let outcome = step_once(
                &mut self.problem,
                None,
                state,
                &mut self.solver,
                &mut self.control,
                &mut selection,
            )?;
            std::mem::forget(guard);
            outcome
        };
        let stopped = match &outcome {
            StepOutcome::Continue => None,
            StepOutcome::Stopped(report) => Some(report),
        };
        if let Some(report) = stopped.filter(|_| RETAIN_REPORT) {
            self.finished = Some(report.clone());
        }
        let Some(starting_iter) = starting_iter else {
            return Ok(outcome);
        };
        let state = self.state.as_ref().expect("successful step retains state");
        let completed = state.iter() != starting_iter;
        let objective =
            selection == Some(crate::SelectionChange::NewObjectiveBest);
        for (sink, mode) in &mut self.checkpoints {
            if stopped.is_some()
                || (completed && mode.fires_on(state.iter(), objective))
                || (*mode == ObserverMode::SelectionChanged
                    && selection.is_some())
            {
                sink.save_with_selection(
                    &self.solver,
                    state,
                    self.problem.counts(),
                    selection,
                );
            }
        }
        for (observer, mode) in &mut self.observers {
            if completed && mode.fires_on(state.iter(), objective) {
                observer.observe_iter(state, &self.solver);
            }
        }
        if let Some(change) = selection {
            for (observer, mode) in &mut self.observers {
                if *mode == ObserverMode::SelectionChanged {
                    observer.observe_selection(state, &self.solver, change);
                }
            }
        }
        if let Some(report) = stopped {
            for (observer, _) in &mut self.observers {
                observer.observe_final(state, &self.solver, report);
            }
        }
        Ok(outcome)
    }

    /// Drive [`step`](Self::step) to completion and return an
    /// [`OptimizationResult`].
    /// Use [`run_to_end_with_solver`](Self::run_to_end_with_solver) to retain
    /// the final solver as well.
    pub fn run_to_end(mut self) -> Result<OptimizationResult<S>, So::Error> {
        let reason = self.run_steps(|_| ())?;
        Ok(OptimizationResult::new(
            self.state.take().expect("state slot is Some on stop"),
            *self.problem.counts(),
            reason,
        ))
    }

    /// Drive [`step`](Self::step) to completion, retaining the final solver,
    /// state, raw evaluation counters, and termination reason by ownership.
    ///
    /// Uses the same lifecycle as [`run_to_end`](Self::run_to_end), including
    /// observer and checkpoint callbacks. An already-stopped stepper returns
    /// its recorded reason without repeating final callbacks. No `Clone` or
    /// serialization bounds are required.
    ///
    /// Returns the solver's error on a failed transition, without a partial
    /// result or recoverable checkpoint. Calling this after a previous
    /// [`step`](Self::step) error is unsupported, just as with `run_to_end`.
    pub fn run_to_end_with_solver(
        mut self,
    ) -> Result<OptimizationResultWithSolver<S, So>, So::Error> {
        let reason = self.run_steps(|_| ())?;
        Ok(OptimizationResultWithSolver::new(
            self.state.take().expect("state slot is Some on stop"),
            self.solver,
            *self.problem.counts(),
            reason,
        ))
    }

    fn run_steps(
        &mut self,
        mut before_step: impl FnMut(&S),
    ) -> Result<TerminationReport<S::Float>, So::Error> {
        if let Some(reason) = self.finished.take() {
            return Ok(reason);
        }
        loop {
            if let StepOutcome::Stopped(reason) =
                self.step_active::<false>(&mut before_step)?
            {
                return Ok(reason);
            }
        }
    }

    /// Whether the current solver and state support exact continuation.
    pub fn can_checkpoint(&self) -> bool {
        self.state.is_some()
            && self
                .finished
                .as_ref()
                .is_none_or(|report| report.stage.permits_checkpoint())
    }

    /// Consume the stepper into a checkpoint at its current boundary.
    ///
    /// Returns `Some` at a step-ready initialization boundary, between
    /// steps, or after a clean step or boundary stop. Returns `None` if
    /// initialization stopped before the solver was ready to step, or if a
    /// typed error or panic discarded the state during a transition. Use
    /// [`Self::can_checkpoint`] to check before consuming the stepper.
    ///
    /// Moves the solver and state and copies the authoritative counters
    /// without requiring `Clone` or serialization. Extraction performs no
    /// evaluations, convergence checks, or observer/checkpoint callbacks.
    /// The problem, execution policy, and any recorded termination reason
    /// are dropped. Resume through [`Executor::resume_from_checkpoint`],
    /// which describes the requirements for exact continuation.
    ///
    /// # Example
    ///
    /// ```
    /// use basin::{CostFunction, Executor, NelderMead, State};
    /// # fn main() -> Result<(), std::convert::Infallible> {
    /// struct Sphere;
    /// impl CostFunction for Sphere {
    ///     type Param = Vec<f64>;
    ///     type Output = f64;
    ///     type Error = std::convert::Infallible;
    ///     fn cost(&self, x: &Vec<f64>) -> Result<f64, Self::Error> {
    ///         Ok(x.iter().map(|v| v * v).sum())
    ///     }
    /// }
    /// let mut stepper = Executor::from_start(
    ///     Sphere, NelderMead::new(), vec![2.0, 1.0],
    /// ).into_stepper()?;
    /// stepper.step()?;
    /// let checkpoint = stepper.into_checkpoint().unwrap();
    /// assert_eq!(checkpoint.state().iter(), 1);
    /// let result = Executor::resume_from_checkpoint(Sphere, checkpoint)
    ///     .max_iter(10)
    ///     .run()?;
    /// assert_eq!(result.iter(), 10);
    /// # Ok(())
    /// # }
    /// ```
    pub fn into_checkpoint(self) -> Option<Checkpoint<So, S>> {
        self.can_checkpoint().then(|| {
            Checkpoint::from_parts(
                self.solver,
                self.state.unwrap(),
                *self.problem.counts(),
            )
        })
    }

    /// Consume the stepper and return the final state.
    ///
    /// # Panics
    ///
    /// Panics after [`step`](Self::step) returns `Err`, because the
    /// stepper discarded the partially updated state.
    pub fn into_state(self) -> S {
        self.state.expect("state slot is Some at drop")
    }
}

fn classify_callback_stop<S: State, Progress, E>(
    error: E,
    classify: impl FnOnce(&E) -> Option<ApplicationStop>,
    counts: EvalCounts,
    snapshot: Option<(u64, Progress)>,
) -> Result<CallbackStopOutcome<S, Progress>, E> {
    let Some(stop) = classify(&error) else {
        return Err(error);
    };
    let (progress, stage, iter) = match snapshot {
        Some((iter, progress)) => (
            Some(progress),
            TerminationStage::Step { completed: false },
            iter,
        ),
        None => (
            None,
            TerminationStage::Initialization { resumable: false },
            0,
        ),
    };
    Ok(CallbackStopOutcome::CallbackStopped(CallbackStop {
        progress,
        counts,
        report: TerminationReport::new(
            Termination::Application(stop),
            stage,
            iter,
        ),
    }))
}

fn check_boundary<P, S, So>(
    problem: &Problem<P>,
    baseline: Option<&EvalCounts>,
    state: &S,
    solver: &mut So,
    control: &mut RunControl<S, impl HookMode>,
    solver_stop: impl FnOnce(&S, &So) -> Option<ApplicationStop>,
) -> Option<TerminationReport<S::Float>>
where
    S: State,
    So: Solver<P, S>,
{
    control
        .check(state, problem.counts(), baseline)
        .or_else(|| solver_stop(state, solver).map(Termination::Application))
        .or_else(|| solver.check_convergence(problem, state))
        .map(|termination| {
            TerminationReport::new(
                termination,
                TerminationStage::Boundary,
                state.iter(),
            )
        })
}

fn publish_initialization<S>(
    state: &mut S,
    counts: &EvalCounts,
    control: &RunControl<S, impl HookMode>,
    outcome: SolverInit<S::Float>,
) -> (
    Option<crate::SelectionChange>,
    Option<TerminationReport<S::Float>>,
)
where
    S: State + CountsMirror,
{
    control.validate(state);
    state.mirror(counts);
    let selection = state.publish_selection();
    let report = match outcome {
        SolverInit::Ready => None,
        SolverInit::Stopped {
            termination,
            resumable,
        } => Some(TerminationReport::new(
            termination,
            TerminationStage::Initialization { resumable },
            state.iter(),
        )),
    };
    (selection, report)
}

/// Drive one transition for both standalone and composed runs.
///
/// On success, a solver step publishes coherent progress and counts relative
/// to the run's baseline. On error the caller discards the state and the
/// wrapper retains the charged counts.
fn step_once<P, S, So>(
    problem: &mut Problem<P>,
    baseline: Option<&EvalCounts>,
    state: &mut S,
    solver: &mut So,
    control: &mut RunControl<S, impl HookMode>,
    selection: &mut Option<crate::SelectionChange>,
) -> Result<StepOutcome<S::Float>, So::Error>
where
    S: State + CountsMirror,
    So: Solver<P, S>,
{
    let SolverStep {
        completed,
        termination,
        ..
    } = solver.next_iter(problem, state)?;
    control.validate(state);
    let counts = problem.counts();
    if let Some(baseline) = baseline {
        state.mirror(&counts.delta_since(baseline));
    } else {
        state.mirror(counts);
    }
    if completed {
        state.increment_iter();
    }
    *selection = state.publish_selection();
    Ok(match termination {
        Some(termination) => StepOutcome::Stopped(TerminationReport::new(
            termination,
            TerminationStage::Step { completed },
            state.iter(),
        )),
        None => StepOutcome::Continue,
    })
}

/// Drive a borrowed solver using execution budgets and application stops.
///
/// Convergence is configured on `solver`. Controls and convergence history
/// reset before initialization; evaluation counts are relative to run entry.
/// The inner state reflects only work performed in this call. Same-problem
/// inner solves share the outer wrapper and aggregate counts automatically.
/// For an adapter problem, use a separate wrapper and fold its counts into
/// the outer wrapper with [`EvalCounts::add`] and [`Problem::counts_mut`].
///
/// A stop returned by initialization takes precedence over execution controls
/// and solver convergence. Otherwise execution controls run before solver
/// convergence. Step completion and termination are independent, as in
/// [`SolverStep`]. This borrowed driver has no executor-attached cancellation
/// token. See [`RunControl`] for check ordering and clock semantics.
pub fn run_loop_with_control<P, S, So>(
    problem: &mut Problem<P>,
    state: S,
    solver: &mut So,
    control: &mut RunControl<S, impl HookMode>,
) -> Result<OptimizationResult<S>, So::Error>
where
    S: State + CountsMirror,
    So: Solver<P, S>,
{
    run_segment_with_control(problem, state, solver, control, false)
}

/// Run a borrowed solver with a read-only application stop that sees the
/// published state and solver.
///
/// The callback can borrow local data. It runs after [`RunControl`] checks and
/// before solver convergence, starting at the boundary after initialization.
/// Returning an [`ApplicationStop`] ends the run at that boundary. Read solver
/// diagnostics through getters and keep comparison history in the callback.
/// See [`run_loop_with_control`] for counting and initialization semantics.
pub fn run_loop_with_solver_stop<P, S, So>(
    problem: &mut Problem<P>,
    state: S,
    solver: &mut So,
    control: &mut RunControl<S, impl HookMode>,
    stop: impl FnMut(&S, &So) -> Option<ApplicationStop>,
) -> Result<OptimizationResult<S>, So::Error>
where
    S: State + CountsMirror,
    So: Solver<P, S>,
{
    run_segment(
        problem,
        state,
        solver,
        control,
        RunStart::Segment { initialized: false },
        stop,
        |_| (),
    )
}

/// Run a borrowed solver with opt-in recognition of callback stop errors.
///
/// See [`Executor::run_with_callback_stop`] for how to reserve work, classify
/// errors, and capture progress. Counts are relative to entry, as in
/// [`run_loop_with_control`]. After a callback stop, the borrowed solver may
/// be partially updated. Use a fresh run or restore an earlier checkpoint.
pub fn run_loop_with_callback_stop<P, S, So, Progress>(
    problem: &mut Problem<P>,
    state: S,
    solver: &mut So,
    control: &mut RunControl<S, impl HookMode>,
    mut capture: impl FnMut(&S) -> Progress,
    classify: impl FnOnce(&So::Error) -> Option<ApplicationStop>,
) -> Result<CallbackStopOutcome<S, Progress>, So::Error>
where
    S: State + CountsMirror,
    So: Solver<P, S>,
{
    let baseline = *problem.counts();
    let mut snapshot = None;
    match run_segment(
        problem,
        state,
        solver,
        control,
        RunStart::Segment { initialized: false },
        |_, _| None,
        |state| snapshot = Some((state.iter(), capture(state))),
    ) {
        Ok(result) => Ok(CallbackStopOutcome::Finished(result)),
        Err(error) => classify_callback_stop(
            error,
            classify,
            problem.counts().delta_since(&baseline),
            snapshot,
        ),
    }
}

// Local-search chains retain algorithm machinery, but deliberately restart
// controls, convergence history, and per-segment accounting.
pub(crate) fn run_segment_with_control<P, S, So>(
    problem: &mut Problem<P>,
    state: S,
    solver: &mut So,
    control: &mut RunControl<S, impl HookMode>,
    initialized: bool,
) -> Result<OptimizationResult<S>, So::Error>
where
    S: State + CountsMirror,
    So: Solver<P, S>,
{
    run_segment(
        problem,
        state,
        solver,
        control,
        RunStart::Segment { initialized },
        |_, _| None,
        |_| (),
    )
}

enum RunStart {
    // Fresh execution controls create factory hooks at the first check.
    FreshExecutor,
    Segment { initialized: bool },
}

fn run_segment<P, S, So>(
    problem: &mut Problem<P>,
    mut state: S,
    solver: &mut So,
    control: &mut RunControl<S, impl HookMode>,
    start: RunStart,
    mut solver_stop: impl FnMut(&S, &So) -> Option<ApplicationStop>,
    mut before_step: impl FnMut(&S),
) -> Result<OptimizationResult<S>, So::Error>
where
    S: State + CountsMirror,
    So: Solver<P, S>,
{
    let baseline = match start {
        RunStart::FreshExecutor => None,
        RunStart::Segment { .. } => {
            control.reset();
            solver.reset_convergence();
            Some(*problem.counts())
        }
    };
    // Reset best-so-far so the state always reflects per-run work,
    // matching the snapshot discipline `state.mirror` uses for eval
    // counters. This makes the same state safe to drive across
    // multiple `run_loop_with_control` calls (e.g. an outer solver re-driving an
    // inner) without best-so-far bleeding from one run into the next.
    state.reset_selection();
    if matches!(start, RunStart::FreshExecutor) {
        solver.reset_convergence();
    }
    let outcome = if matches!(start, RunStart::Segment { initialized: true }) {
        SolverInit::Ready
    } else {
        solver.init(problem, &mut state)?
    };
    let run_counts = |counts: &EvalCounts| {
        baseline.map_or(*counts, |base| counts.delta_since(&base))
    };
    let (_, init_stop) = publish_initialization(
        &mut state,
        &run_counts(problem.counts()),
        control,
        outcome,
    );
    let reason = match init_stop {
        Some(report) => report,
        None => loop {
            if let Some(report) = check_boundary(
                problem,
                baseline.as_ref(),
                &state,
                solver,
                control,
                &mut solver_stop,
            ) {
                break report;
            }
            before_step(&state);
            match step_once(
                problem,
                baseline.as_ref(),
                &mut state,
                solver,
                control,
                &mut None,
            )? {
                StepOutcome::Continue => continue,
                StepOutcome::Stopped(reason) => break reason,
            }
        },
    };
    Ok(OptimizationResult::new(
        state,
        run_counts(problem.counts()),
        reason,
    ))
}

/// User-facing driver. Owns the problem, solver, initial state, and the
/// execution controls; [`run`](Self::run) drives the iteration
/// loop to completion. See the [module docs](self) for the canonical
/// ordering and [`into_stepper`](Self::into_stepper) for one-step-at-a-
/// time control.
///
/// The default executor can move to another thread when the owned problem,
/// solver, state, and the state's scalar type (`S::Float`) are `Send`. Its
/// hook registration methods accept `Send` callbacks. Call
/// [`into_local`](Self::into_local) to register hooks that capture thread-local data.
///
/// # Examples
///
/// Minimize the 2-D sphere and read the outcome off the
/// [`OptimizationResult`]:
///
/// ```
/// use basin::{
///     FirstOrderState, CostFunction, Executor, Gradient, GradientDescent};
///
/// struct Sphere;
/// impl CostFunction for Sphere {
///     type Param = Vec<f64>;
///     type Output = f64;
///     type Error = std::convert::Infallible;
///     fn cost(&self, x: &Vec<f64>) -> Result<f64, std::convert::Infallible> {
///         Ok(x.iter().map(|xi| xi * xi).sum())
///     }
/// }
/// impl Gradient for Sphere {
///     type Gradient = Vec<f64>;
///     fn gradient(
///         &self,
///         x: &Vec<f64>,
///     ) -> Result<Vec<f64>, std::convert::Infallible> {
///         Ok(x.iter().map(|xi| 2.0 * xi).collect())
///     }
/// }
///
/// let result = Executor::new(
///     Sphere,
///     (GradientDescent::new(0.1)).with_absolute_gradient_l2_tolerance(1e-9),
///     FirstOrderState::new(vec![3.0, -4.0]),
/// )
/// .max_iter(1_000)
/// .run()
/// .unwrap();
///
/// assert!(result.current_record().unwrap().cost.unwrap() < 1e-12);
/// ```
pub struct Executor<P, S: State, So, H: HookMode = SendHooks> {
    problem: P,
    state: S,
    solver: So,
    control: RunControl<S, H>,
    solver_stops: SolverStops<S, So, H>,
    observers: Observers<S, So, H>,
    checkpoints: CheckpointSinks<S, So, H>,
    cancellation_token: Option<CancellationToken>,
    resume_counts: Option<EvalCounts>,
}

impl<P, S, So> Executor<P, S, So>
where
    S: State + CountsMirror,
    So: Solver<P, S>,
{
    /// Build an executor from a problem, solver, and initial state. The
    /// default `MaxIter` budget is 1000; override with
    /// [`max_iter`](Self::max_iter).
    pub fn new(problem: P, solver: So, state: S) -> Self {
        Self {
            problem,
            state,
            solver,
            control: RunControl::new(),
            solver_stops: Vec::new(),
            observers: Vec::new(),
            checkpoints: Vec::new(),
            cancellation_token: None,
            resume_counts: None,
        }
    }

    /// Build an executor that continues an exact solver/state checkpoint.
    ///
    /// Unlike [`new`](Self::new), this constructor restores the solver and
    /// problem wrapper's cumulative evaluation counters, preserves the
    /// state's best-so-far history, and does not call [`Solver::init`].
    ///
    /// `max_iter` remains an absolute iteration limit: resuming a state at
    /// iteration 40 with `.max_iter(100)` performs at most 60 more iterations.
    /// Exact continuation also requires the same deterministic problem,
    /// scalar type, backend behavior, and code. The checkpoint does not contain
    /// the problem, top-level execution limits, application hooks, observers,
    /// cancellation token, or checkpoint sinks; configure that execution
    /// policy anew. State-derived checks such as
    /// [`no_acceptance`](Self::no_acceptance) and zero-tolerance
    /// [`no_objective_improvement`](Self::no_objective_improvement) preserve history stored in the
    /// state, while controls with private clocks or anchors begin a new run.
    /// Obtain an owned checkpoint with [`Stepper::into_checkpoint`] or
    /// [`OptimizationResultWithSolver::into_checkpoint`], without cloning
    /// or serializing the solver and state.
    pub fn resume_from_checkpoint(
        problem: P,
        checkpoint: Checkpoint<So, S>,
    ) -> Self {
        let (solver, state, resume_counts) = checkpoint.into_parts();
        let mut executor = Self::new(problem, solver, state);
        executor.resume_counts = Some(resume_counts);
        executor
    }

    /// Build an executor seeding the solver's natural initial state at the
    /// starting point `x0`, instead of constructing the [`State`] by hand.
    ///
    /// `Executor::from_start(problem, solver, x0)` calls
    /// [`InitialState::seed`](crate::core::inner::InitialState::seed), so the
    /// caller never names the concrete state type: the common case reads
    /// `Executor::from_start(problem, TrustRegion::new(), x0).run()`. The
    /// seeded state uses the solver's natural default scale (identity inverse
    /// Hessian, default simplex edge, the solver's default trust radius, …).
    ///
    /// Use [`new`](Self::new) directly to supply a custom initial state (a
    /// pre-built simplex, a warm-started inverse Hessian, an anisotropic
    /// CMA-ES covariance). Solvers whose natural initialization needs more
    /// than a point, namely CMA-ES (step-size σ), the population GA, DE, or
    /// random search (they sample the box), and the bracketing scalar solvers
    /// (Brent, golden-section), deliberately do not implement
    /// [`InitialState`](crate::core::inner::InitialState), so calling
    /// `from_start` with one is a compile error pointing back to
    /// [`new`](Self::new).
    pub fn from_start<V>(problem: P, solver: So, x0: V) -> Self
    where
        So: crate::core::inner::InitialState<V, State = S>,
    {
        let state = solver.seed(&x0);
        Self::new(problem, solver, state)
    }

    /// Allow thread-local hooks such as observers that capture an `Rc`.
    ///
    /// Preserves settings and hooks already registered.
    pub fn into_local(self) -> Executor<P, S, So, LocalHooks> {
        self.map_hooks(
            RunControl::into_local,
            |hook| hook,
            |hook| hook,
            |hook| hook,
        )
    }

    /// Allow hooks that borrow local data for this run.
    ///
    /// Preserves settings and hooks already registered. Borrowed hooks remain
    /// registered until the executor or its [`Stepper`] is consumed or dropped.
    pub fn into_scoped<'scope>(
        self,
    ) -> Executor<P, S, So, ScopedHooks<'scope>> {
        self.map_hooks(
            RunControl::into_scoped,
            |hook| hook,
            |hook| hook,
            |hook| hook,
        )
    }

    fn map_hooks<H: HookMode>(
        self,
        convert_control: impl FnOnce(RunControl<S>) -> RunControl<S, H>,
        convert_stop: impl FnMut(
            Box<<SendHooks as HookMode>::SolverStop<S, So>>,
        ) -> Box<H::SolverStop<S, So>>,
        mut convert_observer: impl FnMut(
            Box<<SendHooks as HookMode>::Observer<S, So>>,
        ) -> Box<H::Observer<S, So>>,
        mut convert_sink: impl FnMut(
            Box<<SendHooks as HookMode>::Sink<S, So>>,
        ) -> Box<H::Sink<S, So>>,
    ) -> Executor<P, S, So, H> {
        let Self {
            problem,
            state,
            solver,
            control,
            solver_stops,
            observers,
            checkpoints,
            cancellation_token,
            resume_counts,
        } = self;
        Executor {
            problem,
            state,
            solver,
            control: convert_control(control),
            solver_stops: solver_stops.into_iter().map(convert_stop).collect(),
            observers: observers
                .into_iter()
                .map(|(hook, mode)| (convert_observer(hook), mode))
                .collect(),
            checkpoints: checkpoints
                .into_iter()
                .map(|(hook, mode)| (convert_sink(hook), mode))
                .collect(),
            cancellation_token,
            resume_counts,
        }
    }
}

impl<'scope, P, S, So> Executor<P, S, So, ScopedHooks<'scope>>
where
    S: State + CountsMirror,
    So: Solver<P, S>,
{
    /// Register a mutable reference to a state observer, such as a
    /// [`History`](crate::History) that the caller reads after the run.
    ///
    /// Uses the lifecycle and ordering of [`observe_with`](Self::observe_with).
    pub fn observe_borrowed(
        self,
        observer: &'scope mut (impl Observe<S> + ?Sized),
        mode: ObserverMode,
    ) -> Self {
        self.observe_solver(
            move |state, _, event| match event {
                ObservationEvent::Init => observer.observe_init(state),
                ObservationEvent::Iter => observer.observe_iter(state),
                ObservationEvent::SelectionChanged(change) => {
                    observer.observe_selection(state, change);
                }
                ObservationEvent::Final(report) => {
                    observer.observe_final(state, report);
                }
            },
            mode,
        )
    }
}

impl<P, S, So, H: HookMode> Executor<P, S, So, H>
where
    S: State + CountsMirror,
    So: Solver<P, S>,
{
    /// Set the absolute iteration limit, replacing the previous limit.
    pub fn max_iter(mut self, n: u64) -> Self {
        self.control.max_iter = n;
        self
    }

    crate::core::run_control::control_methods!();

    /// Append an application stop evaluated before solver convergence.
    /// The closure sees an initialized state, including iteration zero.
    pub fn stop_when<C>(mut self, check: C) -> Self
    where
        C: FnMut(&S) -> Option<ApplicationStop>,
        H: StoreStop<S, StopCallback<C>>,
    {
        self.control = self.control.stop_when(check);
        self
    }

    /// Append an application stop that borrows the published state and solver.
    ///
    /// These callbacks run in registration order after cancellation and run
    /// controls (including [`stop_when`](Self::stop_when)) and before solver
    /// convergence. The first callback to return an [`ApplicationStop`] ends
    /// the run at that boundary. The first eligible boundary follows
    /// initialization or uses the restored state and solver on checkpoint resume.
    ///
    /// Read diagnostics through the solver's getters and keep any comparison
    /// history in the closure. Callbacks must not evaluate the problem or mutate
    /// solver machinery through interior mutability. Register callbacks again
    /// when resuming from a checkpoint. Use [`Executor::into_scoped`] for
    /// borrowed captures or [`Executor::into_local`] for owned thread-local
    /// captures.
    pub fn stop_when_solver<C>(mut self, check: C) -> Self
    where
        C: FnMut(&S, &So) -> Option<ApplicationStop>,
        H: StoreSolverStop<S, So, C>,
    {
        self.solver_stops.push(H::store_solver_stop(check));
        self
    }

    /// Attach a cooperative cancellation token to this run.
    ///
    /// The executor checks the token after [`Solver::init`] and before every
    /// top-level iteration. A cancellation request returns
    /// `Ok(OptimizationResult)` with [`Termination::Cancelled`]; the
    /// state remains at the last fully completed iteration, including its
    /// best-so-far fields. An in-progress iteration or problem evaluation is
    /// allowed to finish before the token is observed.
    ///
    /// Calling this method again replaces the previously configured token.
    ///
    /// # Example
    ///
    /// ```
    /// use basin::{
    ///     FirstOrderState, CancellationToken, CostFunction, Executor, Gradient,
    ///     GradientDescent, Termination};
    ///
    /// struct Sphere;
    /// impl CostFunction for Sphere {
    ///     type Param = Vec<f64>;
    ///     type Output = f64;
    ///     type Error = std::convert::Infallible;
    ///     fn cost(&self, x: &Vec<f64>) -> Result<f64, Self::Error> {
    ///         Ok(x.iter().map(|xi| xi * xi).sum())
    ///     }
    /// }
    /// impl Gradient for Sphere {
    ///     type Gradient = Vec<f64>;
    ///     fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
    ///         Ok(x.iter().map(|xi| 2.0 * xi).collect())
    ///     }
    /// }
    ///
    /// let token = CancellationToken::new();
    /// let cancel_handle = token.clone();
    /// cancel_handle.cancel(); // A UI callback or worker may hold this clone.
    ///
    /// let result = Executor::new(
    ///     Sphere,
    ///     GradientDescent::new(0.1),
    ///     FirstOrderState::new(vec![1.0, 1.0]),
    /// )
    /// .with_cancellation_token(token)
    /// .run()
    /// .unwrap();
    ///
    /// assert_eq!(result.report.termination, Termination::Cancelled);
    /// assert_eq!(result.iter(), 0);
    /// ```
    pub fn with_cancellation_token(mut self, token: CancellationToken) -> Self {
        self.cancellation_token = Some(token);
        self
    }

    /// Register an [`Observe`] hook. Observers fire in registration order,
    /// including when mixed with [`observe_solver`](Self::observe_solver) or
    /// [`observe_solver_with`](Self::observe_solver_with);
    /// The mode gates iteration and selection hooks.
    /// [`Observe::observe_init`] and [`Observe::observe_final`] always
    /// fire. See the [`observer`](crate::core::observer) module for the
    /// lifecycle.
    ///
    /// Observers cannot fail the run. Use [`stop_when`](Self::stop_when) or
    /// [`stop_when_solver`](Self::stop_when_solver) for application stopping,
    /// or let an observer cancel a cloned [`CancellationToken`] for a clean
    /// user-requested stop.
    pub fn observe_with<O>(mut self, observer: O, mode: ObserverMode) -> Self
    where
        O: Observe<S>,
        H: StoreObserver<S, So, StateObserver<O>>,
    {
        self.observers
            .push((H::store_observer(StateObserver(observer)), mode));
        self
    }

    /// Register an observer that borrows both progress and the solver.
    ///
    /// Hooks fire at the same boundaries as [`observe_with`](Self::observe_with),
    /// in registration order across both kinds of observer. `mode` gates only
    /// completed iterations; initialization and clean termination always fire.
    /// No solver or workspace cloning is required. See [`ObserveSolver`] for
    /// diagnostic semantics and the read-only contract.
    ///
    /// Use [`Executor::into_scoped`] for observers that borrow local data and
    /// [`observe_solver`](Self::observe_solver) for a closure with inferred
    /// state and solver types.
    pub fn observe_solver_with<O>(
        mut self,
        observer: O,
        mode: ObserverMode,
    ) -> Self
    where
        O: ObserveSolver<S, So>,
        H: StoreObserver<S, So, O>,
    {
        self.observers.push((H::store_observer(observer), mode));
        self
    }

    /// Observe progress and solver diagnostics with a closure.
    ///
    /// The callback receives shared state and solver references plus an
    /// [`ObservationEvent`]. It has the same lifecycle and registration order
    /// as [`observe_solver_with`](Self::observe_solver_with). Handle logging
    /// errors inside the callback; cancellation can request a clean stop.
    ///
    /// # Example
    ///
    /// Record annealing's temperature for the next proposal. The solver type,
    /// including its anonymous neighbor closure, is inferred automatically.
    ///
    /// ```
    /// use basin::{CostFunction, Executor, ObserverMode, SimulatedAnnealing,
    ///             State, TemperatureSchedule};
    /// use basin::core::rng::ChaCha8Rng;
    /// use std::convert::Infallible;
    ///
    /// struct Square;
    /// impl CostFunction for Square {
    ///     type Param = f64;
    ///     type Output = f64;
    ///     type Error = Infallible;
    ///     fn cost(&self, x: &f64) -> Result<f64, Infallible> { Ok(x * x) }
    /// }
    /// let solver = SimulatedAnnealing::new(
    ///     |x: &f64, _: f64, _: &mut ChaCha8Rng| x - 0.25,
    ///     8.0, TemperatureSchedule::geometric(0.5), 42,
    /// );
    /// Executor::from_start(Square, solver, 2.0)
    ///     .max_iter(3)
    ///     .observe_solver(
    ///         |state, solver, event| {
    ///             println!("{event:?}: {} {}", state.iter(), solver.temperature());
    ///         },
    ///         ObserverMode::Always,
    ///     )
    ///     .run()?;
    /// # Ok::<(), Infallible>(())
    /// ```
    pub fn observe_solver<C>(self, callback: C, mode: ObserverMode) -> Self
    where
        C: FnMut(&S, &So, ObservationEvent<'_, S::Float>),
        H: StoreObserver<S, So, SolverCallback<C>>,
    {
        self.observe_solver_with(SolverCallback(callback), mode)
    }

    /// Register a solver-aware checkpoint destination.
    ///
    /// The mode controls saves after completed iterations or on selection
    /// changes. Selection changes can occur at initialization and during
    /// partial steps. Each sink saves once when the run stops at a resumable
    /// boundary, regardless of mode. An exact checkpoint carries the solver
    /// and state.
    ///
    /// Sink failures cannot change the optimization result; implementations
    /// must record or report their own failures. Calling this method again
    /// adds another sink.
    pub fn checkpoint_with<C>(
        mut self,
        checkpoint: C,
        mode: ObserverMode,
    ) -> Self
    where
        C: CheckpointSink<So, S>,
        H: StoreSink<S, So, C>,
    {
        self.checkpoints.push((H::store_sink(checkpoint), mode));
        self
    }

    /// Convert the executor into a [`Stepper`] for one-iteration-at-a-time
    /// control. On a fresh executor or a legacy state-resume executor,
    /// `solver.init` runs here, publishing the state at iteration zero. A
    /// solver-aware checkpoint resume skips `init` and uses its restored
    /// iteration boundary directly. All registered observers' `observe_init`
    /// hooks fire in either case. If initialization reports a stop, the final
    /// hooks fire here and the returned stepper is already finished.
    /// Otherwise the first [`step`](Stepper::step) checks cancellation.
    ///
    /// Initialization callbacks run on the thread calling this method.
    /// To run every callback on a worker, move the executor there before
    /// calling this method.
    ///
    /// Returns `Err` when [`Solver::init`] does (e.g. the problem's
    /// initial cost/gradient evaluation `Err`-ed). Observers do *not* fire
    /// on that error path.
    pub fn into_stepper(self) -> Result<Stepper<P, S, So, H>, So::Error> {
        self.initialize(|error, _| error)
    }

    fn initialize<E>(
        self,
        on_error: impl FnOnce(So::Error, &EvalCounts) -> E,
    ) -> Result<Stepper<P, S, So, H>, E> {
        let Self {
            problem,
            mut state,
            mut solver,
            control,
            solver_stops,
            mut observers,
            mut checkpoints,
            cancellation_token,
            resume_counts,
        } = self;
        let mut problem = Problem::new(problem);
        let (selection, finished) = if let Some(counts) = resume_counts {
            *problem.counts_mut() = counts;
            control.validate(&state);
            (None, None)
        } else {
            state.reset_selection();
            solver.reset_convergence();
            let outcome = solver
                .init(&mut problem, &mut state)
                .map_err(|error| on_error(error, problem.counts()))?;
            publish_initialization(
                &mut state,
                problem.counts(),
                &control,
                outcome,
            )
        };
        let can_checkpoint = finished
            .as_ref()
            .is_none_or(|report| report.stage.permits_checkpoint());
        if can_checkpoint && (finished.is_some() || selection.is_some()) {
            for (sink, mode) in &mut checkpoints {
                if finished.is_some() || *mode == ObserverMode::SelectionChanged
                {
                    sink.save_with_selection(
                        &solver,
                        &state,
                        problem.counts(),
                        selection,
                    );
                }
            }
        }
        for (observer, _mode) in observers.iter_mut() {
            observer.observe_init(&state, &solver);
        }
        if let Some(change) = selection {
            for (observer, mode) in &mut observers {
                if *mode == ObserverMode::SelectionChanged {
                    observer.observe_selection(&state, &solver, change);
                }
            }
        }
        if let Some(report) = &finished {
            for (observer, _) in &mut observers {
                observer.observe_final(&state, &solver, report);
            }
        }
        Ok(Stepper {
            problem,
            state: Some(state),
            solver,
            control,
            solver_stops,
            observers,
            checkpoints,
            cancellation_token,
            finished,
        })
    }

    fn can_run_directly(&self) -> bool {
        // A fresh run can reuse the borrowed loop when no stepper callbacks
        // or saved progress need to be retained.
        self.observers.is_empty()
            && self.checkpoints.is_empty()
            && self.cancellation_token.is_none()
            && self.resume_counts.is_none()
    }

    /// Drive the iteration loop to completion and return the
    /// [`OptimizationResult`].
    /// Use [`run_with_solver`](Self::run_with_solver) to retain the final
    /// solver as well.
    ///
    /// Returns `Err` when the underlying problem returns `Err` from any
    /// cost/gradient/residual/Jacobian/Hessian call (the
    /// `P::Error`-flavored hard-abort path; see the
    /// [`problem`](crate::core::problem) module docs).
    pub fn run(mut self) -> Result<OptimizationResult<S>, So::Error> {
        if self.can_run_directly() {
            return run_segment(
                &mut Problem::new(self.problem),
                self.state,
                &mut self.solver,
                &mut self.control,
                RunStart::FreshExecutor,
                |state, solver| {
                    self.solver_stops
                        .iter_mut()
                        .find_map(|check| check(state, solver))
                },
                |_| (),
            );
        }
        self.into_stepper()?.run_to_end()
    }

    /// Recognize a callback error as an application stop and return published progress.
    ///
    /// To enforce a work limit, reserve work in your problem callback before
    /// performing it and return a dedicated error when the reservation fails.
    /// `classify` maps that propagated solver error to [`ApplicationStop`].
    /// Return `None` to propagate an error unchanged. Evaluation budgets set
    /// with [`Self::max_evaluations`] still check at iteration boundaries.
    ///
    /// `capture` runs after the boundary checks, before each attempted step.
    /// Return an independent snapshot of the progress you need, such as a
    /// cloned parameter and its objective. The stored snapshot retains its
    /// publication counts. The outcome reports raw counts through the refusal,
    /// including every request submitted in a batch. A batch supplies the
    /// error it propagated to the solver.
    ///
    /// If initialization is interrupted, the outcome has no snapshot.
    /// Observers and checkpoint sinks see only successful publications. The
    /// returned snapshot can seed a fresh run. Exact continuation uses an
    /// earlier checkpoint.
    ///
    /// # Example
    ///
    /// ```
    /// use basin::{ApplicationStop, CallbackStopOutcome, CostFunction, Executor, NelderMead, State};
    /// use std::cell::Cell;
    ///
    /// #[derive(Debug)]
    /// struct WorkLimit;
    /// struct Sphere { remaining: Cell<u64> }
    ///
    /// impl CostFunction for Sphere {
    ///     type Param = Vec<f64>;
    ///     type Output = f64;
    ///     type Error = WorkLimit;
    ///
    ///     fn cost(&self, x: &Vec<f64>) -> Result<f64, WorkLimit> {
    ///         self.remaining.set(self.remaining.get().checked_sub(1).ok_or(WorkLimit)?);
    ///         Ok(x.iter().map(|x| x * x).sum())
    ///     }
    /// }
    /// let problem = Sphere { remaining: Cell::new(3) };
    /// let outcome = Executor::from_start(problem, NelderMead::new(), vec![2.0, 1.0])
    ///     .run_with_callback_stop(
    ///         |state| state.selected_record().map(|point| point.param.clone()),
    ///         |&WorkLimit| Some(ApplicationStop::new("work_limit")),
    ///     ).unwrap();
    /// let CallbackStopOutcome::CallbackStopped(stop) = outcome else { panic!("expected a callback stop") };
    /// assert_eq!(stop.counts.cost_evals, 4);
    /// assert!(stop.progress.flatten().is_some());
    /// ```
    pub fn run_with_callback_stop<Progress>(
        self,
        mut capture: impl FnMut(&S) -> Progress,
        classify: impl FnOnce(&So::Error) -> Option<ApplicationStop>,
    ) -> Result<CallbackStopOutcome<S, Progress>, So::Error> {
        let mut stepper = match self
            .initialize(|error, counts| (error, *counts))
        {
            Ok(stepper) => stepper,
            Err((error, counts)) => {
                return classify_callback_stop(error, classify, counts, None);
            }
        };
        let mut snapshot = None;
        let result = stepper.run_steps(|state| {
            snapshot = Some((state.iter(), capture(state)));
        });
        let counts = *stepper.counts();
        match result {
            Ok(report) => Ok(CallbackStopOutcome::Finished(
                OptimizationResult::new(stepper.into_state(), counts, report),
            )),
            Err(error) => {
                classify_callback_stop(error, classify, counts, snapshot)
            }
        }
    }

    /// Drive the iteration loop to completion, retaining the final solver,
    /// state, raw evaluation counters, and termination reason by ownership.
    ///
    /// Follows the same initialization, stopping, and callback lifecycle as
    /// [`run`](Self::run). Neither the solver nor the state needs to implement
    /// `Clone` or serialization. Errors propagate with the same type and
    /// without a partial result.
    ///
    /// # Example
    ///
    /// ```
    /// use basin::{CostFunction, Executor, NelderMead};
    /// # fn main() -> Result<(), std::convert::Infallible> {
    /// struct Sphere;
    /// impl CostFunction for Sphere {
    ///     type Param = Vec<f64>;
    ///     type Output = f64;
    ///     type Error = std::convert::Infallible;
    ///     fn cost(&self, x: &Vec<f64>) -> Result<f64, Self::Error> {
    ///         Ok(x.iter().map(|v| v * v).sum())
    ///     }
    /// }
    /// let result = Executor::from_start(
    ///     Sphere, NelderMead::new(), vec![2.0, 1.0],
    /// ).max_iter(3).run_with_solver()?;
    /// assert_eq!(result.iter(), 3);
    /// let counts = result.counts;
    /// let checkpoint = result.into_checkpoint().unwrap();
    /// let continued = Executor::resume_from_checkpoint(Sphere, checkpoint)
    ///     .max_iter(10)
    ///     .run_with_solver()?;
    /// assert!(continued.counts.cost_evals > counts.cost_evals);
    /// # Ok(())
    /// # }
    /// ```
    pub fn run_with_solver(
        mut self,
    ) -> Result<OptimizationResultWithSolver<S, So>, So::Error> {
        if self.can_run_directly() {
            let result = run_segment(
                &mut Problem::new(self.problem),
                self.state,
                &mut self.solver,
                &mut self.control,
                RunStart::FreshExecutor,
                |state, solver| {
                    self.solver_stops
                        .iter_mut()
                        .find_map(|check| check(state, solver))
                },
                |_| (),
            )?;
            return Ok(OptimizationResultWithSolver::new(
                result.state,
                self.solver,
                result.counts,
                result.report,
            ));
        }
        self.into_stepper()?.run_to_end_with_solver()
    }
}
