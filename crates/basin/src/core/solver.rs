//! The [`Solver`] trait every concrete solver implements. See the trait
//! contract for the lifecycle (`init` once, then repeated `next_iter`,
//! with an optional `check_convergence` hook) and the
//! [`executor`](crate::core::executor) module for the canonical iteration
//! ordering.

use crate::core::problem::Problem;
use crate::core::state::State;
use crate::core::termination::Termination;

mod initial_evaluation;
pub use initial_evaluation::{
    EvaluatedCost, InitializeWithEvaluation, WithInitialEvaluation,
};

/// Outcome of an in-place solver initialization.
#[derive(Debug)]
#[non_exhaustive]
#[must_use = "initialization can stop the run"]
pub enum SolverInit<F: crate::Scalar = f64> {
    /// Publish the initialized state and proceed to the first boundary checks.
    Ready,
    /// Publish the available progress and stop before the first boundary checks.
    Stopped {
        /// Why initialization ended the run.
        termination: Termination<F>,
        /// Whether the solver and state are ready for `next_iter` without
        /// another call to `init`. Set this to enable exact continuation.
        resumable: bool,
    },
}

impl<F: crate::Scalar> SolverInit<F> {
    /// Whether this run can proceed to its first boundary checks.
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready)
    }
}

/// Completion and stopping decisions from one in-place solver step.
#[derive(Debug)]
#[non_exhaustive]
pub struct SolverStep<F: crate::Scalar = f64> {
    /// Whether the executor should increment the completed-iteration count.
    pub completed: bool,
    /// An optional stopping decision, independent of iteration completion.
    pub termination: Option<Termination<F>>,
}

impl<F: crate::Scalar> SolverStep<F> {
    /// Create a step with explicit completion and stopping decisions.
    pub fn new(completed: bool, termination: Option<Termination<F>>) -> Self {
        Self {
            completed,
            termination,
        }
    }

    /// Complete an iteration and continue.
    pub fn completed() -> Self {
        Self::new(true, None)
    }

    /// Publish progress and continue without completing an iteration.
    pub fn partial() -> Self {
        Self::new(false, None)
    }

    /// Stop without completing an iteration.
    pub fn stopped(termination: Termination<F>) -> Self {
        Self::new(false, Some(termination))
    }

    /// Complete an iteration and stop.
    pub fn completed_with_termination(termination: Termination<F>) -> Self {
        Self::new(true, Some(termination))
    }

    /// Extract the completion flag and stopping decision.
    pub fn into_parts(self) -> (bool, Option<Termination<F>>) {
        (self.completed, self.termination)
    }
}

/// A concrete optimization algorithm. Implementations carry the
/// solver's configuration and any internal scratch state; the iterate
/// itself lives in `S: State`.
///
/// # Contract
///
/// - **Caller must:** drive the solver through
///   [`Executor`](crate::core::executor::Executor) (or
///   [`run_loop_with_control`](crate::core::executor::run_loop_with_control) for composed
///   solvers). The executor calls [`init`](Self::init) exactly once
///   before any [`next_iter`](Self::next_iter) call. An initialization stop
///   ends the run at iteration zero. Otherwise the executor runs termination
///   checks before each iteration including iter 0. See the
///   [`executor`](crate::core::executor) module docs for the canonical
///   loop ordering.
/// - **Implementor must:** when returning a step-ready state, populate every
///   field termination criteria might read before returning from
///   [`init`](Self::init), including the objective when a check requires it and
///   [`GradientState::gradient`](crate::core::state::GradientState::gradient)
///   for first-order solvers. After every successful
///   [`next_iter`](Self::next_iter), the same fields must again
///   correspond to the *current* [`State::param`].
/// - **Implementor must:** report mid-iteration failures such as line-search
///   bailout through [`SolverStep::termination`]. Use
///   [`check_convergence`](Self::check_convergence) for solver-owned checks
///   on the published state at an iteration boundary.
///
/// # Eval counting
///
/// Solvers do **not** maintain eval counters by hand. Every cost/
/// gradient/residual/Jacobian/Hessian call goes through the
/// [`Problem`] wrapper, which bumps
/// [`EvalCounts`](crate::core::problem::EvalCounts) on the wrapper
/// before delegating to the user's problem. The
/// [`Executor`](crate::core::executor::Executor) mirrors those counts
/// onto the state's [`crate::CountsMirror::cost_evals`]/
/// [`GradientState::gradient_evals`](crate::core::state::GradientState::gradient_evals)
/// after every successful [`init`](Self::init)/
/// [`next_iter`](Self::next_iter); see
/// [`CountsMirror`](crate::core::state::CountsMirror) for the per-state
/// mapping.
///
/// # Error type
///
/// The associated [`Error`](Self::Error) is the **hard-abort** error
/// type the solver propagates out of [`init`](Self::init) and
/// [`next_iter`](Self::next_iter). Concrete impls set
/// `type Error = P::Error;` (or `<P as Residual>::Error` for NLLS
/// solvers) so the user's typed problem error flows untouched out of
/// [`Executor::run`](crate::core::executor::Executor::run). Soft per-point
/// rejection still travels through `Ok(f64::INFINITY)`; see the
/// [`problem`](crate::core::problem) module docs.
pub trait Solver<P, S: State> {
    /// Hard-abort error type, mirroring the underlying problem's
    /// `type Error`. See the [trait docs](Self#error-type).
    type Error;

    /// Initialize the supplied state in place before the iteration loop.
    ///
    /// # Contract
    ///
    /// - **Implementor must:** when returning [`SolverInit::Ready`] or a
    ///   resumable stop, seed every state field that termination criteria or downstream
    ///   [`next_iter`](Self::next_iter) calls will read at iteration zero.
    ///   This includes
    ///   [`GradientState::gradient`](crate::core::state::GradientState::gradient)
    ///   for first-order solvers and the parallel cost array for
    ///   [`SimplexState`](crate::core::state::SimplexState) solvers.
    ///   Termination criteria run *before* the first
    ///   [`next_iter`](Self::next_iter) call (see the
    ///   [`executor`](crate::core::executor) module docs), so an
    ///   already-optimal initial point must be detectable from the state
    ///   `init` returns.
    /// - **Implementor may:** return [`SolverInit::Stopped`] with coherent
    ///   progress, including a seed with only the evaluations available so far.
    ///   The executor publishes that progress and honors the stop before
    ///   boundary checks. Publication validation still applies when enabled.
    /// - **Implementor must:** treat each initialization as a fresh run. Reset
    ///   evolving model, component, RNG, and convergence history while retaining
    ///   configured settings. Reset shared progress, including when handed a
    ///   state from an earlier run. Evaluate the seed for a step-ready
    ///   outcome. A solver with explicit [initial evaluation reuse](InitializeWithEvaluation)
    ///   can use a matching supplied evaluation. Exact checkpoints skip
    ///   initialization and preserve solver, state, and counts together.
    /// - **Implementor may:** return `Err` to hard-abort initialization.
    ///   [`Executor::run`](crate::core::executor::Executor::run) propagates the
    ///   error and discards the state without publishing progress.
    fn init(
        &mut self,
        _problem: &mut Problem<P>,
        _state: &mut S,
    ) -> Result<SolverInit<S::Float>, Self::Error> {
        Ok(SolverInit::Ready)
    }

    /// Advance one iteration.
    ///
    /// # Contract
    ///
    /// - **Implementor must:** update the state so its
    ///   [`State::current_record`], [`State::param`], and (if `S: GradientState`)
    ///   [`GradientState::gradient`](crate::core::state::GradientState::gradient)
    ///   are mutually consistent at the new iterate. Termination
    ///   criteria evaluated *before* the next iteration assume these
    ///   fields agree.
    /// - **Implementor must:** return a [`SolverStep`] with independent
    ///   completion and termination fields. `completed: true` increments the
    ///   iteration counter, including when `termination` is present. A partial
    ///   stopping step publishes coherent progress without incrementing it.
    ///   Numerical failure and safeguards belong in [`Termination`].
    /// - **Implementor may:** return `Err` to hard-abort the run. The executor discards
    ///   the state; the executor exposes counts but promises no recoverable
    ///   checkpoint or final observation.
    /// - **Implementor must (composition, adapter-problem inner only):**
    ///   when running an inner solver against an *adapter problem*
    ///   (e.g. [`LogBarrier`](crate::core::barrier::LogBarrier),
    ///   [`AugmentedLagrangian`](crate::core::augmented_lagrangian::AugmentedLagrangian)),
    ///   i.e. a freshly constructed inner [`Problem`], fold the
    ///   inner wrapper's
    ///   [`EvalCounts`](crate::core::problem::EvalCounts) back into the
    ///   outer's via
    ///   [`EvalCounts::add`](crate::core::problem::EvalCounts::add) on
    ///   [`Problem::counts_mut`]. When the inner shares the outer's
    ///   wrapper (same problem type, passed via `&mut`), counts flow
    ///   through automatically and no roll-up is needed. See
    ///   [the composition contracts](crate::core::inner::InnerExecutor#composition-contracts)
    ///   for stop routing and history resets.
    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut S,
    ) -> Result<SolverStep<S::Float>, Self::Error>;

    /// Reset per-run convergence history without changing algorithm state.
    ///
    /// Called for fresh runs and local-search segments.
    /// Exact solver-aware checkpoint resumes retain this history.
    fn reset_convergence(&mut self) {}

    /// Whether the current boundary can enter cost- and step-change checks.
    ///
    /// Return `true` after initialization to seed their history. Solvers that
    /// can reject every trial in an iteration must return `false` at that
    /// boundary, then `true` after an accepted step. Rejection must not update
    /// the checks' history or turn an unchanged iterate into convergence.
    /// Gradient checks and solver-native convergence tests remain active.
    ///
    /// The default preserves observation of every boundary for existing
    /// implementations. Wrappers should forward this hook to their solver.
    fn should_check_iterate_change(&self) -> bool {
        true
    }

    /// Check convergence at an initialized iteration boundary.
    ///
    /// Called after execution controls and application hooks, starting at
    /// iteration zero. Return `Some` to stop at the current boundary.
    /// Stateful checks must be idempotent at the same boundary.
    /// Model-dependent checks may still run inside `next_iter` when their
    /// diagnostics become available.
    fn check_convergence(
        &mut self,
        _problem: &Problem<P>,
        _state: &S,
    ) -> Option<Termination<S::Float>> {
        None
    }

    /// Check native convergence when the caller supplied a gradient rule.
    ///
    /// Solvers with a default gradient test can suppress it here while
    /// retaining their other native tests.
    #[doc(hidden)]
    fn check_convergence_with_gradient_override(
        &mut self,
        problem: &Problem<P>,
        state: &S,
    ) -> Option<Termination<S::Float>> {
        self.check_convergence(problem, state)
    }
}
