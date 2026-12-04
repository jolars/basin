use crate::core::inner::{InitialState, WarmStart};
use crate::{
    Convergence, Problem, Solver, SolverInit, SolverStep, State, Termination,
};

/// A solver with a caller-supplied numerical convergence check.
///
/// The check sees the solver and published state at the usual convergence
/// boundary, after execution controls, application stops, and the solver's
/// own checks. Return convergence evidence when the additional test passes.
/// Read diagnostics through the solver's getters. Keep comparison history in
/// the returned closure and make repeated checks at a boundary idempotent.
///
/// The factory runs on the first eligible check of a fresh run or local-search
/// segment. An in-memory checkpoint retains any active closure and its history.
pub struct WithConvergenceCheck<So, M, C> {
    solver: So,
    make: M,
    check: Option<C>,
}

impl<So, M: FnMut() -> C, C> WithConvergenceCheck<So, M, C> {
    /// Add a check, using a factory to create fresh history for each run.
    pub fn new(solver: So, make: M) -> Self {
        Self {
            solver,
            make,
            check: None,
        }
    }

    /// Inspect the wrapped solver and its diagnostics.
    pub fn solver(&self) -> &So {
        &self.solver
    }

    /// Recover the wrapped solver.
    pub fn into_solver(self) -> So {
        self.solver
    }
}

impl<P, S, So, M, C> Solver<P, S> for WithConvergenceCheck<So, M, C>
where
    S: State,
    So: Solver<P, S>,
    M: FnMut() -> C,
    C: FnMut(&So, &S) -> Option<Convergence<S::Float>>,
{
    type Error = So::Error;

    fn init(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut S,
    ) -> Result<SolverInit<S::Float>, Self::Error> {
        self.check = None;
        self.solver.init(problem, state)
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut S,
    ) -> Result<SolverStep<S::Float>, Self::Error> {
        self.solver.next_iter(problem, state)
    }

    fn reset_convergence(&mut self) {
        self.check = None;
        self.solver.reset_convergence();
    }

    fn should_check_iterate_change(&self) -> bool {
        self.solver.should_check_iterate_change()
    }

    fn check_convergence(
        &mut self,
        problem: &Problem<P>,
        state: &S,
    ) -> Option<Termination<S::Float>> {
        self.solver.check_convergence(problem, state).or_else(|| {
            self.check.get_or_insert_with(&mut self.make)(&self.solver, state)
                .map(Termination::Converged)
        })
    }

    fn check_convergence_with_gradient_override(
        &mut self,
        problem: &Problem<P>,
        state: &S,
    ) -> Option<Termination<S::Float>> {
        self.solver
            .check_convergence_with_gradient_override(problem, state)
            .or_else(|| {
                self.check.get_or_insert_with(&mut self.make)(
                    &self.solver,
                    state,
                )
                .map(Termination::Converged)
            })
    }
}

impl<V, So: InitialState<V>, M, C> InitialState<V>
    for WithConvergenceCheck<So, M, C>
{
    type State = So::State;

    fn seed(&self, x: &V) -> Self::State {
        self.solver.seed(x)
    }
}

impl<V, So: WarmStart<V>, M, C> WarmStart<V>
    for WithConvergenceCheck<So, M, C>
{
}
