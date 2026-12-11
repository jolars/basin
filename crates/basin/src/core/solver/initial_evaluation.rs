use crate::{
    InitialState, Problem, Scalar, State, Termination, VectorIndex, VectorLen,
};

use super::{Solver, SolverInit, SolverStep};

/// A point and its objective value for explicit reuse during initialization.
///
/// The caller supplies the value from the same objective and data that the
/// solver will use, including any problem adapters. Reuse assumes a repeat
/// evaluation at that point would return the same value and that the caller
/// does not depend on running the callback again.
#[derive(Debug)]
pub struct EvaluatedCost<V, F: Scalar = f64> {
    point: V,
    cost: F,
}

impl<V, F: Scalar> EvaluatedCost<V, F> {
    /// Pair an evaluated point with its objective value.
    pub fn new(point: V, cost: F) -> Self {
        Self { point, cost }
    }

    /// Return the supplied cost if it is finite and the finite coordinates
    /// match exactly, including the sign of zero.
    ///
    /// For projected solvers, pass the point that would reach the callback
    /// after projection.
    pub fn cost_at(&self, point: &V) -> Option<F>
    where
        V: VectorLen + VectorIndex<F>,
    {
        let n = point.vec_len();
        (self.cost.is_finite()
            && self.point.vec_len() == n
            && (0..n).all(|i| {
                let expected = point.get_scalar(i);
                let supplied = self.point.get_scalar(i);
                expected.is_finite()
                    && expected == supplied
                    && expected.is_sign_negative()
                        == supplied.is_sign_negative()
            }))
        .then_some(self.cost)
    }
}

/// Initialize a fresh run with an explicitly supplied evaluation of type `E`.
///
/// Implementors follow the fresh-run contract of [`Solver::init`]. Validate
/// the supplied evaluation against the actual point and data shape used at
/// initialization. Evaluate normally if the supplied data cannot be reused.
/// Charge callback requests through [`Problem`] as usual. A reused value
/// contributes no callback request to the new run.
pub trait InitializeWithEvaluation<P, S: State, E>: Solver<P, S> {
    /// Initialize once with the supplied evaluation.
    fn init_with_evaluation(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut S,
        evaluation: E,
    ) -> Result<SolverInit<S::Float>, Self::Error>;
}

/// A solver with a one-shot evaluation for its next initialization.
///
/// The first initialization attempt consumes the evaluation, including when
/// it falls back to fresh evaluation or returns an error. Subsequent fresh
/// runs use ordinary initialization. Exact checkpoint continuation retains
/// the initialized solver and state. With `serde`, only the inner solver is
/// serialized. Pending evaluations are transient.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(deserialize = "So: serde::Deserialize<'de>"))
)]
pub struct WithInitialEvaluation<So, E> {
    solver: So,
    #[cfg_attr(feature = "serde", serde(skip))]
    evaluation: Option<E>,
}

impl<So, E> WithInitialEvaluation<So, E> {
    /// Supply an evaluation for the solver's next initialization.
    pub fn new(solver: So, evaluation: E) -> Self {
        Self {
            solver,
            evaluation: Some(evaluation),
        }
    }

    /// Borrow the inner solver, including its diagnostics.
    pub fn solver(&self) -> &So {
        &self.solver
    }

    /// Recover the inner solver.
    pub fn into_solver(self) -> So {
        self.solver
    }
}

impl<V, So: InitialState<V>, E> InitialState<V>
    for WithInitialEvaluation<So, E>
{
    type State = So::State;

    fn seed(&self, x: &V) -> Self::State {
        self.solver.seed(x)
    }
}

impl<P, S, So, E> Solver<P, S> for WithInitialEvaluation<So, E>
where
    S: State,
    So: InitializeWithEvaluation<P, S, E>,
{
    type Error = So::Error;

    fn init(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut S,
    ) -> Result<SolverInit<S::Float>, Self::Error> {
        match self.evaluation.take() {
            Some(evaluation) => {
                self.solver.init_with_evaluation(problem, state, evaluation)
            }
            None => self.solver.init(problem, state),
        }
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut S,
    ) -> Result<SolverStep<S::Float>, Self::Error> {
        self.solver.next_iter(problem, state)
    }

    fn reset_convergence(&mut self) {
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
        self.solver.check_convergence(problem, state)
    }

    fn check_convergence_with_gradient_override(
        &mut self,
        problem: &Problem<P>,
        state: &S,
    ) -> Option<Termination<S::Float>> {
        self.solver
            .check_convergence_with_gradient_override(problem, state)
    }
}
