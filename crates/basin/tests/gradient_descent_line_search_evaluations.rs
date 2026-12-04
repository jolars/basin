use std::cell::{Cell, RefCell};
use std::convert::Infallible;
use std::fmt::Debug;

use basin::{
    ConvergenceCriterion, ConvergenceTest, CostFunction, Dot, Executor,
    FirstOrderState, Gradient, GradientDescent, GradientState, LineSearch,
    LineSearchContext, LineSearchResult, MoreThuente, NegInPlace, NormInfinity,
    NormSquared, Scalar, ScaleInPlace, ScaledAdd, Termination, TerminationCode,
    Wolfe,
};

#[derive(Debug, PartialEq)]
enum Stop {
    TargetReached,
    GradientFailed,
}

struct Calls<V> {
    costs: RefCell<Vec<V>>,
    gradients: Cell<u64>,
}

impl<V> Default for Calls<V> {
    fn default() -> Self {
        Self {
            costs: RefCell::new(Vec::new()),
            gradients: Cell::new(0),
        }
    }
}

struct Sphere<'a, V, F = f64> {
    calls: &'a Calls<V>,
    target: Option<F>,
    fail_gradient_at: Option<u64>,
}

impl<'a, V, F> Sphere<'a, V, F> {
    fn new(calls: &'a Calls<V>) -> Self {
        Self {
            calls,
            target: None,
            fail_gradient_at: None,
        }
    }
}

impl<V: NormSquared<F> + Clone, F: Scalar> basin::Constraints
    for Sphere<'_, V, F>
{
    type Set = basin::NoConstraints;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new()
    }
}
impl<V: NormSquared<F> + Clone, F: Scalar> CostFunction for Sphere<'_, V, F> {
    type Param = V;
    type Output = F;
    type Error = Stop;

    fn cost(&self, x: &V) -> Result<F, Stop> {
        self.calls.costs.borrow_mut().push(x.clone());
        let cost = x.norm_squared();
        if self.target.is_some_and(|target| cost <= target) {
            return Err(Stop::TargetReached);
        }
        Ok(cost)
    }
}

impl<V: NormSquared<F> + ScaleInPlace<F> + Clone, F: Scalar> Gradient
    for Sphere<'_, V, F>
{
    type Gradient = V;

    fn gradient(&self, x: &V) -> Result<V, Stop> {
        let calls = self.calls.gradients.get() + 1;
        self.calls.gradients.set(calls);
        if self.fail_gradient_at == Some(calls) {
            return Err(Stop::GradientFailed);
        }
        let mut gradient = x.clone();
        gradient.scale_in_place(F::one() + F::one());
        Ok(gradient)
    }
}

// Exercise the compatibility fallback and reproduce the previous evaluation
// behavior while using the same production line search for trial selection.
struct StepOnly<L>(L);

impl<P, V, F: basin::Scalar, L: LineSearch<P, V, F>> LineSearch<P, V, F>
    for StepOnly<L>
{
    type Error = L::Error;

    fn search(
        &mut self,
        context: &mut LineSearchContext<'_, P, V, F>,
    ) -> Result<LineSearchResult<V, F>, Self::Error> {
        Ok(match self.0.search(context)? {
            LineSearchResult::Accepted { step, .. } => {
                LineSearchResult::Step(step)
            }
            result => result,
        })
    }
}

fn check_reuse<V, F>(start: V)
where
    F: Scalar,
    V: Clone
        + Debug
        + PartialEq
        + NormInfinity<F>
        + NormSquared<F>
        + Dot<F>
        + ScaledAdd<F>
        + NegInPlace
        + ScaleInPlace<F>
        + basin::VectorLen,
{
    let calls = Calls::default();
    let result = Executor::new(
        Sphere::<_, F>::new(&calls),
        GradientDescent::with_line_search(MoreThuente::new()),
        FirstOrderState::new(start.clone()),
    )
    .max_iter(2)
    .run()
    .unwrap();
    let old_calls = Calls::default();
    let old = Executor::new(
        Sphere::<_, F>::new(&old_calls),
        GradientDescent::with_line_search(StepOnly(MoreThuente::new())),
        FirstOrderState::new(start.clone()),
    )
    .max_iter(2)
    .run()
    .unwrap();

    assert_eq!(result.iter(), 2);
    assert_eq!(result.report.code(), TerminationCode::MaxIter);
    assert_eq!(result.param(), old.param());
    assert_eq!(
        result.current_record().unwrap().cost.unwrap(),
        old.current_record().unwrap().cost.unwrap()
    );
    assert_eq!(result.state.gradient(), old.state.gradient());
    assert_eq!(result.cost_evals(), 5);
    assert_eq!(result.state.gradient_evals(), 5);
    assert_eq!(calls.costs.borrow().len(), 5);
    assert_eq!(calls.gradients.get(), 5);
    assert_eq!(old.cost_evals(), 7);
    assert_eq!(old.state.gradient_evals(), 7);
    let mut distinct = old_calls.costs.into_inner();
    distinct.dedup();
    assert_eq!(*calls.costs.borrow(), distinct);

    let expected_cost = start.norm_squared() * F::from_f64(1e-12).unwrap();
    let tolerance = F::from_f64(1e-3).unwrap() * expected_cost;
    assert!(
        (result.current_record().unwrap().cost.unwrap() - expected_cost).abs()
            <= tolerance
    );
    assert_eq!(
        result.current_record().unwrap().cost.unwrap(),
        result.param().norm_squared()
    );
    let mut gradient = result.param().clone();
    gradient.scale_in_place(F::one() + F::one());
    assert_eq!(result.state.gradient(), Some(&gradient));
}

#[test]
fn retained_evaluations_vec() {
    check_reuse::<_, f64>(vec![1.0; 20]);
}

#[test]
fn retained_evaluations_f32() {
    check_reuse::<_, f32>(vec![1.0, 2.0]);
}

#[cfg(feature = "nalgebra_all")]
#[test]
fn retained_evaluations_nalgebra() {
    check_reuse::<_, f64>(backend_aliases::nalgebra::DVector::from_vec(vec![
        1.0, 2.0,
    ]));
}

#[cfg(feature = "ndarray_all")]
#[test]
fn retained_evaluations_ndarray() {
    check_reuse::<_, f64>(backend_aliases::ndarray::Array1::from_vec(vec![
        1.0, 2.0,
    ]));
}

#[cfg(feature = "faer_all")]
#[test]
fn retained_evaluations_faer() {
    check_reuse::<_, f64>(backend_aliases::faer::Col::from_fn(2, |i| {
        (i + 1) as f64
    }));
}

#[test]
fn backtracking_reuses_the_accepted_cost() {
    let calls = Calls::default();
    let result = Executor::from_start(
        Sphere::new(&calls),
        GradientDescent::with_line_search(basin::Backtracking::new()),
        vec![1.0, 2.0],
    )
    .max_iter(1)
    .run()
    .unwrap();
    assert_eq!(
        *calls.costs.borrow(),
        [vec![1.0, 2.0], vec![-1.0, -2.0], vec![0.0, 0.0]]
    );
    assert_eq!(result.cost_evals(), 3);
    assert_eq!(result.state.gradient_evals(), 2);
    assert_eq!(result.state.gradient(), Some(&vec![0.0, 0.0]));
    assert_eq!(result.current_record().unwrap().cost, Some(0.0));
}

#[test]
fn sphere_target_interrupt_uses_five_cost_and_four_gradient_calls() {
    let calls = Calls::default();
    let mut problem = Sphere::new(&calls);
    problem.target = Some(1e-6);
    let result = Executor::new(
        problem,
        GradientDescent::with_line_search(MoreThuente::new()),
        FirstOrderState::new(vec![1.0; 20]),
    )
    .max_iter(10)
    .run();

    assert!(matches!(result, Err(Stop::TargetReached)));
    assert_eq!(calls.costs.borrow().len(), 5);
    assert_eq!(calls.gradients.get(), 4);
    assert!(calls.costs.borrow().last().unwrap().norm_squared() <= 1e-6);
}

#[test]
fn fixed_steps_check_the_infinity_norm_in_both_precisions() {
    fn check<F: Scalar>(tolerance: F) {
        let half = F::from_f64(0.5).unwrap();
        for (start, iterations) in [(tolerance * half, 0), (tolerance, 1)] {
            let calls = Calls::default();
            let result = Executor::from_start(
                Sphere::new(&calls),
                GradientDescent::new(half * half),
                [start, -start],
            )
            .max_iter(2)
            .run()
            .unwrap();

            assert_eq!(result.iter(), iterations);
            assert_eq!(result.cost_evals(), iterations + 1);
            assert_eq!(result.counts.gradient_evals, iterations + 1);
            let Termination::Converged(stop) = result.report.termination else {
                panic!("expected gradient convergence");
            };
            assert_eq!(
                stop.criteria(),
                &[ConvergenceCriterion::upper_bound(
                    ConvergenceTest::AbsoluteGradientInfinity,
                    tolerance,
                    tolerance,
                    tolerance,
                    None,
                )],
            );
        }
    }

    check(1e-8_f64);
    check(1e-6_f32);
}

#[test]
fn explicit_euclidean_tolerance_replaces_the_default() {
    let calls = Calls::default();
    let result = Executor::from_start(
        Sphere::new(&calls),
        GradientDescent::new(0.25).with_absolute_gradient_l2_tolerance(1e-8),
        vec![5e-9, -5e-9],
    )
    .max_iter(2)
    .run()
    .unwrap();
    assert_eq!(result.iter(), 1);
    assert_eq!(result.report.code(), TerminationCode::GradientTolerance);
}

#[test]
fn momentum_evaluates_the_actual_point() {
    let calls = Calls::default();
    let result = Executor::new(
        Sphere::new(&calls),
        GradientDescent::with_line_search(MoreThuente::new().alpha_init(0.25))
            .with_momentum(0.5),
        FirstOrderState::new(vec![1.0, 2.0]),
    )
    .max_iter(3)
    .run()
    .unwrap();

    // The second search accepts x0/4, but accumulated velocity lands at zero.
    assert_eq!(result.iter(), 2);
    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    assert_eq!(result.param(), &[0.0, 0.0]);
    assert_eq!(result.current_record().unwrap().cost.unwrap(), 0.0);
    assert_eq!(result.state.gradient().unwrap(), &[0.0, 0.0]);
    assert_eq!(calls.costs.borrow()[3], vec![0.25, 0.5]);
    assert_eq!(calls.costs.borrow()[4], vec![0.0, 0.0]);
    assert_eq!(result.cost_evals(), 5);
    assert_eq!(result.state.gradient_evals(), 5);
}

#[test]
fn stationary_start_skips_line_search() {
    for start in [vec![0.0, 0.0], vec![5e-9, -5e-9]] {
        let calls = Calls::default();
        let result = Executor::from_start(
            Sphere::new(&calls),
            GradientDescent::with_line_search(FailedSearch),
            start.clone(),
        )
        .max_iter(1)
        .run()
        .unwrap();

        assert_eq!(result.iter(), 0);
        assert_eq!(result.report.code(), TerminationCode::SolverConverged);
        assert_eq!(result.param(), &start);
        assert_eq!(result.cost_evals(), 1);
        assert_eq!(result.counts.gradient_evals, 1);
    }
}

struct PenalizedQuadratic;

impl CostFunction for PenalizedQuadratic {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(0.5 * x[0] * x[0] + 1000.0 * x[0].min(0.0).powi(4))
    }
}

impl Gradient for PenalizedQuadratic {
    type Gradient = Vec<f64>;

    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok(vec![x[0] + 4000.0 * x[0].min(0.0).powi(3)])
    }
}

#[test]
fn wolfe_exhaustion_uses_the_decreasing_trial() {
    let search = Wolfe::new()
        .alpha_init(0.75)
        .with_curvature_coefficient(0.1)
        .max_iter(1);
    let result = Executor::from_start(
        PenalizedQuadratic,
        GradientDescent::with_line_search(search),
        vec![1.0],
    )
    .max_iter(1)
    .run()
    .unwrap();

    assert_eq!(result.iter(), 1);
    assert_eq!(result.param(), &[0.25]);
    assert_eq!(result.current_record().unwrap().cost, Some(0.03125));
    assert_eq!(result.state.gradient().unwrap(), &[0.25]);
    assert_eq!(result.cost_evals(), 2);
    assert_eq!(result.counts.gradient_evals, 2);
}

#[test]
fn more_thuente_exhaustion_stops_without_an_iteration() {
    let calls = Calls::default();
    let result = Executor::from_start(
        Sphere::new(&calls),
        GradientDescent::with_line_search(MoreThuente::new().maxfev(0)),
        vec![1.0],
    )
    .max_iter(1)
    .run()
    .unwrap();

    assert_eq!(result.iter(), 0);
    assert_eq!(result.report.code(), TerminationCode::SolverFailed);
    assert_eq!(result.param(), &[1.0]);
    assert_eq!(result.current_record().unwrap().cost, Some(1.0));
    assert_eq!(result.state.gradient().unwrap(), &[2.0]);
    assert_eq!(result.cost_evals(), 1);
    assert_eq!(result.counts.gradient_evals, 1);
}

struct ShiftedQuadratic;

impl CostFunction for ShiftedQuadratic {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(1.0 + 0.5 * x[0].powi(2))
    }
}

impl Gradient for ShiftedQuadratic {
    type Gradient = Vec<f64>;

    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok(x.clone())
    }
}

#[test]
fn equal_cost_fallback_can_reach_stationarity() {
    fn check<L: LineSearch<ShiftedQuadratic, Vec<f64>, Error = Infallible>>(
        search: L,
    ) {
        let start = 1.04e-8;
        let result = Executor::from_start(
            ShiftedQuadratic,
            GradientDescent::with_line_search(search),
            vec![start],
        )
        .max_iter(2)
        .run()
        .unwrap();

        assert_eq!(result.iter(), 1);
        assert!(result.report.termination.is_converged());
        assert_eq!(result.param(), &[start - 0.05 * start]);
        assert_eq!(result.current_record().unwrap().cost, Some(1.0));
        assert_eq!(result.cost_evals(), 2);
        assert_eq!(result.counts.gradient_evals, 2);
    }

    check(Wolfe::new().alpha_max(0.05));
    check(MoreThuente::new().alpha_init(0.05).maxfev(1));
}

#[test]
fn zero_step_without_an_evaluation_keeps_a_complete_state() {
    let calls = Calls::default();
    let result = Executor::new(
        Sphere::new(&calls),
        GradientDescent::with_line_search(MoreThuente::new())
            .with_absolute_gradient_infinity_tolerance(None),
        FirstOrderState::new(vec![0.0, 0.0]),
    )
    .max_iter(1)
    .run()
    .unwrap();

    assert_eq!(result.param(), &[0.0, 0.0]);
    assert_eq!(result.current_record().unwrap().cost.unwrap(), 0.0);
    assert_eq!(result.state.gradient().unwrap(), &[0.0, 0.0]);
    assert_eq!(result.cost_evals(), 2);
    assert_eq!(result.state.gradient_evals(), 2);
}

struct FailedSearch;

impl<P: CostFunction, V> LineSearch<P, V> for FailedSearch {
    type Error = P::Error;

    fn search(
        &mut self,
        _: &mut LineSearchContext<'_, P, V>,
    ) -> Result<LineSearchResult<V>, Self::Error> {
        Ok(LineSearchResult::Failed)
    }
}

#[test]
fn soft_failure_restores_cost_and_gradient() {
    for beta in [0.0, 0.5] {
        let calls = Calls::default();
        let result = Executor::new(
            Sphere::new(&calls),
            GradientDescent::with_line_search(FailedSearch).with_momentum(beta),
            FirstOrderState::new(vec![1.0, 2.0]),
        )
        .max_iter(1)
        .run()
        .unwrap();

        assert_eq!(result.report.code(), TerminationCode::SolverFailed);
        assert_eq!(result.param(), &[1.0, 2.0]);
        assert_eq!(result.current_record().unwrap().cost.unwrap(), 5.0);
        assert_eq!(result.state.gradient().unwrap(), &[2.0, 4.0]);
        assert_eq!(result.cost_evals(), 1);
        assert_eq!(result.state.gradient_evals(), 1);
    }
}

#[test]
fn gradient_error_in_line_search_propagates() {
    let calls = Calls::default();
    let mut problem = Sphere::new(&calls);
    problem.fail_gradient_at = Some(2);
    let result = Executor::new(
        problem,
        GradientDescent::with_line_search(MoreThuente::new()),
        FirstOrderState::new(vec![1.0, 2.0]),
    )
    .max_iter(1)
    .run();
    assert!(matches!(result, Err(Stop::GradientFailed)));
    assert_eq!(calls.gradients.get(), 2);
}

#[path = "support/backend_aliases.rs"]
mod backend_aliases;
