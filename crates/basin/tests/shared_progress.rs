//! External solvers use shared storage through Basin's public API.

#[path = "support/backend_aliases.rs"]
mod backend_aliases;

use basin::core::executor::run_loop_with_control;
use basin::core::math::{
    NormSquared, Scalar, ScaleInPlace, ScaledAdd, VectorLen,
};
use basin::{
    CostFunction, CountsMirror, EvalCounts, EvaluatedGradientState,
    EvaluatedState, EvaluationKind, Executor, FirstOrderState, Gradient,
    GradientDimensionMismatch, GradientState, PointState, Problem,
    RawEvaluationState, RunControl, Solver, State, TerminationCode,
};
use std::convert::Infallible;
use std::marker::PhantomData;

struct Sphere<V, F>(PhantomData<(V, F)>);

impl<V: NormSquared<F>, F: Scalar> basin::Constraints for Sphere<V, F> {
    type Set = basin::NoConstraints;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new()
    }
}
impl<V: NormSquared<F>, F: Scalar> CostFunction for Sphere<V, F> {
    type Param = V;
    type Output = F;
    type Error = Infallible;

    fn cost(&self, x: &V) -> Result<F, Infallible> {
        Ok(x.norm_squared())
    }
}

impl<V: Clone + NormSquared<F> + ScaleInPlace<F>, F: Scalar> Gradient
    for Sphere<V, F>
{
    type Gradient = V;

    fn gradient(&self, x: &V) -> Result<V, Infallible> {
        let mut gradient = x.clone();
        gradient.scale_in_place(F::one() + F::one());
        Ok(gradient)
    }
}

// Deliberately not Clone: owned continuation must retain solver machinery.
#[derive(Default)]
struct Descent {
    steps: u64,
    init_calls: u64,
}

impl<P, V, F> Solver<P, FirstOrderState<V, F>> for Descent
where
    P: Gradient<Param = V, Output = F, Gradient = V>,
    V: Clone + VectorLen + ScaledAdd<F>,
    F: Scalar,
{
    type Error = P::Error;

    fn init(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut FirstOrderState<V, F>,
    ) -> Result<basin::SolverInit<F>, Self::Error> {
        self.steps = 0;
        self.init_calls += 1;
        state.reset();
        let x = state.param().clone();
        let (cost, gradient) = problem.cost_and_gradient(&x)?;
        state.replace(x, cost, gradient).unwrap();
        Ok(basin::SolverInit::Ready)
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut FirstOrderState<V, F>,
    ) -> Result<basin::SolverStep<F>, Self::Error> {
        let (x, _, gradient) = state.current().unwrap();
        let mut next = x.clone();
        next.scaled_add(-F::from_f64(0.25).unwrap(), gradient);
        let (cost, gradient) = problem.cost_and_gradient(&next)?;
        state.replace(next, cost, gradient).unwrap();
        self.steps += 1;
        Ok(basin::SolverStep::completed())
    }
}

fn backend_round_trip<V, F>(seed: V)
where
    V: Clone + VectorLen + NormSquared<F> + ScaleInPlace<F> + ScaledAdd<F>,
    F: Scalar,
{
    let initial_cost = seed.norm_squared();
    let result = Executor::new(
        Sphere(PhantomData),
        Descent::default(),
        FirstOrderState::new(seed.clone()),
    )
    .require_evaluated_state()
    .max_evaluations(EvaluationKind::Gradient, 100)
    .target_objective(-F::one())
    .no_objective_improvement(100, F::zero())
    .max_iter(3)
    .run_with_solver()
    .unwrap();
    let state = result.state;
    assert_eq!(state.iter(), 3);
    assert_eq!(result.solver.steps, 3);
    assert_eq!(result.counts.cost_evals, 4);
    assert_eq!(result.counts.gradient_evals, 4);
    assert_eq!(state.counts(), &result.counts);
    assert_eq!(state.raw_counts(), &result.counts);
    assert_eq!(
        state.evaluated_record().unwrap().1,
        state.current_record().unwrap().cost.unwrap()
    );
    assert_eq!(
        state.current_gradient_record().unwrap().2.vec_len(),
        state.param().vec_len()
    );
    assert_eq!(
        state.selected_record().unwrap().cost.unwrap(),
        state.selected_record().unwrap().cost.unwrap()
    );
    let best_evals = if initial_cost == F::zero() { 1 } else { 4 };
    assert_eq!(state.best_counts().unwrap().cost_evals, best_evals);
    assert_eq!(state.best_counts().unwrap().gradient_evals, best_evals);
    assert_eq!(
        state.current_record().unwrap().cost.unwrap(),
        initial_cost / F::from_f64(64.0).unwrap()
    );
    assert_eq!(
        state.best().unwrap().1,
        state.current_record().unwrap().cost.unwrap()
    );
    assert_eq!(state.gradient().unwrap().vec_len(), state.param().vec_len());

    let point_result =
        Executor::new(Sphere(PhantomData), Halve, PointState::new(seed))
            .require_evaluated_state()
            .max_evaluations(EvaluationKind::Cost, 100)
            .max_iter(3)
            .run_with_solver()
            .unwrap();
    assert_eq!(
        point_result.state.current_record().unwrap().cost.unwrap(),
        state.current_record().unwrap().cost.unwrap()
    );
    assert_eq!(point_result.state.iter(), 3);
    assert_eq!(point_result.state.counts(), &point_result.counts);
    assert_eq!(point_result.counts.cost_evals, 4);
    assert_eq!(point_result.counts.gradient_evals, 0);
    assert_eq!(
        point_result
            .state
            .selected_record()
            .unwrap()
            .counts
            .cost_evals,
        best_evals
    );
}

struct Halve;

impl<P, V, F> Solver<P, PointState<V, F>> for Halve
where
    P: CostFunction<Param = V, Output = F>,
    V: Clone + ScaleInPlace<F>,
    F: Scalar,
{
    type Error = P::Error;

    fn init(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut PointState<V, F>,
    ) -> Result<basin::SolverInit<F>, Self::Error> {
        state.reset();
        let x = state.param().clone();
        let cost = problem.cost(&x)?;
        state.replace(x, cost);
        Ok(basin::SolverInit::Ready)
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut PointState<V, F>,
    ) -> Result<basin::SolverStep<F>, Self::Error> {
        let mut x = state.param().clone();
        x.scale_in_place(F::from_f64(0.5).unwrap());
        let cost = problem.cost(&x)?;
        state.replace(x, cost);
        Ok(basin::SolverStep::completed())
    }
}

#[test]
fn vec_backends() {
    backend_round_trip::<_, f64>(vec![2.0, 4.0]);
    backend_round_trip::<_, f32>(vec![2.0, 4.0]);
    backend_round_trip::<_, f64>(vec![]);
}

#[cfg(feature = "nalgebra_all")]
#[test]
fn nalgebra_backends() {
    use backend_aliases::nalgebra::DVector;
    backend_round_trip::<_, f64>(DVector::from_vec(vec![2.0, 4.0]));
    backend_round_trip::<_, f32>(DVector::from_vec(vec![2.0, 4.0]));
}

#[cfg(feature = "ndarray_all")]
#[test]
fn ndarray_backends() {
    use backend_aliases::ndarray::Array1;
    backend_round_trip::<_, f64>(Array1::from_vec(vec![2.0, 4.0]));
    backend_round_trip::<_, f32>(Array1::from_vec(vec![2.0, 4.0]));
}

#[cfg(feature = "faer_all")]
#[test]
fn faer_backends() {
    use backend_aliases::faer::Col;
    backend_round_trip::<_, f64>(Col::from_fn(2, |i| [2.0, 4.0][i]));
    backend_round_trip::<_, f32>(Col::from_fn(2, |i| [2.0, 4.0][i]));
}

#[test]
fn seed_and_invalid_costs_do_not_establish_an_incumbent() {
    let mut state = PointState::new(1.0);
    assert_eq!(state.param(), &1.0);
    assert!(state.current().is_none());
    assert!(state.best().is_none());
    assert!(state.best_counts().is_none());
    for cost in [f64::INFINITY, f64::NAN] {
        state.replace(2.0, cost);
        state.publish_selection();
        assert!(state.current().is_some());
        assert!(state.best().is_none());
    }
    state.replace(3.0, f64::NEG_INFINITY);
    state.publish_selection();
    assert_eq!(state.best(), Some((&3.0, f64::NEG_INFINITY)));
}

#[test]
fn gradient_replacement_is_atomic_and_reset_retains_only_the_seed() {
    let mut state = FirstOrderState::new(vec![1.0, 2.0]);
    assert!(state.current().is_none());
    assert!(state.gradient().is_none());
    state.replace(vec![1.0, 2.0], 5.0, vec![2.0, 4.0]).unwrap();
    state.mirror(&all_counts());
    state.increment_iter();
    state.publish_selection();
    let before = state.clone();
    assert_eq!(
        state.replace(vec![3.0, 4.0], 25.0, vec![6.0]),
        Err(GradientDimensionMismatch {
            param_len: 2,
            gradient_len: 1
        })
    );
    assert_eq!(state, before);
    state.reset();
    assert_eq!(state.param(), &[1.0, 2.0]);
    assert!(state.current().is_none());
    assert!(state.gradient().is_none());
    assert!(state.best().is_none());
    assert_eq!(state.iter(), 0);
    assert_eq!(state.counts(), &EvalCounts::default());
    // A fresh solve can use a different dimension.
    state.replace(vec![3.0], 9.0, vec![6.0]).unwrap();
}

fn all_counts() -> EvalCounts {
    let mut counts = EvalCounts::default();
    counts.cost_evals = 2;
    counts.gradient_evals = 3;
    counts.residual_evals = 5;
    counts.jacobian_evals = 7;
    counts.hessian_evals = 11;
    counts.hessian_product_evals = 13;
    counts
}

#[test]
fn counts_preserve_categories_without_folding() {
    let counts = all_counts();
    let mut point = PointState::new(vec![1.0]);
    point.replace(vec![1.0], 1.0);
    point.mirror(&counts);
    point.publish_selection();
    assert_eq!(point.counts(), &counts);
    assert_eq!(point.best_counts(), Some(&counts));
    assert_eq!(point.cost_evals(), 2);
    assert_eq!(point.selected_record().unwrap().counts.cost_evals, 2);

    let mut first = FirstOrderState::new(vec![1.0]);
    first.replace(vec![1.0], 1.0, vec![2.0]).unwrap();
    first.mirror(&counts);
    first.publish_selection();
    assert_eq!(first.counts(), &counts);
    assert_eq!(first.best_counts(), Some(&counts));
    assert_eq!(first.cost_evals(), 2);
    assert_eq!(first.gradient_evals(), 3);
    assert_eq!(first.selected_record().unwrap().counts.cost_evals, 2);
    assert_eq!(first.best_gradient_evals(), 3);
}

#[test]
fn nonmonotone_and_equal_cost_publications_retain_matching_history() {
    let mut state = PointState::new(vec![1.0]);
    state.replace(vec![1.0], 1.0);
    state.mirror(&all_counts());
    state.publish_selection();
    for (x, cost) in [(2.0, 4.0), (-1.0, 1.0), (3.0, f64::NAN)] {
        state.replace(vec![x], cost);
        state.increment_iter();
        state.mirror(&{
            let mut counts = all_counts();
            counts.cost_evals = 100;
            counts
        });
        state.publish_selection();
        state.publish_selection();
        assert_eq!(state.best(), Some((&vec![1.0], 1.0)));
        assert_eq!(state.selected_record().unwrap().iter, 0);
        assert_eq!(state.best_counts(), Some(&all_counts()));
    }
    state.reset_selection();
    assert!(state.best().is_none());
    assert_eq!(state.iter(), 3);
    assert!(state.current().unwrap().1.is_nan());
}

#[test]
fn fresh_reuse_resets_progress_and_checkpoint_resume_preserves_it() {
    for pause in [0, 2] {
        let mut stepper = Executor::new(
            Sphere(PhantomData),
            Descent::default(),
            FirstOrderState::new(vec![8.0]),
        )
        .into_stepper()
        .unwrap();
        for _ in 0..pause {
            stepper.step().unwrap();
        }
        let checkpoint = stepper.into_checkpoint().unwrap();
        let resumed =
            Executor::resume_from_checkpoint(Sphere(PhantomData), checkpoint)
                .max_iter(4)
                .run_with_solver()
                .unwrap();
        let direct = Executor::new(
            Sphere(PhantomData),
            Descent::default(),
            FirstOrderState::new(vec![8.0]),
        )
        .max_iter(4)
        .run_with_solver()
        .unwrap();
        assert_eq!(resumed.state, direct.state);
        assert_eq!(resumed.counts, direct.counts);
        assert_eq!(resumed.solver.init_calls, 1);
        assert_eq!(resumed.solver.steps, 4);

        let seed = resumed.state.param().clone();
        let fresh =
            Executor::new(Sphere(PhantomData), resumed.solver, resumed.state)
                .max_iter(1)
                .run_with_solver()
                .unwrap();
        let expected = Executor::new(
            Sphere(PhantomData),
            Descent::default(),
            FirstOrderState::new(seed),
        )
        .max_iter(1)
        .run_with_solver()
        .unwrap();
        assert_eq!(fresh.state, expected.state);
        assert_eq!(fresh.solver.steps, 1);
        assert_eq!(fresh.solver.init_calls, 2);
    }
}

#[test]
fn nested_runs_mirror_only_their_own_work() {
    let mut problem = Problem::new(Sphere(PhantomData));
    problem.cost(&vec![10.0]).unwrap();
    let mut solver = Descent::default();
    let result = run_loop_with_control(
        &mut problem,
        FirstOrderState::new(vec![2.0]),
        &mut solver,
        &mut RunControl::new().max_iter(2),
    )
    .unwrap();
    assert_eq!(problem.counts().cost_evals, 4);
    assert_eq!(result.state.counts().cost_evals, 3);
    assert_eq!(result.state.counts().gradient_evals, 3);
}

struct FallibleIdentity;

impl basin::Constraints for FallibleIdentity {
    type Set = basin::NoConstraints;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new()
    }
}
impl CostFunction for FallibleIdentity {
    type Param = f64;
    type Output = f64;
    type Error = &'static str;

    fn cost(&self, x: &f64) -> Result<f64, Self::Error> {
        if *x == 100.0 {
            panic!("panicking probe");
        }
        if *x == 99.0 {
            Err("failed probe")
        } else {
            Ok(*x)
        }
    }
}

struct Probe {
    panic_in_callback: bool,
    hard_error: bool,
}

impl Solver<FallibleIdentity, PointState<f64>> for Probe {
    type Error = &'static str;

    fn init(
        &mut self,
        problem: &mut Problem<FallibleIdentity>,
        state: &mut PointState<f64>,
    ) -> Result<basin::SolverInit<f64>, Self::Error> {
        state.reset();
        let x = *state.param();
        state.replace(x, problem.cost(&x)?);
        Ok(basin::SolverInit::Ready)
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<FallibleIdentity>,
        state: &mut PointState<f64>,
    ) -> Result<basin::SolverStep<f64>, Self::Error> {
        state.replace(-2.0, problem.cost(&-2.0)?);
        // Unpublished probes still count, including the failing one.
        problem.cost(&-10.0)?;
        if self.panic_in_callback {
            problem.cost(&100.0)?;
        }
        let error = problem.cost(&99.0).unwrap_err();
        if self.hard_error {
            return Err(error);
        }
        Ok(basin::SolverStep::stopped(
            basin::Termination::numerical_failure(
                "External solver reported a numerical failure.",
            ),
        ))
    }
}

#[test]
fn mid_step_stop_stamps_final_counts_without_completing_an_iteration() {
    let result = Executor::new(
        FallibleIdentity,
        Probe {
            panic_in_callback: false,
            hard_error: false,
        },
        PointState::new(2.0),
    )
    .run_with_solver()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverFailed);
    assert_eq!(result.state.iter(), 0);
    assert_eq!(result.state.best(), Some((&-2.0, -2.0)));
    assert_eq!(result.state.selected_record().unwrap().iter, 0);
    assert_eq!(result.state.selected_record().unwrap().counts.cost_evals, 4);
    assert_eq!(result.state.best_counts(), Some(&result.counts));
    assert_eq!(result.counts.cost_evals, 4);
}

#[test]
fn hard_error_cannot_yield_a_checkpoint_of_partial_progress() {
    let mut stepper = Executor::new(
        FallibleIdentity,
        Probe {
            panic_in_callback: false,
            hard_error: true,
        },
        PointState::new(2.0),
    )
    .into_stepper()
    .unwrap();
    assert_eq!(stepper.step(), Err("failed probe"));
    assert_eq!(stepper.counts().cost_evals, 4);
    assert!(stepper.into_checkpoint().is_none());
}

#[test]
fn boundary_hook_panic_preserves_the_last_checkpoint() {
    let mut stepper = Executor::new(
        Sphere::<Vec<f64>, f64>(PhantomData),
        Halve,
        PointState::new(vec![4.0]),
    )
    .stop_when(|state| {
        assert_eq!(state.iter(), 0, "panicking boundary hook");
        None
    })
    .into_stepper()
    .unwrap();

    assert_eq!(stepper.step().unwrap(), basin::StepOutcome::Continue);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        stepper.step()
    }));
    assert!(result.is_err());
    let checkpoint = stepper.into_checkpoint().unwrap();
    assert_eq!(checkpoint.state().iter(), 1);
    assert_eq!(checkpoint.counts().cost_evals, 2);
    let resumed = Executor::resume_from_checkpoint(
        Sphere::<Vec<f64>, f64>(PhantomData),
        checkpoint,
    )
    .max_iter(2)
    .run()
    .unwrap();
    assert_eq!(resumed.state.param(), &vec![1.0]);
    assert_eq!(resumed.counts.cost_evals, 3);
}

#[test]
fn callback_panic_discards_unpublished_progress() {
    let mut stepper = Executor::new(
        FallibleIdentity,
        Probe {
            panic_in_callback: true,
            hard_error: false,
        },
        PointState::new(2.0),
    )
    .into_stepper()
    .unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        stepper.step()
    }));
    assert!(result.is_err());
    assert_eq!(stepper.counts().cost_evals, 4);
    assert!(stepper.into_checkpoint().is_none());
}

#[test]
fn failed_inner_step_keeps_attempts_on_the_shared_problem() {
    let mut problem = Problem::new(FallibleIdentity);
    problem.cost(&3.0).unwrap();
    let mut inner = basin::InnerExecutor::new(Probe {
        panic_in_callback: false,
        hard_error: true,
    });
    assert!(matches!(
        inner.run(&mut problem, PointState::new(2.0)),
        Err("failed probe")
    ));
    assert_eq!(problem.counts().cost_evals, 5);
}

#[test]
fn nonfinite_cost_does_not_choose_a_termination_reason() {
    for seed in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let result = Executor::new(
            FallibleIdentity,
            Probe {
                panic_in_callback: false,
                hard_error: false,
            },
            PointState::new(seed),
        )
        .max_iter(0)
        .run()
        .unwrap();
        assert_eq!(result.report.code(), TerminationCode::MaxIter);
        assert_eq!(result.state.best().is_some(), seed == f64::NEG_INFINITY);
    }
}

#[cfg(feature = "serde")]
#[test]
fn serde_preserves_seeds_records_and_raw_history_for_both_scalars() {
    fn round_trip<S>(state: &S)
    where
        S: serde::Serialize
            + serde::de::DeserializeOwned
            + PartialEq
            + std::fmt::Debug,
    {
        let bytes = postcard::to_allocvec(state).unwrap();
        let (decoded, remaining): (S, _) =
            postcard::take_from_bytes(&bytes).unwrap();
        assert!(remaining.is_empty());
        assert_eq!(&decoded, state);
    }

    fn check<F: Scalar + serde::Serialize + serde::de::DeserializeOwned>() {
        let mut point = PointState::new(vec![F::one()]);
        round_trip(&point);
        point.replace(vec![F::one()], F::one());
        point.mirror(&all_counts());
        point.publish_selection();
        point.replace(vec![F::zero()], F::infinity());
        point.increment_iter();
        round_trip(&point);

        let mut first = FirstOrderState::new(vec![F::one()]);
        round_trip(&first);
        first
            .replace(vec![F::one()], F::one(), vec![F::one()])
            .unwrap();
        first.mirror(&all_counts());
        first.publish_selection();
        first
            .replace(vec![F::zero()], F::infinity(), vec![F::zero()])
            .unwrap();
        first.increment_iter();
        round_trip(&first);
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn segment_reset_retains_complete_records_and_clears_bookkeeping() {
    let mut counts = EvalCounts::default();
    counts.cost_evals = 3;
    counts.gradient_evals = 5;
    counts.residual_evals = 7;
    counts.jacobian_evals = 11;
    counts.hessian_evals = 13;
    counts.hessian_product_evals = 17;
    let mut point = PointState::new(vec![2.0]);
    point.replace(vec![2.0], 4.0);
    point.increment_iter();
    point.mirror(&counts);
    point.publish_selection();
    point.reset_progress();
    assert_eq!(point.current(), Some((&vec![2.0], 4.0)));
    assert_eq!(point.iter(), 0);
    assert_eq!(point.counts(), &EvalCounts::default());
    assert!(point.best().is_none());
    assert!(point.best_counts().is_none());
    point.publish_selection();
    assert_eq!(point.selected_record().unwrap().iter, 0);
    assert_eq!(point.best_counts(), Some(&EvalCounts::default()));

    let mut first_order = FirstOrderState::new(vec![2.0]);
    first_order.replace(vec![2.0], 4.0, vec![4.0]).unwrap();
    first_order.increment_iter();
    first_order.mirror(&counts);
    first_order.publish_selection();
    first_order.reset_progress();
    assert_eq!(first_order.current(), Some((&vec![2.0], 4.0, &vec![4.0])));
    assert_eq!(first_order.iter(), 0);
    assert_eq!(first_order.counts(), &EvalCounts::default());
    assert!(first_order.best().is_none());
    assert!(first_order.best_counts().is_none());
}
