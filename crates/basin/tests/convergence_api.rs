use basin::{
    CostFunction, Executor, FirstOrderState, Gradient, GradientDescent,
    NelderMead, TerminationCode,
};

struct Sphere;

impl basin::Constraints for Sphere {
    type Set = basin::NoConstraints;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new()
    }
}
impl CostFunction for Sphere {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = std::convert::Infallible;

    fn cost(&self, x: &Self::Param) -> Result<f64, Self::Error> {
        Ok(x.iter().map(|x| x * x).sum())
    }
}

impl Gradient for Sphere {
    type Gradient = Vec<f64>;

    fn gradient(&self, x: &Self::Param) -> Result<Self::Gradient, Self::Error> {
        Ok(x.iter().map(|x| 2.0 * x).collect())
    }
}

struct ConstantCost;

impl basin::Constraints for ConstantCost {
    type Set = basin::NoConstraints;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new()
    }
}
impl CostFunction for ConstantCost {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = std::convert::Infallible;

    fn cost(&self, _: &Vec<f64>) -> Result<f64, Self::Error> {
        Ok(0.0)
    }
}

impl Gradient for ConstantCost {
    type Gradient = Vec<f64>;

    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
        Ok(vec![0.0; x.len()])
    }
}

#[test]
fn exact_step_checks_allow_overflowing_parameter_norms() {
    for (absolute, relative, expected) in [
        (Some(0.0), None, TerminationCode::ParamTolerance),
        (None, Some(0.0), TerminationCode::RelativeParamTolerance),
    ] {
        let solver = GradientDescent::new(0.1)
            .with_absolute_gradient_infinity_tolerance(None)
            .with_absolute_step_tolerance(absolute)
            .with_relative_iterate_change_tolerance(relative);
        let result = Executor::from_start(ConstantCost, solver, vec![1e200])
            .max_iter(2)
            .run()
            .unwrap();
        assert_eq!(result.report.code(), expected);
        assert_eq!(result.iter(), 1);
    }
}

#[test]
fn relative_step_checks_scale_large_parameters_before_taking_the_norm() {
    struct Linear;

    impl basin::Constraints for Linear {
        type Set = basin::NoConstraints;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new()
        }
    }
    impl CostFunction for Linear {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = std::convert::Infallible;
        fn cost(&self, x: &Vec<f64>) -> Result<f64, Self::Error> {
            Ok(x[1])
        }
    }
    impl Gradient for Linear {
        type Gradient = Vec<f64>;
        fn gradient(&self, _: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
            Ok(vec![0.0, 1.0])
        }
    }
    for (tolerance, expected) in [
        (0.0, TerminationCode::MaxIter),
        (1e-300, TerminationCode::MaxIter),
        (1e-200, TerminationCode::RelativeParamTolerance),
    ] {
        let solver = GradientDescent::new(0.5)
            .with_relative_iterate_change_tolerance(tolerance);
        let result = Executor::from_start(Linear, solver, vec![1e200, 1.0])
            .max_iter(2)
            .run()
            .unwrap();
        assert_eq!(result.report.code(), expected);
    }
}

#[test]
fn step_checks_reject_nonfinite_steps() {
    for nonfinite in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let solver = GradientDescent::<_, Vec<f64>>::new(0.1)
            .with_absolute_step_tolerance(1e200)
            .with_relative_iterate_change_tolerance(1.0);
        let result =
            Executor::from_start(ConstantCost, solver, vec![nonfinite])
                .max_iter(2)
                .run()
                .unwrap();
        assert_eq!(result.report.code(), TerminationCode::MaxIter);
    }
}

#[test]
fn simplex_cost_check_does_not_require_vector_norms() {
    use basin::{ScaleInPlace, ScaledAdd, SimplexProgress};

    #[derive(Clone)]
    struct Minimal(f64);
    impl basin::VectorLen for Minimal {
        fn vec_len(&self) -> usize {
            1
        }
    }
    impl basin::VectorIndex for Minimal {
        fn get_scalar(&self, _: usize) -> f64 {
            self.0
        }
        fn set_scalar(&mut self, _: usize, value: f64) {
            self.0 = value;
        }
    }
    impl ScaleInPlace for Minimal {
        fn scale_in_place(&mut self, scale: f64) {
            self.0 *= scale;
        }
    }
    impl ScaledAdd for Minimal {
        fn scaled_add(&mut self, scale: f64, other: &Self) {
            self.0 += scale * other.0;
        }
    }
    struct MinimalSphere;

    impl basin::Constraints for MinimalSphere {
        type Set = basin::NoConstraints;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new()
        }
    }
    impl CostFunction for MinimalSphere {
        type Param = Minimal;
        type Output = f64;
        type Error = std::convert::Infallible;
        fn cost(&self, x: &Minimal) -> Result<f64, Self::Error> {
            Ok(x.0 * x.0)
        }
    }

    for (tolerance, expected) in [
        (Some(0.0), TerminationCode::SimplexTolerance),
        (None, TerminationCode::MaxIter),
    ] {
        let solver = NelderMead::new()
            .with_absolute_simplex_size_tolerance(None)
            .with_relative_simplex_size_tolerance(None)
            .with_relative_simplex_cost_tolerance(None)
            .with_absolute_simplex_cost_tolerance(1.0)
            .with_absolute_simplex_cost_tolerance(tolerance);
        let result = Executor::new(
            MinimalSphere,
            solver,
            SimplexProgress::from_simplex(vec![Minimal(-1.0), Minimal(1.0)]),
        )
        .max_iter(1)
        .run()
        .unwrap();
        assert_eq!(result.report.code(), expected);
    }
}

#[test]
fn simplex_group_preserves_settings_in_both_setter_orders() {
    use basin::SimplexProgress;

    for (size, cost, vertices, expected) in [
        (Some(0.0), Some(0.0), [-1.0, 1.0], TerminationCode::MaxIter),
        (Some(1.0), Some(0.0), [1.0, 2.0], TerminationCode::MaxIter),
        (
            Some(2.0),
            Some(0.0),
            [-1.0, 1.0],
            TerminationCode::SimplexTolerance,
        ),
        (
            None,
            Some(0.0),
            [-1.0, 1.0],
            TerminationCode::SimplexTolerance,
        ),
        (
            Some(1.0),
            None,
            [1.0, 2.0],
            TerminationCode::SimplexTolerance,
        ),
        (None, None, [1.0, 2.0], TerminationCode::MaxIter),
    ] {
        let size_first = NelderMead::new()
            .with_relative_simplex_size_tolerance(None)
            .with_relative_simplex_cost_tolerance(None)
            .with_absolute_simplex_size_tolerance(100.0)
            .with_absolute_simplex_cost_tolerance(100.0)
            .with_absolute_simplex_size_tolerance(size)
            .with_absolute_simplex_cost_tolerance(cost);
        let cost_first = NelderMead::new()
            .with_relative_simplex_cost_tolerance(None)
            .with_relative_simplex_size_tolerance(None)
            .with_absolute_simplex_cost_tolerance(cost)
            .with_absolute_simplex_size_tolerance(size);
        for solver in [size_first, cost_first] {
            let result = Executor::new(
                Sphere,
                solver,
                SimplexProgress::from_simplex(
                    vertices.map(|x| vec![x]).to_vec(),
                ),
            )
            .max_iter(1)
            .run()
            .unwrap();
            assert_eq!(result.report.code(), expected);
        }
    }
}

#[test]
fn solver_gradient_tolerance_stops_before_first_step() {
    let solver =
        GradientDescent::new(0.1).with_absolute_gradient_l2_tolerance(1e-8);
    let result = Executor::from_start(Sphere, solver, vec![0.0])
        .run()
        .unwrap();
    assert_eq!(result.report.code(), TerminationCode::GradientTolerance);
    assert_eq!(result.iter(), 0);
    assert_eq!(result.cost_evals(), 1);
}

#[test]
fn repeated_setters_replace_and_none_disables() {
    let solver = GradientDescent::new(0.1)
        .with_absolute_gradient_l2_tolerance(100.0)
        .with_absolute_gradient_l2_tolerance(None);
    let result = Executor::from_start(Sphere, solver, vec![1.0])
        .max_iter(2)
        .run()
        .unwrap();
    assert_eq!(result.report.code(), TerminationCode::MaxIter);
    assert_eq!(result.iter(), 2);
}

#[test]
fn direct_budget_observes_initialization() {
    let result =
        Executor::from_start(Sphere, GradientDescent::new(0.1), vec![1.0])
            .max_evaluations(basin::EvaluationKind::Cost, 0)
            .run()
            .unwrap();
    assert_eq!(result.report.code(), TerminationCode::MaxEvaluations);
    assert_eq!(result.cost_evals(), 1);
    assert_eq!(result.iter(), 0);
}

#[test]
fn custom_stop_sees_initialized_state() {
    let result =
        Executor::from_start(Sphere, GradientDescent::new(0.1), vec![1.0])
            .stop_when(|state: &FirstOrderState<Vec<f64>>| {
                (basin::State::current_record(state).unwrap().cost.unwrap()
                    == 1.0)
                    .then(|| basin::ApplicationStop::new("user_requested"))
            })
            .run()
            .unwrap();
    assert_eq!(result.report.code(), TerminationCode::UserRequested);
    assert_eq!(result.iter(), 0);
}

#[test]
fn simplex_settings_converge_together() {
    let solver = NelderMead::new()
        .with_absolute_simplex_size_tolerance(1e-8)
        .with_absolute_simplex_cost_tolerance(1e-10);
    let result = Executor::from_start(Sphere, solver, vec![1.0, -2.0])
        .run()
        .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SimplexTolerance);
    assert!(result.current_record().unwrap().cost.unwrap() < 1e-12);
}

#[test]
fn relative_gradient_history_resets_for_fresh_borrowed_runs() {
    use basin::{Problem, RunControl, run_loop_with_control};
    let mut solver =
        GradientDescent::new(0.1).with_relative_gradient_tolerance(0.25);
    let mut control = RunControl::new().max_iter(100);
    let mut problem = Problem::new(Sphere);
    for start in [1.0, 100.0, 0.001] {
        let result = run_loop_with_control(
            &mut problem,
            FirstOrderState::new(vec![start]),
            &mut solver,
            &mut control,
        )
        .unwrap();
        assert_eq!(
            result.report.code(),
            TerminationCode::RelativeGradientTolerance
        );
        assert_eq!(result.iter(), 7);
        assert_eq!(result.cost_evals(), 8);
    }
}

#[test]
fn exact_resume_preserves_relative_gradient_anchor() {
    use basin::{Checkpoint, Problem, RunControl, run_loop_with_control};
    let mut solver =
        GradientDescent::new(0.1).with_relative_gradient_tolerance(0.25);
    let mut problem = Problem::new(Sphere);
    let first = run_loop_with_control(
        &mut problem,
        FirstOrderState::new(vec![1.0]),
        &mut solver,
        &mut RunControl::new().max_iter(3),
    )
    .unwrap();
    let checkpoint =
        Checkpoint::from_parts(solver, first.state, *problem.counts());
    let exact = Executor::resume_from_checkpoint(Sphere, checkpoint)
        .max_iter(100)
        .run()
        .unwrap();
    assert_eq!(exact.iter(), 7);
    assert_eq!(
        exact.report.code(),
        TerminationCode::RelativeGradientTolerance
    );
}

#[test]
fn repeated_boundary_checks_do_not_create_zero_changes() {
    use basin::{
        Checkpoint, CountsMirror, Problem, RunControl, Solver,
        run_loop_with_control,
    };
    let mut solver = GradientDescent::new(0.1)
        .with_absolute_step_tolerance(0.0)
        .with_absolute_cost_change_tolerance(0.0);
    let mut problem = Problem::new(Sphere);
    let mut first = run_loop_with_control(
        &mut problem,
        FirstOrderState::new(vec![1.0]),
        &mut solver,
        &mut RunControl::new().max_iter(1),
    )
    .unwrap();
    assert_eq!(solver.check_convergence(&problem, &first.state), None);
    // An extra request updates the counts at the same solver boundary.
    problem.cost(first.param()).unwrap();
    first.state.mirror(problem.counts());
    assert_eq!(solver.check_convergence(&problem, &first.state), None);
    let checkpoint =
        Checkpoint::from_parts(solver, first.state, *problem.counts());
    let resumed = Executor::resume_from_checkpoint(Sphere, checkpoint)
        .max_iter(2)
        .run()
        .unwrap();
    assert_eq!(resumed.report.code(), TerminationCode::MaxIter);
}

#[test]
fn inner_stop_factory_restarts_history_and_counts() {
    use basin::{InnerExecutor, Problem, State};
    let mut inner = InnerExecutor::new(GradientDescent::new(0.1))
        .max_evaluations(basin::EvaluationKind::Gradient, 100)
        .stop_when_factory(|| {
            let mut calls = 0;
            move |_: &FirstOrderState<Vec<f64>>| {
                calls += 1;
                (calls == 3)
                    .then(|| basin::ApplicationStop::new("user_requested"))
            }
        });
    let mut problem = Problem::new(Sphere);
    for _ in 0..2 {
        let result = inner
            .run(&mut problem, FirstOrderState::new(vec![1.0]))
            .unwrap();
        assert_eq!(result.report.code(), TerminationCode::UserRequested);
        assert_eq!(result.state.iter(), 2);
        assert_eq!(result.cost_evals(), 3);
    }
    assert_eq!(problem.counts().gradient_evals, 6);
}

#[test]
fn direct_budgets_take_precedence_over_convergence_and_hooks() {
    let solver =
        GradientDescent::new(0.1).with_absolute_gradient_l2_tolerance(0.0);
    let result = Executor::from_start(Sphere, solver, vec![0.0])
        .max_evaluations(basin::EvaluationKind::Gradient, 1)
        .stop_when(|_| Some(basin::ApplicationStop::new("user_requested")))
        .run()
        .unwrap();
    assert_eq!(result.report.code(), TerminationCode::MaxEvaluations);
    assert_eq!(result.iter(), 0);
}

#[test]
fn simplex_size_and_cost_are_an_and_group() {
    use basin::SimplexProgress;
    let solver = NelderMead::new()
        .with_absolute_simplex_size_tolerance(100.0)
        .with_absolute_simplex_cost_tolerance(0.0);
    let result = Executor::new(
        Sphere,
        solver,
        SimplexProgress::from_simplex(vec![vec![1.0], vec![2.0]]),
    )
    .max_iter(1)
    .run()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::MaxIter);
}

#[test]
#[allow(deprecated)] // Verify that the old zero-disable contract survives the migration.
fn native_zero_is_exact_and_none_disables() {
    use basin::{DenseMatrix, GaussNewton, Jacobian, Residual};
    struct Linear;

    impl basin::Constraints for Linear {
        type Set = basin::NoConstraints;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new()
        }
    }
    impl Residual for Linear {
        type Param = Vec<f64>;
        type Output = Vec<f64>;
        type Error = std::convert::Infallible;
        fn residual(&self, x: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
            Ok(x.clone())
        }
    }
    impl Jacobian for Linear {
        type Jacobian = DenseMatrix;
        fn jacobian(&self, _: &Vec<f64>) -> Result<DenseMatrix, Self::Error> {
            Ok(DenseMatrix::from_row_slice(1, 1, &[1.0]))
        }
    }
    let exact = Executor::from_start(
        Linear,
        GaussNewton::new().with_absolute_gradient_infinity_tolerance(0.0),
        vec![0.0],
    )
    .max_iter(1)
    .run()
    .unwrap();
    assert_eq!(exact.report.code(), TerminationCode::SolverConverged);
    let result = Executor::from_start(
        Linear,
        GaussNewton::new().with_absolute_gradient_infinity_tolerance(None),
        vec![0.0],
    )
    .max_iter(1)
    .run()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::MaxIter);
}

#[test]
fn nonfinite_gradient_is_not_convergence() {
    use basin::{InitialState, Problem, Solver};
    struct Nonfinite(f64);

    impl basin::Constraints for Nonfinite {
        type Set = basin::NoConstraints;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new()
        }
    }
    impl CostFunction for Nonfinite {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = std::convert::Infallible;
        fn cost(&self, _: &Vec<f64>) -> Result<f64, Self::Error> {
            Ok(0.0)
        }
    }
    impl Gradient for Nonfinite {
        type Gradient = Vec<f64>;
        fn gradient(&self, _: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
            Ok(vec![self.0])
        }
    }
    for gradient in [f64::INFINITY, f64::NAN] {
        let mut solver = GradientDescent::new(0.1);
        let mut problem = Problem::new(Nonfinite(gradient));
        let mut state = solver.seed(&vec![0.0]);
        assert!(solver.init(&mut problem, &mut state).unwrap().is_ready());
        assert_eq!(solver.check_convergence(&problem, &state), None);
        let mut configured = solver.with_relative_gradient_tolerance(1.0);
        assert_eq!(configured.check_convergence(&problem, &state), None);
    }
}

#[test]
fn cost_check_does_not_require_vector_norms() {
    use basin::{MiniBatchGradient, ScaleInPlace, ScaledAdd, Sgd};
    #[derive(Clone)]
    struct Minimal(f64);
    impl ScaledAdd for Minimal {
        fn scaled_add(&mut self, scale: f64, other: &Self) {
            self.0 += scale * other.0;
        }
    }
    impl ScaleInPlace for Minimal {
        fn scale_in_place(&mut self, scale: f64) {
            self.0 *= scale;
        }
    }
    struct MinimalSphere;

    impl basin::Constraints for MinimalSphere {
        type Set = basin::NoConstraints;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new()
        }
    }
    impl CostFunction for MinimalSphere {
        type Param = Minimal;
        type Output = f64;
        type Error = std::convert::Infallible;
        fn cost(&self, x: &Minimal) -> Result<f64, Self::Error> {
            Ok(x.0 * x.0)
        }
    }
    impl MiniBatchGradient for MinimalSphere {
        type Gradient = Minimal;
        fn n_samples(&self) -> usize {
            1
        }
        fn batch_gradient(
            &self,
            x: &Minimal,
            _: &[usize],
        ) -> Result<Minimal, Self::Error> {
            Ok(Minimal(2.0 * x.0))
        }
    }
    let solver = Sgd::new(0.1, 1, 42).with_absolute_cost_change_tolerance(1e-6);
    let result = Executor::from_start(MinimalSphere, solver, Minimal(1.0))
        .run()
        .unwrap();
    assert_eq!(result.report.code(), TerminationCode::CostTolerance);
}

#[cfg(feature = "serde")]
#[test]
fn configured_solver_and_inner_budgets_round_trip() {
    use basin::{
        EvaluationKind, ExecutionLimit, InnerExecutor, Problem, Termination,
    };
    use std::time::Duration;

    let inner = InnerExecutor::new(GradientDescent::new(0.1))
        .max_iter(0)
        .max_evaluations(EvaluationKind::Cost, 50)
        .max_evaluations(EvaluationKind::Cost, 1)
        .max_evaluations(EvaluationKind::Gradient, 0)
        .max_time(Duration::ZERO);
    let encoded = postcard::to_allocvec(&inner).unwrap();
    let (postcard, remaining): (
        InnerExecutor<FirstOrderState<Vec<f64>>, _>,
        _,
    ) = postcard::take_from_bytes(&encoded).unwrap();
    assert!(remaining.is_empty());

    let mut named = serde_json::to_value(&inner).unwrap();
    let json = serde_json::from_value(named.clone()).unwrap();
    let expected = [
        ExecutionLimit::Iterations {
            observed: 0,
            limit: 0,
        },
        ExecutionLimit::Evaluations {
            kind: EvaluationKind::Cost,
            observed: 1,
            limit: 1,
        },
        ExecutionLimit::Evaluations {
            kind: EvaluationKind::Gradient,
            observed: 1,
            limit: 0,
        },
    ];
    for mut configured in [inner, postcard, json] {
        let result = configured
            .run(&mut Problem::new(Sphere), FirstOrderState::new(vec![1.0]))
            .unwrap();
        let Termination::Limit(limits) = result.report.termination else {
            panic!("expected exhausted budgets");
        };
        assert_eq!(limits[..3], expected);
        assert!(matches!(
            limits[3..],
            [ExecutionLimit::Time {
                limit: Duration::ZERO,
                ..
            }]
        ));
    }

    named["limits"] =
        serde_json::json!({ "cost": 50, "gradient": null, "time": null });
    let restored = serde_json::from_value::<
        InnerExecutor<
            FirstOrderState<Vec<f64>>,
            GradientDescent<basin::Constant<f64>, Vec<f64>>,
        >,
    >(named);
    assert!(
        matches!(restored, Err(error) if error.to_string().contains("unknown field `cost`"))
    );
}

#[test]
fn projected_check_uses_each_inner_problems_bounds() {
    use basin::{
        Problem, ProjectedGradientDescent, RunControl, run_loop_with_control,
    };
    struct BoundedSphere {
        lower: Vec<f64>,
        upper: Vec<f64>,
    }

    impl basin::Constraints for BoundedSphere {
        type Set = basin::ConstraintSet<basin::BoxBounds<Vec<f64>>>;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new().with_bounds(basin::BoxBounds::new(
                Some(&self.lower),
                Some(&self.upper),
            ))
        }
    }
    impl CostFunction for BoundedSphere {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = std::convert::Infallible;
        fn cost(&self, x: &Vec<f64>) -> Result<f64, Self::Error> {
            Sphere.cost(x)
        }
    }
    impl Gradient for BoundedSphere {
        type Gradient = Vec<f64>;
        fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
            Sphere.gradient(x)
        }
    }

    let mut solver = ProjectedGradientDescent::new(0.1)
        .with_absolute_projected_gradient_tolerance(0.0);
    let mut control = RunControl::new().max_iter(1);
    for (lower, expected) in [
        (1.0, TerminationCode::ProjectedGradientTolerance),
        (0.0, TerminationCode::MaxIter),
    ] {
        let mut problem = Problem::new(BoundedSphere {
            lower: vec![lower],
            upper: vec![2.0],
        });
        let result = run_loop_with_control(
            &mut problem,
            FirstOrderState::new(vec![1.0]),
            &mut solver,
            &mut control,
        )
        .unwrap();
        assert_eq!(result.report.code(), expected);
    }
}

#[test]
fn projected_check_preserves_small_interior_gradients() {
    use basin::{
        BoxBounds, ConstraintDescription, ConstraintSet, Constraints,
        ProjectedGradientDescent, Scalar,
    };

    struct BoundedLinear<F> {
        lower: Vec<F>,
        upper: Vec<F>,
        slope: F,
    }

    impl<F> Constraints for BoundedLinear<F> {
        type Set = ConstraintSet<BoxBounds<Vec<F>>>;
        fn constraints(
            &self,
        ) -> <Self::Set as ConstraintDescription>::Borrowed<'_> {
            ConstraintSet::new().with_bounds(BoxBounds::new(
                Some(&self.lower),
                Some(&self.upper),
            ))
        }
    }

    impl<F: Scalar> CostFunction for BoundedLinear<F> {
        type Param = Vec<F>;
        type Output = F;
        type Error = std::convert::Infallible;

        fn cost(&self, x: &Vec<F>) -> Result<F, Self::Error> {
            Ok(self.slope * x[0])
        }
    }

    impl<F: Scalar> Gradient for BoundedLinear<F> {
        type Gradient = Vec<F>;

        fn gradient(&self, _: &Vec<F>) -> Result<Vec<F>, Self::Error> {
            Ok(vec![self.slope])
        }
    }

    fn check<F: Scalar>(x: F, slope: F, cutoff: F) {
        for slope in [slope, -slope] {
            assert_eq!(x - slope, x);
            let objective = |slope| BoundedLinear {
                lower: vec![F::zero()],
                upper: vec![x + x],
                slope,
            };
            for (slope, expected) in [
                (slope, TerminationCode::MaxIter),
                (cutoff, TerminationCode::ProjectedGradientTolerance),
                (F::zero(), TerminationCode::ProjectedGradientTolerance),
            ] {
                let result = Executor::from_start(
                    objective(slope),
                    ProjectedGradientDescent::new(F::one()),
                    vec![x],
                )
                .max_iter(1)
                .run()
                .unwrap();
                assert_eq!(result.report.code(), expected, "slope={slope:?}");
            }
            for (slope, tolerance, expected) in [
                (cutoff, None, TerminationCode::MaxIter),
                (cutoff, Some(F::zero()), TerminationCode::MaxIter),
                (
                    slope,
                    Some(slope.abs()),
                    TerminationCode::ProjectedGradientTolerance,
                ),
            ] {
                let result = Executor::from_start(
                    objective(slope),
                    ProjectedGradientDescent::new(F::one())
                        .with_absolute_projected_gradient_tolerance(tolerance),
                    vec![x],
                )
                .max_iter(1)
                .run()
                .unwrap();
                assert_eq!(
                    result.report.code(),
                    expected,
                    "tolerance={tolerance:?}"
                );
            }
        }
    }

    check(1000.0_f32, 1e-5, 1e-6);
    check(1e9_f64, 4e-8, 1e-8);
}

#[cfg(feature = "serde")]
#[test]
fn serialized_checkpoint_preserves_observed_convergence_history() {
    use basin::{
        Checkpoint, Problem, RunControl, Solver, run_loop_with_control,
    };
    fn round_trip<T: serde::Serialize + serde::de::DeserializeOwned>(
        value: &T,
    ) -> T {
        let bytes = postcard::to_allocvec(value).unwrap();
        postcard::take_from_bytes(&bytes).unwrap().0
    }
    let mut solver = GradientDescent::new(0.1)
        .with_absolute_step_tolerance(0.25)
        .with_absolute_cost_change_tolerance(0.5);
    let mut problem = Problem::new(Sphere);
    // The budget stops at the first boundary that meets both tolerances.
    let first = run_loop_with_control(
        &mut problem,
        FirstOrderState::new(vec![1.0, 2.0]),
        &mut solver,
        &mut RunControl::new().max_iter(4),
    )
    .unwrap();
    assert_eq!(first.report.code(), TerminationCode::MaxIter);
    let convergence = solver.check_convergence(&problem, &first.state).unwrap();
    let checkpoint =
        Checkpoint::from_parts(solver, first.state, *problem.counts());
    let restored = round_trip(&checkpoint);
    let direct = Executor::resume_from_checkpoint(Sphere, checkpoint)
        .run()
        .unwrap();
    let decoded = Executor::resume_from_checkpoint(Sphere, restored)
        .run()
        .unwrap();
    assert_eq!(direct.iter(), 4);
    assert_eq!(direct.report.termination, convergence);
    assert_eq!(direct.report, decoded.report);
    assert_eq!(direct.param(), decoded.param());
    assert_eq!(direct.cost_evals(), decoded.cost_evals());
}
