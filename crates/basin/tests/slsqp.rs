use basin::CountsMirror as _;
use basin::{
    CostFunction, DenseMatrix, EvaluationKind, ExecutionLimit, Executor,
    Gradient, GradientState, InnerExecutor, Problem, RawEvaluationState,
    SelectedFirstOrderState, Slsqp, Solver, State, Termination,
    TerminationCode,
};
use std::convert::Infallible;

#[derive(Clone)]
struct EqualityQuadratic;

impl basin::Constraints for EqualityQuadratic {
    type Set = basin::ConstraintSet<
        basin::NoBounds,
        basin::NoLinearConstraints,
        basin::NonlinearBlocks<basin::NonlinearBlock, basin::NoNonlinearBlock>,
    >;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new().with_nonlinear_equalities(1)
    }
}
impl CostFunction for EqualityQuadratic {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok((x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2))
    }
}
impl Gradient for EqualityQuadratic {
    type Gradient = Vec<f64>;
    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok(vec![2.0 * (x[0] - 1.0), 2.0 * (x[1] - 2.0)])
    }
}
impl basin::NonlinearEqualityValues for EqualityQuadratic {
    type Param = Vec<f64>;
    type Values = Vec<f64>;
    type Error = Infallible;
    fn nonlinear_equalities(
        &self,
        x: &Self::Param,
    ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>> {
        { Ok(Some(vec![x[0] + x[1] - 1.0])) }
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
impl EqualityQuadratic {
    /// Access this problem's nonlinear equalities.
    pub fn nonlinear_equalities(
        &self,
        x: &[f64],
    ) -> Result<Option<Vec<f64>>, Infallible> {
        Ok(Some(vec![x[0] + x[1] - 1.0]))
    }
}
impl basin::ConstraintJacobian for EqualityQuadratic {
    type Param = Vec<f64>;
    type Jacobian = DenseMatrix;
    type Error = Infallible;
    fn constraint_jacobian(
        &self,
        _: &Self::Param,
    ) -> Result<Self::Jacobian, basin::ConstraintSolveError<Self::Error>> {
        { Ok(DenseMatrix::from_row_slice(1, 2, &[1.0, 1.0])) }
            .map_err(basin::ConstraintSolveError::Evaluation)
    }
}

#[test]
fn borrowed_problem_solves_nonlinear_equality() {
    let problem = EqualityQuadratic;
    let result = Executor::from_start(
        &problem,
        Slsqp::new().with_absolute_accuracy_tolerance(1e-10),
        vec![3.0, -1.0],
    )
    .require_evaluated_state()
    .max_iter(100)
    .run_with_solver()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    let x = result.state.param();
    assert!(x[0].abs() < 1e-7, "{x:?}");
    assert!((x[1] - 1.0).abs() < 1e-7, "{x:?}");
    assert!(
        (result.state.current_record().unwrap().cost.unwrap() - 2.0).abs()
            < 1e-10
    );
    assert_eq!(
        result.state.gradient().unwrap(),
        &EqualityQuadratic.gradient(x).unwrap()
    );
    assert!(result.solver.constraint_violation().unwrap() < 1e-10);
    assert!(result.solver.stationarity().unwrap() < 1e-6);
    assert!(result.state.raw_counts().constraint_value_evals > 0);
    assert!(result.state.raw_counts().constraint_jacobian_evals > 0);
}

#[test]
fn optimal_seed_stops_at_iteration_zero() {
    let result = Executor::new(
        EqualityQuadratic,
        Slsqp::new(),
        SelectedFirstOrderState::new(vec![0.0, 1.0]),
    )
    .max_iter(10)
    .run_with_solver()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    assert_eq!(result.state.iter(), 0);
    assert_eq!(result.state.raw_counts().cost_evals, 1);
    assert_eq!(result.state.raw_counts().gradient_evals, 1);
}

use basin::{DenseMatrixFromFn, MatrixIndex, Scalar, VectorIndex, VectorLen};
#[path = "support/backend_aliases.rs"]
mod backend_aliases;

#[derive(Clone)]
struct Hs71<V, F> {
    make: fn(&[F]) -> V,
    lower: V,
    upper: V,
}
fn num<F: Scalar>(v: f64) -> F {
    F::from_f64(v).unwrap()
}
impl<V, F: Scalar> Hs71<V, F> {
    fn new(make: fn(&[F]) -> V) -> Self {
        Self {
            make,
            lower: make(&[F::one(); 4]),
            upper: make(&[num(5.); 4]),
        }
    }
}

impl<V: VectorIndex<F>, F: Scalar> basin::Constraints for Hs71<V, F> {
    type Set = basin::ConstraintSet<
        basin::BoxBounds<V>,
        basin::NoLinearConstraints,
        basin::NonlinearBlocks<basin::NonlinearBlock, basin::NonlinearBlock>,
    >;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new()
            .with_bounds(basin::BoxBounds::new(
                Some(&self.lower),
                Some(&self.upper),
            ))
            .with_nonlinear_equalities(1)
            .with_nonlinear_inequalities(1)
    }
}
impl<V: VectorIndex<F>, F: Scalar> CostFunction for Hs71<V, F> {
    type Param = V;
    type Output = F;
    type Error = Infallible;
    fn cost(&self, x: &V) -> Result<F, Infallible> {
        let [a, b, c, d] = std::array::from_fn(|i| x.get_scalar(i));
        Ok(a * d * (a + b + c) + c)
    }
}
impl<V: VectorIndex<F>, F: Scalar> Gradient for Hs71<V, F> {
    type Gradient = V;
    fn gradient(&self, x: &V) -> Result<V, Infallible> {
        let [a, b, c, d] = std::array::from_fn(|i| x.get_scalar(i));
        Ok((self.make)(&[
            d * (num::<F>(2.) * a + b + c),
            a * d,
            a * d + F::one(),
            a * (a + b + c),
        ]))
    }
}
impl<V: VectorIndex<F> + DenseMatrixFromFn<F>, F: Scalar>
    basin::NonlinearInequalityValues for Hs71<V, F>
{
    type Param = V;
    type Values = V;
    type Error = Infallible;
    fn nonlinear_inequalities(
        &self,
        x: &Self::Param,
    ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>> {
        {
            let product =
                (0..4).map(|i| x.get_scalar(i)).fold(F::one(), |a, b| a * b);
            Ok((self.make)(&[num::<F>(25.) - product]))
        }
        .map_err(basin::ConstraintSolveError::Evaluation)
    }
}
impl<V: VectorIndex<F> + DenseMatrixFromFn<F>, F: Scalar>
    basin::NonlinearEqualityValues for Hs71<V, F>
{
    type Param = V;
    type Values = V;
    type Error = Infallible;
    fn nonlinear_equalities(
        &self,
        x: &Self::Param,
    ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>> {
        {
            let squares = (0..4).map(|i| x.get_scalar(i).powi(2)).sum::<F>();
            Ok(Some((self.make)(&[squares - num::<F>(40.)])))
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

impl<V: VectorIndex<F> + DenseMatrixFromFn<F>, F: Scalar>
    basin::ConstraintJacobian for Hs71<V, F>
{
    type Param = V;
    type Jacobian = V::Matrix;
    type Error = Infallible;
    fn constraint_jacobian(
        &self,
        x: &Self::Param,
    ) -> Result<Self::Jacobian, basin::ConstraintSolveError<Self::Error>> {
        {
            Ok(V::dense_from_fn(2, 4, |i, j| {
                if i == 0 {
                    num::<F>(2.) * x.get_scalar(j)
                } else {
                    -(0..4)
                        .filter(|&k| k != j)
                        .map(|k| x.get_scalar(k))
                        .fold(F::one(), |a, b| a * b)
                }
            }))
        }
        .map_err(basin::ConstraintSolveError::Evaluation)
    }
}

#[test]
fn nested_constraint_budgets_use_per_run_counts() {
    let mut problem = Problem::new(Hs71::new(|x: &[f64]| x.to_vec()));
    let inner: InnerExecutor<SelectedFirstOrderState<Vec<f64>>, Slsqp> =
        InnerExecutor::new(Slsqp::new())
            .max_evaluations(EvaluationKind::Residual, 1)
            .max_evaluations(EvaluationKind::Jacobian, 1)
            .max_evaluations(EvaluationKind::ConstraintValues, 2)
            .max_evaluations(EvaluationKind::ConstraintJacobian, 1)
            .max_evaluations(EvaluationKind::TotalWork, 5);
    #[cfg(feature = "serde")]
    let inner: InnerExecutor<SelectedFirstOrderState<Vec<f64>>, Slsqp> =
        postcard::from_bytes(&postcard::to_allocvec(&inner).unwrap()).unwrap();
    let mut inner = inner;

    for runs in 1..=2 {
        let result = inner
            .run(
                &mut problem,
                SelectedFirstOrderState::new(vec![1.0, 5.0, 5.0, 1.0]),
            )
            .unwrap();
        assert_eq!(result.iter(), 0);
        assert_eq!(result.counts.cost_evals, 1);
        assert_eq!(result.counts.gradient_evals, 1);
        assert_eq!(result.counts.residual_evals, 0);
        assert_eq!(result.counts.jacobian_evals, 0);
        assert_eq!(result.state.counts(), &result.counts);
        assert_eq!(problem.counts().constraint_value_evals, 2 * runs);
        assert_eq!(problem.counts().constraint_jacobian_evals, runs);
        assert_eq!(
            result.report.termination,
            Termination::Limit(vec![
                ExecutionLimit::Evaluations {
                    kind: EvaluationKind::ConstraintValues,
                    observed: 2,
                    limit: 2,
                },
                ExecutionLimit::Evaluations {
                    kind: EvaluationKind::ConstraintJacobian,
                    observed: 1,
                    limit: 1,
                },
                ExecutionLimit::Evaluations {
                    kind: EvaluationKind::TotalWork,
                    observed: 5,
                    limit: 5,
                },
            ])
        );
    }
}

fn check_hs71<V, F>(make: fn(&[F]) -> V)
where
    V: std::ops::Index<usize, Output = F>
        + Clone
        + VectorIndex<F>
        + VectorLen
        + DenseMatrixFromFn<F>,
    V::Matrix: MatrixIndex<F>,
    F: Scalar,
{
    let p = Hs71::new(make);
    let initialized = Executor::from_start(
        p.clone(),
        Slsqp::new(),
        make(&[num(0.), num(2.), num(2.), num(2.)]),
    )
    .max_iter(0)
    .run()
    .unwrap();
    let violation = initialized.state.current().unwrap().3;
    // Clipping gives (1, 2, 2, 2): |-27| from the equality plus 17 from the inequality.
    assert_eq!(violation.value, num::<F>(44.));
    assert_eq!(*violation.measure(), basin::ViolationMeasure::L1);
    assert_eq!(*violation.scaling(), basin::ViolationScaling::Unscaled);
    assert_eq!(
        *violation.transformation(),
        basin::ViolationTransformation::NonFiniteToInfinity
    );
    let accuracy = if F::epsilon() > num(1e-10) {
        1e-3
    } else {
        1e-10
    };
    let result = Executor::new(
        p,
        Slsqp::new().with_absolute_accuracy_tolerance(num::<F>(accuracy)),
        SelectedFirstOrderState::new(make(&[
            num(1.),
            num(5.),
            num(5.),
            num(1.),
        ])),
    )
    .max_iter(100)
    .run_with_solver()
    .unwrap();
    assert_eq!(
        result.report.code(),
        TerminationCode::SolverConverged,
        "failure={:?}, x={:?}, violation={:?}, stationarity={:?}",
        result.solver.failure(),
        (0..4)
            .map(|i| result.state.param().get_scalar(i).to_f64())
            .collect::<Vec<_>>(),
        result.solver.constraint_violation().map(|v| v.to_f64()),
        result.solver.stationarity().map(|v| v.to_f64())
    );
    for (i, target) in [
        1.,
        4.742999642848332,
        3.8211499768953514,
        1.3794082941785437,
    ]
    .into_iter()
    .enumerate()
    {
        assert!(
            (result.state.param().get_scalar(i) - num::<F>(target)).abs()
                < num(2e-3)
        );
    }
    assert!(result.solver.constraint_violation().unwrap() < num(accuracy * 2.));
    assert!(result.solver.stationarity().unwrap() < num(2e-3));
    assert!(result.solver.complementarity().unwrap() < num(accuracy * 2.));
    assert!(result.solver.inequality_multipliers().unwrap()[0] > F::zero());
}
#[test]
fn hs71_vec_f64_and_f32() {
    check_hs71::<_, f64>(|v| v.to_vec());
    check_hs71::<_, f32>(|v| v.to_vec());
}
#[cfg(feature = "nalgebra_all")]
#[test]
fn hs71_nalgebra() {
    check_hs71::<_, f64>(backend_aliases::nalgebra::DVector::from_column_slice);
    check_hs71::<_, f32>(backend_aliases::nalgebra::DVector::from_column_slice);
}
#[cfg(feature = "ndarray_all")]
#[test]
fn hs71_ndarray() {
    check_hs71::<_, f64>(|v| {
        backend_aliases::ndarray::Array1::from_vec(v.to_vec())
    });
    check_hs71::<_, f32>(|v| {
        backend_aliases::ndarray::Array1::from_vec(v.to_vec())
    });
}
#[cfg(feature = "faer_all")]
#[test]
fn hs71_faer() {
    check_hs71::<_, f64>(|v| {
        backend_aliases::faer::Col::from_fn(v.len(), |i| v[i])
    });
    check_hs71::<_, f32>(|v| {
        backend_aliases::faer::Col::from_fn(v.len(), |i| v[i])
    });
}

#[test]
fn hs71_reference_accepted_trajectory_and_exact_continuation() {
    let p = Hs71::new(|v: &[f64]| v.to_vec());
    let mut stepper = Executor::new(
        p.clone(),
        Slsqp::new().with_absolute_accuracy_tolerance(1e-10),
        SelectedFirstOrderState::new(vec![1., 5., 5., 1.]),
    )
    .max_iter(100)
    .into_stepper()
    .unwrap();
    // The reference prints its final point twice when the next QP finds convergence.
    let rows: Vec<Vec<f64>> = include_str!("fixtures/slsqp_hs71.tsv")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| s.split_whitespace().map(|v| v.parse().unwrap()).collect())
        .collect();
    for (i, row) in rows[..rows.len() - 1].iter().enumerate() {
        if i > 0 {
            stepper.step().unwrap();
        }
        let state = stepper.state();
        assert_eq!(state.iter(), i as u64);
        assert!(
            (state.current_record().unwrap().cost.unwrap() - row[1]).abs()
                < 2e-8,
            "step {i}: {} != {}",
            state.current_record().unwrap().cost.unwrap(),
            row[1]
        );
        for (a, b) in state.param().iter().zip(&row[2..]) {
            assert!((a - b).abs() < 2e-8, "step {i}: {:?}", state.param());
        }
        assert_eq!(
            state.gradient().unwrap(),
            &p.gradient(state.param()).unwrap()
        );
        assert_eq!(state.selected_record().unwrap().param, state.param());
        assert_eq!(
            state.selected_record().unwrap().cost.unwrap(),
            state.current_record().unwrap().cost.unwrap()
        );
        assert_eq!(state.raw_counts().gradient_evals, i as u64 + 1);
        if i == 2 {
            let checkpoint = stepper.into_checkpoint().unwrap();
            #[cfg(feature = "serde")]
            let checkpoint = postcard::take_from_bytes(
                &postcard::to_allocvec(&checkpoint).unwrap(),
            )
            .unwrap()
            .0;
            stepper = Executor::resume_from_checkpoint(p.clone(), checkpoint)
                .max_iter(100)
                .into_stepper()
                .unwrap();
        }
    }
    let result = stepper.run_to_end().unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
}

#[test]
#[cfg(feature = "serde")]
fn checkpoint_rebuilds_scratch_for_exact_continuation() {
    let problem = Hs71::new(|v: &[f64]| v.to_vec());
    let run = || {
        Executor::from_start(
            problem.clone(),
            Slsqp::new().with_absolute_accuracy_tolerance(1e-10),
            vec![1.0, 5.0, 5.0, 1.0],
        )
        .max_iter(100)
    };
    let expected = run().run_with_solver().unwrap();
    for split in [0, 1, 3, 5] {
        let mut stepper = run().into_stepper().unwrap();
        for _ in 0..split {
            stepper.step().unwrap();
        }
        let stationarity = stepper.solver().stationarity();
        let complementarity = stepper.solver().complementarity();
        let checkpoint = stepper.into_checkpoint().unwrap();
        let bytes = postcard::to_allocvec(&checkpoint).unwrap();
        let (checkpoint, remaining): (
            basin::Checkpoint<Slsqp, SelectedFirstOrderState<Vec<f64>>>,
            &[u8],
        ) = postcard::take_from_bytes(&bytes).unwrap();
        assert!(remaining.is_empty());
        assert_eq!(checkpoint.solver().stationarity(), stationarity);
        assert_eq!(checkpoint.solver().complementarity(), complementarity);
        let resumed =
            Executor::resume_from_checkpoint(problem.clone(), checkpoint)
                .max_iter(100)
                .run_with_solver()
                .unwrap();
        assert_eq!(resumed.report.code(), expected.report.code());
        assert_eq!(resumed.state.param(), expected.state.param());
        assert_eq!(
            resumed.state.current_record().unwrap().cost.unwrap(),
            expected.state.current_record().unwrap().cost.unwrap()
        );
        assert_eq!(resumed.state.gradient(), expected.state.gradient());
        assert_eq!(resumed.counts, expected.counts);
        assert_eq!(resumed.state.iter(), expected.state.iter());
        assert_eq!(
            resumed.solver.stationarity(),
            expected.solver.stationarity()
        );
        assert_eq!(
            resumed.solver.complementarity(),
            expected.solver.complementarity()
        );
        assert_eq!(
            resumed.solver.equality_multipliers(),
            expected.solver.equality_multipliers()
        );
        assert_eq!(
            resumed.solver.inequality_multipliers(),
            expected.solver.inequality_multipliers()
        );
    }
}

#[derive(Clone)]
struct LinearQuadratic {
    target: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    eq: DenseMatrix,
    eq_rhs: Vec<f64>,
    iq: DenseMatrix,
    iq_rhs: Vec<f64>,
}
impl LinearQuadratic {
    fn new(n: usize) -> Self {
        Self {
            target: vec![2.; n],
            lower: vec![f64::NEG_INFINITY; n],
            upper: vec![f64::INFINITY; n],
            eq: DenseMatrix::from_fn(0, n, |_, _| 0.),
            eq_rhs: vec![],
            iq: DenseMatrix::from_fn(0, n, |_, _| 0.),
            iq_rhs: vec![],
        }
    }
}

impl basin::Constraints for LinearQuadratic {
    type Set = basin::ConstraintSet<
        basin::BoxBounds<Vec<f64>>,
        basin::LinearBlocks<
            basin::LinearBlock<DenseMatrix, Vec<f64>>,
            basin::LinearBlock<DenseMatrix, Vec<f64>>,
        >,
    >;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new()
            .with_bounds(basin::BoxBounds::new(
                Some(&self.lower),
                Some(&self.upper),
            ))
            .with_linear_equalities(basin::LinearBlock::optional({
                Some((&self.eq, &self.eq_rhs))
            }))
            .with_linear_inequalities(basin::LinearBlock::optional({
                Some((&self.iq, &self.iq_rhs))
            }))
    }
}
impl CostFunction for LinearQuadratic {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(x.iter()
            .zip(&self.target)
            .map(|(a, b)| (a - b).powi(2))
            .sum())
    }
}
impl Gradient for LinearQuadratic {
    type Gradient = Vec<f64>;
    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok(x.iter()
            .zip(&self.target)
            .map(|(a, b)| 2. * (a - b))
            .collect())
    }
}

#[test]
fn linear_blocks_fixed_coordinates_active_bounds_and_unconstrained() {
    for mode in 0..3 {
        let mut p = LinearQuadratic::new(4);
        let expected = if mode == 0 {
            vec![2.; 4]
        } else {
            vec![0.25, 0.5, 0.75, 3.]
        };
        if mode > 0 {
            p.eq = DenseMatrix::from_row_slice(1, 4, &[1., 0., 0., 0.]);
            p.eq_rhs = vec![0.25];
            p.iq = DenseMatrix::from_row_slice(1, 4, &[0., 1., 0., 0.]);
            p.iq_rhs = vec![0.5];
            p.upper[2] = 0.75;
            p.lower[3] = 3.;
            if mode == 2 {
                p.upper[3] = 3.;
            }
        }
        let r = Executor::new(
            p,
            Slsqp::new().with_absolute_accuracy_tolerance(1e-12),
            SelectedFirstOrderState::new(vec![-10.; 4]),
        )
        .max_iter(50)
        .run_with_solver()
        .unwrap();
        assert_eq!(r.report.code(), TerminationCode::SolverConverged);
        for (a, b) in r.state.param().iter().zip(expected) {
            assert!((a - b).abs() < 1e-7, "{:?}", r.state.param());
        }
        assert!(r.solver.stationarity().unwrap() < 1e-7);
        assert_eq!(r.state.raw_counts().constraint_jacobian_evals, 0);
        assert_eq!(r.state.raw_counts().constraint_value_evals, 0);
        if mode > 0 {
            assert!(
                (r.solver.equality_multipliers().unwrap()[0] - 3.5).abs()
                    < 1e-7
            );
            assert!(
                (r.solver.inequality_multipliers().unwrap()[0] - 3.).abs()
                    < 1e-7
            );
        }
    }
}
#[test]
fn all_fixed_feasible_and_infeasible() {
    for accuracy in [Some(1e-6), Some(0.), None] {
        for feasible in [true, false] {
            let mut p = LinearQuadratic::new(1);
            p.lower = vec![1.];
            p.upper = vec![1.];
            p.eq = DenseMatrix::from_row_slice(1, 1, &[1.]);
            p.eq_rhs = vec![if feasible { 1. } else { 2. }];
            let r = Executor::new(
                p,
                Slsqp::new().with_absolute_accuracy_tolerance(accuracy),
                SelectedFirstOrderState::new(vec![0.]),
            )
            .require_evaluated_state()
            .max_iter(10)
            .run_with_solver()
            .unwrap();
            assert_eq!(
                r.report.code(),
                if !feasible {
                    TerminationCode::SolverFailed
                } else if accuracy.is_some() {
                    TerminationCode::SolverConverged
                } else {
                    TerminationCode::MaxIter
                },
                "accuracy={accuracy:?}, feasible={feasible}"
            );
            assert_eq!(
                r.solver.failure(),
                if feasible {
                    None
                } else {
                    Some(basin::SlsqpFailure::IncompatibleConstraints)
                }
            );
            assert_eq!(r.state.param(), &vec![1.]);
            assert_eq!(
                r.state.iter(),
                if feasible && accuracy.is_none() {
                    10
                } else {
                    0
                }
            );
        }
    }
}

#[test]
fn all_fixed_bounds_with_disabled_accuracy_reach_iteration_limit() {
    let mut p = LinearQuadratic::new(1);
    p.target = vec![0.];
    p.lower = vec![1.];
    p.upper = vec![1.];
    let r = Executor::new(
        p,
        Slsqp::new().with_absolute_accuracy_tolerance(None),
        SelectedFirstOrderState::new(vec![0.]),
    )
    .require_evaluated_state()
    .max_iter(10)
    .run_with_solver()
    .unwrap();
    assert_eq!(r.report.code(), TerminationCode::MaxIter);
    assert_eq!(r.solver.failure(), None);
    assert_eq!(r.state.iter(), 10);
    assert_eq!(r.state.param(), &vec![1.]);
    assert_eq!(r.state.current_record().unwrap().cost.unwrap(), 1.);
    assert_eq!(r.state.gradient(), Some(&vec![2.]));
    assert_eq!(r.solver.constraint_violation(), Some(0.));
    assert_eq!(r.state.raw_counts().cost_evals, 1);
    assert_eq!(r.state.raw_counts().gradient_evals, 1);
}

#[test]
fn dependent_and_excess_equalities_fail_cleanly() {
    use basin::SlsqpFailure;
    for (n, expected) in [
        (3, SlsqpFailure::RankDeficientEqualities),
        (1, SlsqpFailure::TooManyEqualities),
    ] {
        let mut p = LinearQuadratic::new(n);
        p.eq = DenseMatrix::from_fn(2, n, |i, j| {
            if j == 0 { (i + 1) as f64 } else { 0. }
        });
        p.eq_rhs = vec![1., 2.];
        let r = Executor::new(
            p,
            Slsqp::new(),
            SelectedFirstOrderState::new(vec![0.; n]),
        )
        .max_iter(20)
        .run_with_solver()
        .unwrap();
        assert_eq!(r.report.code(), TerminationCode::SolverFailed);
        assert_eq!(r.solver.failure(), Some(expected));
        assert_eq!(r.state.iter(), 0);
    }
}
#[test]
fn incompatible_inequalities_never_report_convergence() {
    let mut p = LinearQuadratic::new(2);
    p.iq = DenseMatrix::from_row_slice(2, 2, &[1., 0., -1., 0.]);
    p.iq_rhs = vec![0., -1.];
    let r = Executor::new(
        p,
        Slsqp::new(),
        SelectedFirstOrderState::new(vec![0.; 2]),
    )
    .max_iter(100)
    .run_with_solver()
    .unwrap();
    assert_eq!(r.report.code(), TerminationCode::SolverFailed);
    assert!(r.solver.constraint_violation().unwrap() > 0.9);
}
#[test]
fn numerical_constraint_derivatives_solve_hs71() {
    let p = basin::FiniteDiff::new(Hs71::new(|v: &[f64]| v.to_vec()))
        .with_bounds(vec![1.; 4], vec![5.; 4]);
    let r = Executor::new(
        p,
        Slsqp::new().with_absolute_accuracy_tolerance(1e-9),
        SelectedFirstOrderState::new(vec![1., 5., 5., 1.]),
    )
    .max_iter(100)
    .run_with_solver()
    .unwrap();
    assert_eq!(r.report.code(), TerminationCode::SolverConverged);
    assert!(
        (r.state.current_record().unwrap().cost.unwrap() - 17.014017289134)
            .abs()
            < 1e-7
    );
    assert!(r.solver.constraint_violation().unwrap() < 1e-8);
}
#[test]
fn scipy_and_nlopt_final_output_agreement() {
    let p = Hs71::new(|v: &[f64]| v.to_vec());
    let r = Executor::new(
        p,
        Slsqp::new().with_absolute_accuracy_tolerance(1e-10),
        SelectedFirstOrderState::new(vec![1., 5., 5., 1.]),
    )
    .max_iter(100)
    .run_with_solver()
    .unwrap();
    for line in include_str!("fixtures/slsqp_hs71_libraries.tsv")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let row: Vec<f64> = line
            .split_whitespace()
            .skip(2)
            .map(|v| v.parse().unwrap())
            .collect();
        assert!(
            (r.state.current_record().unwrap().cost.unwrap() - row[0]).abs()
                < 1e-8
        );
        for (a, b) in r.state.param().iter().zip(&row[1..5]) {
            assert!((a - b).abs() < 1e-7);
        }
        assert!(row[5].abs() < 1e-9 && row[6] < 1e-9 && row[7] < 1e-6);
        assert!(r.solver.stationarity().unwrap() < 1e-6);
    }
}

#[derive(Debug, PartialEq, Eq)]
struct CallbackError(u8);
struct Faulty {
    callback: u8,
    after_initial: bool,
    nonfinite: bool,
}
impl Faulty {
    fn fails(&self, callback: u8, x: &[f64]) -> bool {
        self.callback == callback && (!self.after_initial || x != [3., -1.])
    }
}

impl basin::Constraints for Faulty {
    type Set = basin::ConstraintSet<
        basin::NoBounds,
        basin::NoLinearConstraints,
        basin::NonlinearBlocks<basin::NonlinearBlock, basin::NoNonlinearBlock>,
    >;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new().with_nonlinear_equalities(1)
    }
}
impl CostFunction for Faulty {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = CallbackError;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, CallbackError> {
        if self.fails(0, x) {
            if self.nonfinite {
                return Ok(f64::NAN);
            }
            return Err(CallbackError(0));
        }
        Ok(EqualityQuadratic.cost(x).unwrap())
    }
}
impl Gradient for Faulty {
    type Gradient = Vec<f64>;
    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, CallbackError> {
        if self.fails(1, x) {
            if self.nonfinite {
                return Ok(vec![f64::NAN; 2]);
            }
            return Err(CallbackError(1));
        }
        Ok(EqualityQuadratic.gradient(x).unwrap())
    }
}
impl basin::NonlinearEqualityValues for Faulty {
    type Param = Vec<f64>;
    type Values = Vec<f64>;
    type Error = CallbackError;
    fn nonlinear_equalities(
        &self,
        x: &Self::Param,
    ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>> {
        (|| -> Result<Option<Vec<f64>>, CallbackError> {
            if self.fails(2, x) {
                if self.nonfinite {
                    return Ok(Some(vec![f64::NAN]));
                }
                return Err(CallbackError(2));
            }
            Ok(EqualityQuadratic.nonlinear_equalities(x).unwrap())
        })()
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

impl basin::ConstraintJacobian for Faulty {
    type Param = Vec<f64>;
    type Jacobian = DenseMatrix;
    type Error = CallbackError;
    fn constraint_jacobian(
        &self,
        x: &Self::Param,
    ) -> Result<Self::Jacobian, basin::ConstraintSolveError<Self::Error>> {
        (|| -> Result<DenseMatrix, CallbackError> {
            if self.fails(3, x) {
                if self.nonfinite {
                    return Ok(DenseMatrix::from_row_slice(
                        1,
                        2,
                        &[f64::NAN, 1.],
                    ));
                }
                return Err(CallbackError(3));
            }
            Ok(EqualityQuadratic.constraint_jacobian(x).unwrap())
        })()
        .map_err(basin::ConstraintSolveError::Evaluation)
    }
}

#[test]
fn callback_errors_propagate_at_initialization_and_during_steps() {
    for callback in 0..4 {
        for after_initial in [false, true] {
            let p = Faulty {
                callback,
                after_initial,
                nonfinite: false,
            };
            let r = Executor::new(
                p,
                Slsqp::new(),
                SelectedFirstOrderState::new(vec![3., -1.]),
            )
            .max_iter(20)
            .run_with_solver();
            assert_eq!(
                r.err().unwrap(),
                basin::ConstraintSolveError::Evaluation(CallbackError(
                    callback
                ))
            );
        }
    }
}

#[test]
fn failed_constraint_jacobian_is_charged_once() {
    let mut problem = Problem::new(Faulty {
        callback: 3,
        after_initial: false,
        nonfinite: false,
    });
    let error = Slsqp::new()
        .init(
            &mut problem,
            &mut SelectedFirstOrderState::new(vec![3., -1.]),
        )
        .unwrap_err();
    assert_eq!(
        error,
        basin::ConstraintSolveError::Evaluation(CallbackError(3))
    );
    assert_eq!(problem.counts().constraint_jacobian_evals, 1);
    assert_eq!(problem.counts().jacobian_evals, 0);
}
#[test]
fn nonfinite_callbacks_fail_without_publishing_a_partial_trial() {
    for callback in 0..4 {
        let p = Faulty {
            callback,
            after_initial: true,
            nonfinite: true,
        };
        let r = Executor::new(
            p,
            Slsqp::new(),
            SelectedFirstOrderState::new(vec![3., -1.]),
        )
        .max_iter(20)
        .run_with_solver()
        .unwrap();
        assert_eq!(r.report.code(), TerminationCode::SolverFailed);
        assert_eq!(r.state.param(), &vec![3., -1.]);
        assert_eq!(r.state.selected_record().unwrap().param, &vec![3., -1.]);
        assert_eq!(r.state.current_record().unwrap().cost.unwrap(), 13.);
        assert_eq!(r.state.gradient(), Some(&vec![4., -6.]));
        assert_eq!(r.state.iter(), 0);
        assert_eq!(r.state.selected_record().unwrap().counts.cost_evals, 1);
        assert!(
            r.state.cost_evals()
                > r.state.selected_record().unwrap().counts.cost_evals
        );
    }
}
#[test]
fn nonfinite_initial_values_report_numerical_failure() {
    for callback in 0..4 {
        let p = Faulty {
            callback,
            after_initial: false,
            nonfinite: true,
        };
        let r = Executor::new(
            p,
            Slsqp::new(),
            SelectedFirstOrderState::new(vec![3., -1.]),
        )
        .max_iter(20)
        .run_with_solver()
        .unwrap();
        assert_eq!(r.report.code(), TerminationCode::SolverFailed);
        assert_eq!(
            r.solver.failure(),
            Some(basin::SlsqpFailure::NonFiniteEvaluation)
        );
        assert_eq!(r.state.iter(), 0);
    }
}
#[test]
fn inconsistent_linearization_uses_slack_recovery() {
    struct OutsideCircle {
        lo: Vec<f64>,
        hi: Vec<f64>,
    }

    impl basin::Constraints for OutsideCircle {
        type Set = basin::ConstraintSet<
            basin::BoxBounds<Vec<f64>>,
            basin::NoLinearConstraints,
            basin::NonlinearBlocks<
                basin::NoNonlinearBlock,
                basin::NonlinearBlock,
            >,
        >;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new()
                .with_bounds(basin::BoxBounds::new(
                    Some(&self.lo),
                    Some(&self.hi),
                ))
                .with_nonlinear_inequalities(1)
        }
    }
    impl CostFunction for OutsideCircle {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = Infallible;
        fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
            Ok(x[0] * x[0])
        }
    }
    impl basin::NonlinearInequalityValues for OutsideCircle {
        type Param = Vec<f64>;
        type Values = Vec<f64>;
        type Error = Infallible;
        fn nonlinear_inequalities(
            &self,
            x: &Self::Param,
        ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>>
        {
            { Ok(vec![1. - x[0] * x[0]]) }
                .map_err(basin::ConstraintSolveError::Evaluation)
        }
    }

    let p = basin::BoundedFiniteDiff::new(
        OutsideCircle {
            lo: vec![0.],
            hi: vec![2.],
        },
        vec![0.],
        vec![2.],
    );
    let r = Executor::new(
        p,
        Slsqp::new().with_absolute_accuracy_tolerance(1e-10),
        SelectedFirstOrderState::new(vec![0.1]),
    )
    .max_iter(100)
    .run_with_solver()
    .unwrap();
    assert_eq!(
        r.report.code(),
        TerminationCode::SolverConverged,
        "{:?}",
        r.solver.failure()
    );
    assert!((r.state.param()[0] - 1.).abs() < 1e-7);
    assert!(r.solver.constraint_violation().unwrap() < 1e-10);
}
#[test]
fn folded_constraints_include_both_signs_of_nonlinear_equalities() {
    let r = Executor::from_start(
        EqualityQuadratic,
        basin::Cobyla::new(),
        vec![3., -1.],
    )
    .max_iter(1000)
    .run_with_solver()
    .unwrap();
    assert_eq!(r.report.code(), TerminationCode::SolverConverged);
    assert!((r.state.param()[0] + r.state.param()[1] - 1.).abs() < 1e-5);
    assert!(r.state.param()[0].abs() < 1e-3);
}
#[test]
#[should_panic(expected = "positive")]
fn zero_subproblem_limit_is_invalid() {
    let _ = Slsqp::<f64>::new::<Vec<f64>>().with_max_subproblem_iterations(0);
}
#[test]
#[should_panic]
fn nonfinite_accuracy_is_invalid() {
    let _: Slsqp = Slsqp::new().with_absolute_accuracy_tolerance(f64::NAN);
}

#[test]
fn nnls_iteration_limit_reports_a_subproblem_failure() {
    let mut p = LinearQuadratic::new(2);
    p.iq = DenseMatrix::from_row_slice(2, 2, &[1., 0., 0., 1.]);
    p.iq_rhs = vec![0., 0.];
    let r = Executor::from_start(
        p,
        Slsqp::new().with_max_subproblem_iterations(1),
        vec![-1.; 2],
    )
    .max_iter(10)
    .run_with_solver()
    .unwrap();
    assert_eq!(r.report.code(), TerminationCode::SolverFailed);
    assert_eq!(
        r.solver.failure(),
        Some(basin::SlsqpFailure::SubproblemIterationLimit)
    );
    assert_eq!(r.state.iter(), 0);
}

#[test]
fn nonfinite_trials_can_backtrack_to_a_finite_solution() {
    struct HalfLine;

    impl basin::Constraints for HalfLine {
        type Set = basin::NoConstraints;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new()
        }
    }
    impl CostFunction for HalfLine {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = Infallible;
        fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
            Ok(if x[0] > 0. {
                (x[0] - 0.1).powi(2)
            } else {
                f64::INFINITY
            })
        }
    }
    impl Gradient for HalfLine {
        type Gradient = Vec<f64>;
        fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
            assert!(x[0] > 0.);
            Ok(vec![2. * (x[0] - 0.1)])
        }
    }

    let r = Executor::from_start(HalfLine, Slsqp::new(), vec![1.])
        .max_iter(10)
        .run_with_solver()
        .unwrap();
    assert_eq!(r.report.code(), TerminationCode::SolverConverged);
    assert!((r.state.param()[0] - 0.1).abs() < 1e-12);
    assert_eq!(r.state.raw_counts().cost_evals, 3);
    assert_eq!(r.state.raw_counts().gradient_evals, 2);
}

#[test]
fn unconstrained_rosenbrock_exercises_repeated_bfgs_and_backtracking() {
    struct Rosenbrock;

    impl basin::Constraints for Rosenbrock {
        type Set = basin::NoConstraints;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new()
        }
    }
    impl CostFunction for Rosenbrock {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = Infallible;
        fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
            Ok(100. * (x[1] - x[0] * x[0]).powi(2) + (1. - x[0]).powi(2))
        }
    }

    let r = Executor::from_start(
        basin::FiniteDiff::new(Rosenbrock),
        Slsqp::new().with_absolute_accuracy_tolerance(1e-10),
        vec![-1.2, 1.],
    )
    .max_iter(100)
    .run_with_solver()
    .unwrap();
    assert_eq!(
        r.report.code(),
        TerminationCode::SolverConverged,
        "{:?}",
        r.solver.failure()
    );
    assert!(r.state.param().iter().all(|x| (x - 1.).abs() < 1e-5));
    assert!(r.state.current_record().unwrap().cost.unwrap() < 1e-10);
}

#[test]
fn disabled_accuracy_leaves_iteration_budget_in_control() {
    let r = Executor::from_start(
        EqualityQuadratic,
        Slsqp::new().with_absolute_accuracy_tolerance(None),
        vec![3., -1.],
    )
    .max_iter(1)
    .run_with_solver()
    .unwrap();
    assert_eq!(r.report.code(), TerminationCode::MaxIter);
    assert_eq!(r.state.iter(), 1);
}

#[test]
fn repeated_zero_step_bfgs_updates_exhaust_the_reset_limit() {
    // An inconsistent derivative forces line-search exhaustion. At this
    // scale its final displacement rounds to zero, making BFGS singular.
    struct FlatWithBadGradient;

    impl basin::Constraints for FlatWithBadGradient {
        type Set = basin::NoConstraints;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new()
        }
    }
    impl CostFunction for FlatWithBadGradient {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = Infallible;
        fn cost(&self, _: &Vec<f64>) -> Result<f64, Infallible> {
            Ok(0.)
        }
    }
    impl Gradient for FlatWithBadGradient {
        type Gradient = Vec<f64>;
        fn gradient(&self, _: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
            Ok(vec![1.])
        }
    }

    let r = Executor::from_start(
        FlatWithBadGradient,
        Slsqp::new().with_absolute_accuracy_tolerance(None),
        vec![1e100],
    )
    .max_iter(10)
    .run_with_solver()
    .unwrap();
    assert_eq!(r.report.code(), TerminationCode::SolverFailed);
    assert_eq!(
        r.solver.failure(),
        Some(basin::SlsqpFailure::NonDescentDirection)
    );
    assert_eq!(r.state.iter(), 5);
    assert_eq!(r.solver.stationarity(), Some(1.));
}

#[test]
fn overflowing_directional_model_is_a_numerical_failure() {
    struct HugeLinear;

    impl basin::Constraints for HugeLinear {
        type Set = basin::NoConstraints;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new()
        }
    }
    impl CostFunction for HugeLinear {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = Infallible;
        fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
            Ok(1e200 * x[0])
        }
    }
    impl Gradient for HugeLinear {
        type Gradient = Vec<f64>;
        fn gradient(&self, _: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
            Ok(vec![1e200])
        }
    }

    let r = Executor::from_start(HugeLinear, Slsqp::new(), vec![0.])
        .max_iter(10)
        .run_with_solver()
        .unwrap();
    assert_eq!(r.report.code(), TerminationCode::SolverFailed);
    assert_eq!(
        r.solver.failure(),
        Some(basin::SlsqpFailure::NonFiniteEvaluation)
    );
    assert_eq!(r.state.raw_counts().cost_evals, 1);
    assert_eq!(r.state.param(), &vec![0.]);
}
