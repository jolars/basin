use basin::{
    CostFunction, DenseMatrix, Executor, Jacobian, PointState, Residual, State,
    TerminationCode, TrustRegionReflective,
};

#[path = "support/backend_aliases.rs"]
mod backend_aliases;
#[path = "support/reflective_backend.rs"]
mod reflective_backend;

#[test]
fn vec_backend() {
    reflective_backend::check::<_, f64>(|x| x.to_vec());
    reflective_backend::check::<_, f32>(|x| x.to_vec());
}

#[test]
fn bounded_exponential_converges_in_single_precision() {
    use std::convert::Infallible;

    use basin::{BoxBounds, ConstraintSet, Constraints};

    struct Fit {
        lower: Vec<f32>,
        upper: Vec<f32>,
    }

    impl Fit {
        fn time(i: usize) -> f32 {
            (4.0 * i as f64 / 79.0) as f32
        }

        fn value(x: &[f32], t: f32) -> f32 {
            x[0] * (-x[1] * t).exp() + x[2]
        }
    }

    impl Constraints for Fit {
        type Set = ConstraintSet<BoxBounds<Vec<f32>>>;

        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            ConstraintSet::new().with_bounds(BoxBounds::new(
                Some(&self.lower),
                Some(&self.upper),
            ))
        }
    }

    impl CostFunction for Fit {
        type Param = Vec<f32>;
        type Output = f32;
        type Error = Infallible;

        fn cost(&self, _: &Vec<f32>) -> Result<f32, Infallible> {
            unreachable!("TRF evaluates residuals")
        }
    }

    impl Residual for Fit {
        type Param = Vec<f32>;
        type Output = Vec<f32>;
        type Error = Infallible;

        fn residual(&self, x: &Vec<f32>) -> Result<Vec<f32>, Infallible> {
            Ok((0..80)
                .map(Self::time)
                .map(|t| Self::value(x, t) - Self::value(&[3.0, 0.65, 0.25], t))
                .collect())
        }
    }

    impl Jacobian for Fit {
        type Jacobian = DenseMatrix<f32>;

        fn jacobian(&self, x: &Vec<f32>) -> Result<Self::Jacobian, Infallible> {
            Ok(DenseMatrix::from_fn(80, 3, |i, j| {
                let t = Self::time(i);
                let exponential = (-x[1] * t).exp();
                [exponential, -x[0] * t * exponential, 1.0][j]
            }))
        }
    }

    let fit = Fit {
        lower: vec![0.0, 0.0, -0.5],
        upper: vec![5.0, 2.0, 2.0],
    };
    let result = Executor::from_start(
        fit,
        TrustRegionReflective::new(),
        vec![1.0, 1.3, 1.0],
    )
    .max_iter(100)
    .run()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    for (x, expected) in result.param().iter().zip([3.0, 0.65, 0.25]) {
        assert!((x - expected).abs() < 2e-6);
    }
}

#[cfg(feature = "nalgebra_all")]
#[test]
fn nalgebra_backend() {
    reflective_backend::check::<_, f64>(
        backend_aliases::nalgebra::DVector::from_column_slice,
    );
    reflective_backend::check::<_, f32>(
        backend_aliases::nalgebra::DVector::from_column_slice,
    );
}
#[cfg(feature = "ndarray_all")]
#[test]
fn ndarray_backend() {
    reflective_backend::check::<_, f64>(|x| {
        backend_aliases::ndarray::Array1::from_vec(x.to_vec())
    });
    reflective_backend::check::<_, f32>(|x| {
        backend_aliases::ndarray::Array1::from_vec(x.to_vec())
    });
}
#[cfg(feature = "faer_all")]
#[test]
fn faer_backend() {
    reflective_backend::check::<_, f64>(|x| {
        backend_aliases::faer::Col::from_fn(x.len(), |i| x[i])
    });
    reflective_backend::check::<_, f32>(|x| {
        backend_aliases::faer::Col::from_fn(x.len(), |i| x[i])
    });
}

#[derive(Clone)]
enum Function {
    Linear { a: Vec<f64>, b: Vec<f64> },
    Rosenbrock,
}

#[derive(Clone)]
struct Model {
    function: Function,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl Model {
    fn linear(a: &[f64], b: &[f64], lower: &[f64], upper: &[f64]) -> Self {
        Self {
            function: Function::Linear {
                a: a.to_vec(),
                b: b.to_vec(),
            },
            lower: lower.to_vec(),
            upper: upper.to_vec(),
        }
    }

    fn rosenbrock() -> Self {
        Self {
            function: Function::Rosenbrock,
            lower: vec![-2.0, 1.5],
            upper: vec![2.0, 3.0],
        }
    }
}

impl basin::Constraints for Model {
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
impl CostFunction for Model {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = &'static str;
    fn cost(&self, _: &Vec<f64>) -> Result<f64, Self::Error> {
        panic!("NLLS must derive its cost from residuals")
    }
}

impl Residual for Model {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Error = &'static str;
    fn residual(&self, x: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
        for i in 0..x.len() {
            assert!(
                x[i] >= self.lower[i] && x[i] <= self.upper[i],
                "infeasible callback: {x:?}"
            );
            if self.lower[i] != self.upper[i] {
                assert!(
                    x[i] > self.lower[i] && x[i] < self.upper[i],
                    "noninterior callback: {x:?}"
                );
            }
        }
        Ok(match &self.function {
            Function::Linear { a, b } => a
                .chunks(x.len())
                .zip(b)
                .map(|(row, b)| {
                    row.iter().zip(x).map(|(a, x)| a * x).sum::<f64>() - b
                })
                .collect(),
            Function::Rosenbrock => {
                vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]]
            }
        })
    }
}

impl Jacobian for Model {
    type Jacobian = DenseMatrix;
    fn jacobian(&self, x: &Vec<f64>) -> Result<DenseMatrix, Self::Error> {
        Ok(match &self.function {
            Function::Linear { a, b } => {
                DenseMatrix::from_row_slice(b.len(), x.len(), a)
            }
            Function::Rosenbrock => DenseMatrix::from_row_slice(
                2,
                2,
                &[-20.0 * x[0], 10.0, -1.0, 0.0],
            ),
        })
    }
}

#[test]
fn interior_active_and_fixed_solutions() {
    for (lower, upper, expected) in [
        (vec![-10.0; 2], vec![10.0; 2], vec![1.0, 3.0]),
        (vec![-1.0; 2], vec![1.0; 2], vec![1.0, 1.0]),
        (vec![0.5, -10.0], vec![0.5, 10.0], vec![0.5, 3.0]),
        (vec![0.5, 2.0], vec![0.5, 2.0], vec![0.5, 2.0]),
    ] {
        let model =
            Model::linear(&[1.0, 0.0, 0.0, 1.0], &[1.0, 3.0], &lower, &upper);
        let result = Executor::from_start(
            model.clone(),
            TrustRegionReflective::new(),
            vec![-20.0, 20.0],
        )
        .max_iter(200)
        .run()
        .unwrap();
        assert_eq!(result.report.code(), TerminationCode::SolverConverged);
        for (x, want) in result.param().iter().zip(&expected) {
            assert!((x - want).abs() < 2e-4, "{x} != {want}");
        }
        let cost = model
            .residual(result.param())
            .unwrap()
            .iter()
            .map(|r| 0.5 * r * r)
            .sum::<f64>();
        assert!(
            (result.current_record().unwrap().cost.unwrap() - cost).abs()
                <= 4.0 * f64::EPSILON * cost.max(1.0)
        );
        if lower == upper {
            assert_eq!(result.state.counts().residual_evals, 1);
            assert_eq!(result.state.counts().jacobian_evals, 0);
        }
    }
}

#[test]
fn rank_deficient_and_underdetermined() {
    for (a, b) in [
        (vec![1.0, 1.0, 2.0, 2.0], vec![1.0, 2.0]),
        (vec![1.0, 1.0], vec![1.0]),
        (vec![1.0, 0.0], vec![1.0]),
    ] {
        let model =
            Model::linear(&a, &b, &[f64::NEG_INFINITY; 2], &[f64::INFINITY; 2]);
        let result = Executor::from_start(
            model,
            TrustRegionReflective::new(),
            vec![0.0; 2],
        )
        .max_iter(100)
        .run()
        .unwrap();
        assert_eq!(result.report.code(), TerminationCode::SolverConverged);
        assert!(
            result.current_record().unwrap().cost.unwrap() < 1e-20,
            "{}",
            result.current_record().unwrap().cost.unwrap()
        );
        assert!(result.param().iter().all(|x| x.is_finite()));
    }
}

#[test]
fn tall_bounded_model_handles_active_and_fixed_coordinates() {
    let (rows, cols) = (128, 13);
    let basis = |i: usize, j: usize| {
        if (i & j).count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    };
    let a: Vec<_> = (0..rows * cols)
        .map(|k| {
            let (i, j) = (k / cols, k % cols);
            basis(i, j) + if j >= 2 { 0.125 * basis(i, j - 1) } else { 0.0 }
        })
        .collect();
    let truth: Vec<_> = (0..cols).map(|j| 2.0 - j as f64 / 4.0).collect();
    let b: Vec<_> = a
        .chunks_exact(cols)
        .map(|row| row.iter().zip(&truth).map(|(x, y)| x * y).sum())
        .collect();
    let mut lower = vec![f64::NEG_INFINITY; cols];
    let mut upper = vec![f64::INFINITY; cols];
    upper[0] = 1.0;
    lower[cols - 1] = truth[cols - 1];
    upper[cols - 1] = truth[cols - 1];
    let model = Model::linear(&a, &b, &lower, &upper);
    let fit = Executor::from_start(
        &model,
        TrustRegionReflective::new(),
        vec![-0.5; cols],
    )
    .max_iter(100)
    .run()
    .unwrap();
    assert_eq!(fit.report.code(), TerminationCode::SolverConverged);
    assert!((fit.param()[0] - 1.0).abs() < 1e-8);
    for (&x, &want) in fit.param()[1..].iter().zip(&truth[1..]) {
        assert!((x - want).abs() < 1e-8, "{x} != {want}");
    }
    let residual = model.residual(fit.param()).unwrap();
    let rss = residual.iter().map(|r| r * r).sum::<f64>();
    assert!((rss - rows as f64).abs() < 1e-7);
}

#[test]
fn bounded_rosenbrock() {
    let result = Executor::from_start(
        Model::rosenbrock(),
        TrustRegionReflective::new(),
        vec![2.0, 2.0],
    )
    .max_iter(200)
    .run()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    assert!((result.param()[0] - 1.22437075).abs() < 1e-6);
    assert!((result.param()[1] - 1.5).abs() < 1e-8);
    assert!(
        (result.current_record().unwrap().cost.unwrap() - 0.0252130939468)
            .abs()
            < 1e-10
    );
}

#[test]
fn narrow_interval_and_no_representable_interior() {
    let model = Model::linear(&[1.0], &[2.0], &[1.0], &[1.0 + 1e-12]);
    let result =
        Executor::from_start(model, TrustRegionReflective::new(), vec![0.0])
            .max_iter(100)
            .run()
            .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    let model = Model::linear(
        &[1.0],
        &[2.0],
        &[1.0],
        &[f64::from_bits(1.0_f64.to_bits() + 1)],
    );
    let result =
        Executor::from_start(model, TrustRegionReflective::new(), vec![1.0])
            .max_iter(100)
            .run()
            .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverFailed);
    assert_eq!(result.state.counts().residual_evals, 0);
}

#[test]
fn initialization_counts_and_stationarity() {
    let model =
        Model::linear(&[1.0], &[0.0], &[f64::NEG_INFINITY], &[f64::INFINITY]);
    let result =
        Executor::from_start(model, TrustRegionReflective::new(), vec![0.0])
            .run()
            .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    assert_eq!(result.iter(), 0);
    assert_eq!(result.state.counts().residual_evals, 1);
    assert_eq!(result.state.counts().jacobian_evals, 1);
}

#[test]
fn exact_continuation_and_fresh_reuse() {
    let full = Executor::from_start(
        Model::rosenbrock(),
        TrustRegionReflective::new(),
        vec![2.0, 2.0],
    )
    .max_iter(200)
    .run()
    .unwrap();
    let partial = Executor::from_start(
        Model::rosenbrock(),
        TrustRegionReflective::new(),
        vec![2.0, 2.0],
    )
    .max_iter(2)
    .run_with_solver()
    .unwrap();
    let resumed = Executor::resume_from_checkpoint(
        Model::rosenbrock(),
        partial.into_checkpoint().unwrap(),
    )
    .max_iter(200)
    .run_with_solver()
    .unwrap();
    assert_eq!(full.param(), resumed.state.param());
    assert_eq!(
        full.state.counts().residual_evals,
        resumed.state.counts().residual_evals
    );
    let fresh = Executor::new(
        Model::rosenbrock(),
        resumed.solver,
        PointState::new(vec![2.0, 2.0]),
    )
    .max_iter(200)
    .run()
    .unwrap();
    assert_eq!(fresh.param(), full.param());
    assert_eq!(
        fresh.state.counts().residual_evals,
        full.state.counts().residual_evals
    );
}

#[test]
fn settings_compose_in_both_orders() {
    let solver = TrustRegionReflective::new()
        .with_relative_iterate_change_tolerance(1e-12)
        .with_initial_radius(0.5)
        .with_rank_tolerance(None)
        .with_max_inner_attempts(30)
        .with_max_subproblem_iterations(60)
        .with_absolute_scaled_gradient_tolerance(1e-8)
        .with_absolute_cost_change_tolerance(None);
    let result =
        Executor::from_start(Model::rosenbrock(), solver, vec![2.0, 2.0])
            .max_iter(200)
            .run()
            .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    let _ = TrustRegionReflective::<f64>::new::<Vec<f64>, DenseMatrix>()
        .with_initial_radius(None)
        .with_absolute_scaled_gradient_tolerance(None)
        .with_relative_iterate_change_tolerance::<Vec<f64>, f64>(1e-12);
}

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
#[test]
fn parallel_svd_is_opt_in() {
    let n = 128;
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        a[i * n + i] = 2.0;
        if i % 4 != 3 {
            a[i * n + i + 1] = 0.25;
        }
    }
    let b: Vec<_> = a.chunks_exact(n).map(|row| row.iter().sum()).collect();
    let model = Model::linear(
        &a,
        &b,
        &vec![f64::NEG_INFINITY; n],
        &vec![f64::INFINITY; n],
    );
    let solve = |setting| {
        let solver = TrustRegionReflective::new()
            .with_relative_iterate_change_tolerance(1e-12);
        let solver = match setting {
            Some(enabled) => solver.with_parallel(enabled),
            None => solver,
        };
        Executor::from_start(&model, solver, vec![0.0; n])
            .run()
            .unwrap()
    };

    let pool = |workers| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
    };
    let serial = pool(1).install(|| solve(None));
    pool(4).install(|| {
        assert_eq!(solve(None).param(), serial.param());
        assert_eq!(solve(Some(false)).param(), serial.param());
        let threaded = solve(Some(true));
        assert_eq!(threaded.report.code(), TerminationCode::SolverConverged);
        assert!(threaded.param().iter().all(|&x| (x - 1.0).abs() < 1e-8));
    });
}

fn cost_floor_problem(constant: f64) -> Model {
    Model::linear(
        &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        &[0.3, 0.7, -constant],
        &[0.0; 2],
        &[1.0; 2],
    )
}

fn check_cost_floor<P>(
    problem: P,
    gradient_tolerance: f64,
    change_tolerance: Option<f64>,
    expected: TerminationCode,
) where
    P: Residual<Param = Vec<f64>, Output = Vec<f64>, Error = &'static str>
        + Jacobian<Jacobian = DenseMatrix>
        + basin::Constraints<
            Set = basin::ConstraintSet<basin::BoxBounds<Vec<f64>>>,
        >,
{
    let result = Executor::from_start(
        problem,
        TrustRegionReflective::new()
            .with_absolute_scaled_gradient_tolerance(gradient_tolerance)
            .with_relative_cost_change_tolerance(change_tolerance)
            .with_relative_iterate_change_tolerance(change_tolerance),
        vec![0.0, 1.0],
    )
    .max_iter(200)
    .run()
    .unwrap();
    assert_eq!(result.report.code(), expected);
    for (x, target) in result.param().iter().zip([0.3, 0.7]) {
        assert!((x - target).abs() < 1e-8);
    }
    assert_eq!(result.state.counts().jacobian_evals, result.iter() + 1);
    if expected == TerminationCode::NumericalNoProgress {
        assert_eq!(result.current_record().unwrap().cost.unwrap(), 2.0);
        assert_eq!(result.iter(), 4);
        assert!(
            result.state.counts().residual_evals
                > result.state.counts().jacobian_evals
        );
        let x = result.param();
        let scaled_gradient =
            ((1.0 - x[0]) * (x[0] - 0.3).abs()).max(x[1] * (x[1] - 0.7).abs());
        assert!(scaled_gradient > gradient_tolerance);
        assert!(!result.report.code().is_failure());
    }
}

#[test]
fn cost_floor_stops_without_claiming_stationarity() {
    for tolerance in [Some(1e-12), None, Some(0.0)] {
        check_cost_floor(
            cost_floor_problem(2.0),
            1e-10,
            tolerance,
            TerminationCode::NumericalNoProgress,
        );
        let problem = basin::BoundedFiniteDiff::new(
            cost_floor_problem(2.0),
            vec![0.0; 2],
            vec![1.0; 2],
        )
        .jacobian_method(basin::Method::Central);
        check_cost_floor(
            problem,
            1e-10,
            tolerance,
            TerminationCode::NumericalNoProgress,
        );
    }
}

#[test]
fn cost_floor_controls_still_converge() {
    for (constant, gradient_tolerance) in [(0.0, 1e-10), (2.0, 1e-8)] {
        check_cost_floor(
            cost_floor_problem(constant),
            gradient_tolerance,
            Some(1e-12),
            TerminationCode::SolverConverged,
        );
        let problem = basin::BoundedFiniteDiff::new(
            cost_floor_problem(constant),
            vec![0.0; 2],
            vec![1.0; 2],
        )
        .jacobian_method(basin::Method::Central);
        check_cost_floor(
            problem,
            gradient_tolerance,
            Some(1e-12),
            TerminationCode::SolverConverged,
        );
    }
}

#[test]
fn cost_floor_checkpoint_preserves_the_numerical_stop() {
    let stopped = Executor::from_start(
        cost_floor_problem(2.0),
        TrustRegionReflective::new()
            .with_absolute_scaled_gradient_tolerance(1e-10),
        vec![0.0, 1.0],
    )
    .max_iter(200)
    .run_with_solver()
    .unwrap();
    assert_eq!(stopped.report.code(), TerminationCode::NumericalNoProgress);
    let snapshot = |state: &PointState<Vec<f64>>| {
        (
            state.param().clone(),
            state.current_record().unwrap().cost.unwrap(),
            state.iter(),
            state.counts().residual_evals,
            state.counts().jacobian_evals,
        )
    };
    let state = snapshot(&stopped.state);
    let resumed = Executor::resume_from_checkpoint(
        cost_floor_problem(2.0),
        stopped.into_checkpoint().unwrap(),
    )
    .max_iter(200)
    .run_with_solver()
    .unwrap();
    assert_eq!(resumed.report.code(), TerminationCode::NumericalNoProgress);
    assert_eq!(snapshot(&resumed.state), state);
    let fresh = Executor::from_start(
        cost_floor_problem(0.0),
        resumed.solver.with_absolute_scaled_gradient_tolerance(None),
        vec![0.3, 0.7],
    )
    .max_iter(200)
    .run()
    .unwrap();
    // Disabling the stationarity check at an exact solution must retain the
    // existing failure behavior, without inheriting the earlier rejection.
    assert_eq!(fresh.report.code(), TerminationCode::SolverFailed);
    assert_eq!(fresh.iter(), 0);
    assert_eq!(fresh.state.counts().residual_evals, 1);
}

#[test]
fn scipy_reference_fixtures() {
    for line in include_str!("fixtures/trust_region_reflective_reference.tsv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let case: Vec<_> = line.split('|').collect();
        let numbers = |i: usize| -> Vec<f64> {
            case[i]
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().unwrap())
                .collect()
        };
        let (lower, upper) = (numbers(2), numbers(3));
        let model = if case[0] == "rosenbrock" {
            Model::rosenbrock()
        } else {
            Model::linear(&numbers(5), &numbers(6), &lower, &upper)
        };
        let result = Executor::from_start(
            model.clone(),
            TrustRegionReflective::new()
                .with_absolute_scaled_gradient_tolerance(1e-10),
            numbers(4),
        )
        .max_iter(500)
        .run()
        .unwrap();
        assert_eq!(
            result.report.code(),
            TerminationCode::SolverConverged,
            "{}",
            case[0]
        );
        let reference: f64 = case[8].parse().unwrap();
        assert!(
            (result.current_record().unwrap().cost.unwrap() - reference).abs()
                < 1e-8 * reference.max(1.0),
            "{}: {} vs {reference}",
            case[0],
            result.current_record().unwrap().cost.unwrap()
        );
        if case[1] == "1" {
            for (x, y) in result.param().iter().zip(numbers(7)) {
                assert!((x - y).abs() < 2e-5, "{}: {x} vs {y}", case[0]);
            }
        }
        let r = model.residual(result.param()).unwrap();
        let j = model.jacobian(result.param()).unwrap();
        let mut optimality = 0.0_f64;
        for i in 0..lower.len() {
            if lower[i] == upper[i] {
                continue;
            }
            let g: f64 =
                r.iter().enumerate().map(|(k, r)| j.get(k, i) * r).sum();
            let v = if g < 0.0 && upper[i].is_finite() {
                upper[i] - result.param()[i]
            } else if g > 0.0 && lower[i].is_finite() {
                result.param()[i] - lower[i]
            } else {
                1.0
            };
            optimality = optimality.max((v * g).abs());
        }
        assert!(
            optimality <= 1.01e-10,
            "{}: optimality {optimality}",
            case[0]
        );
    }
}

type Callback = fn(f64) -> Result<f64, &'static str>;
struct Callbacks {
    residual: Callback,
    jacobian: Callback,
    lower: Vec<f64>,
    upper: Vec<f64>,
}
impl Callbacks {
    fn new(residual: Callback, jacobian: Callback) -> Self {
        Self {
            residual,
            jacobian,
            lower: vec![-10.0],
            upper: vec![10.0],
        }
    }
}

impl basin::Constraints for Callbacks {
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
impl CostFunction for Callbacks {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = &'static str;
    fn cost(&self, _: &Vec<f64>) -> Result<f64, Self::Error> {
        panic!("residual-only solver")
    }
}
impl Residual for Callbacks {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Error = &'static str;
    fn residual(&self, x: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
        (self.residual)(x[0]).map(|v| vec![v])
    }
}
impl Jacobian for Callbacks {
    type Jacobian = DenseMatrix;
    fn jacobian(&self, x: &Vec<f64>) -> Result<DenseMatrix, Self::Error> {
        (self.jacobian)(x[0]).map(|v| DenseMatrix::from_row_slice(1, 1, &[v]))
    }
}

fn guarded_exp(x: f64) -> Result<f64, &'static str> {
    Ok(if x > 1.0 {
        f64::INFINITY
    } else {
        x.exp() - 2.0
    })
}

#[test]
fn nonfinite_trials_shrink_radius_and_reuse_jacobian() {
    let problem = Callbacks::new(guarded_exp, |x| Ok(x.exp()));
    let result = Executor::from_start(
        problem,
        TrustRegionReflective::new().with_initial_radius(10.0),
        vec![-1.0],
    )
    .max_iter(100)
    .run()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    assert!((result.param()[0] - 2.0_f64.ln()).abs() < 1e-8);
    assert!(
        result.state.counts().residual_evals
            > result.state.counts().jacobian_evals
    );
    assert_eq!(result.state.counts().jacobian_evals, result.iter() + 1);
}

#[test]
fn retry_exhaustion_preserves_the_current_state() {
    let problem = Callbacks::new(guarded_exp, |x| Ok(x.exp()));
    let result = Executor::from_start(
        problem,
        TrustRegionReflective::new()
            .with_initial_radius(10.0)
            .with_max_inner_attempts(1),
        vec![-1.0],
    )
    .run()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverFailed);
    assert_eq!(result.param(), &vec![-1.0]);
    assert_eq!(result.iter(), 0);
    assert_eq!(result.state.counts().residual_evals, 2);
    assert_eq!(result.state.counts().jacobian_evals, 1);
    assert!(
        (result.current_record().unwrap().cost.unwrap()
            - 0.5 * guarded_exp(-1.0).unwrap().powi(2))
        .abs()
            < 1e-15
    );
}

#[test]
fn equal_cost_alone_does_not_establish_numerical_no_progress() {
    let result = Executor::from_start(
        cost_floor_problem(2.0),
        TrustRegionReflective::new()
            .with_absolute_scaled_gradient_tolerance(1e-10)
            .with_max_inner_attempts(1),
        vec![0.0, 1.0],
    )
    .max_iter(200)
    .run()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverFailed);
    assert_eq!(result.iter(), 4);
    assert_eq!(result.current_record().unwrap().cost.unwrap(), 2.0);
    assert_eq!(result.state.counts().residual_evals, 6);
    assert_eq!(result.state.counts().jacobian_evals, 5);
}

#[test]
fn collapsed_trials_after_invalid_or_worse_costs_remain_failures() {
    for residual in [
        (|x| Ok(if x == 1.0 { 1.0 } else { f64::INFINITY })) as Callback,
        |x| Ok(if x == 1.0 { 1.0 } else { 2.0 }),
        // Early equal-cost rejections must not mask later invalid trials.
        |x| {
            Ok(if x == 1.0 || x < 1.0 - 1e-8 {
                1.0
            } else {
                f64::NAN
            })
        },
    ] {
        let result = Executor::from_start(
            Callbacks::new(residual, |_| Ok(1.0)),
            TrustRegionReflective::new(),
            vec![1.0],
        )
        .max_iter(200)
        .run()
        .unwrap();
        assert_eq!(result.report.code(), TerminationCode::SolverFailed);
        assert_eq!(result.param(), &[1.0]);
        assert_eq!(result.current_record().unwrap().cost.unwrap(), 0.5);
        assert_eq!(result.iter(), 0);
        assert_eq!(result.state.counts().jacobian_evals, 1);
        assert!(result.state.counts().residual_evals > 10);
    }
}

#[test]
fn invalid_evaluations_and_typed_errors() {
    for problem in [
        Callbacks::new(|_| Ok(f64::NAN), |_| Ok(1.0)),
        Callbacks::new(|x| Ok(x - 2.0), |_| Ok(f64::INFINITY)),
        Callbacks::new(
            |x| Ok(x - 2.0),
            |x| Ok(if x == 0.0 { 1.0 } else { f64::NAN }),
        ),
    ] {
        let result = Executor::from_start(
            problem,
            TrustRegionReflective::new(),
            vec![0.0],
        )
        .max_iter(10)
        .run()
        .unwrap();
        assert_eq!(result.report.code(), TerminationCode::SolverFailed);
        assert_eq!(result.param(), &vec![0.0]);
        assert_eq!(result.iter(), 0);
    }
    for problem in [
        Callbacks::new(|_| Err("residual abort"), |_| Ok(1.0)),
        Callbacks::new(|x| Ok(x - 2.0), |_| Err("Jacobian abort")),
        Callbacks::new(
            |x| {
                if x == 0.0 {
                    Ok(-2.0)
                } else {
                    Err("trial abort")
                }
            },
            |_| Ok(1.0),
        ),
    ] {
        assert!(
            Executor::from_start(
                problem,
                TrustRegionReflective::new(),
                vec![0.0]
            )
            .run()
            .is_err()
        );
    }
}

#[test]
fn disabled_and_exact_gradient_tolerances() {
    for (tol, reason) in [
        (None, TerminationCode::SolverFailed),
        (Some(0.0), TerminationCode::SolverConverged),
    ] {
        let problem = Callbacks::new(Ok, |_| Ok(1.0));
        let result = Executor::from_start(
            problem,
            TrustRegionReflective::new()
                .with_absolute_scaled_gradient_tolerance(tol),
            vec![0.0],
        )
        .max_iter(2)
        .run()
        .unwrap();
        assert_eq!(result.report.code(), reason);
    }
}

#[test]
fn invalid_configuration_panics() {
    for value in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(
            std::panic::catch_unwind(|| TrustRegionReflective::new::<
                Vec<f64>,
                DenseMatrix,
            >()
            .with_absolute_scaled_gradient_tolerance(value))
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| TrustRegionReflective::new::<
                Vec<f64>,
                DenseMatrix,
            >()
            .with_initial_radius(value))
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| TrustRegionReflective::new::<
                Vec<f64>,
                DenseMatrix,
            >()
            .with_rank_tolerance(value))
            .is_err()
        );
    }
    assert!(
        std::panic::catch_unwind(|| TrustRegionReflective::<f64>::new::<
            Vec<f64>,
            DenseMatrix,
        >()
        .with_max_inner_attempts(0))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| TrustRegionReflective::<f64>::new::<
            Vec<f64>,
            DenseMatrix,
        >()
        .with_max_subproblem_iterations(0))
        .is_err()
    );
}

#[test]
fn bound_aware_numerical_jacobian() {
    let mut p = Callbacks::new(
        |x| {
            if (0.0..=1.0).contains(&x) {
                Ok(x - 2.0)
            } else {
                Err("outside bounds")
            }
        },
        |_| panic!("use numerical Jacobian"),
    );
    p.lower = vec![0.0];
    p.upper = vec![1.0];
    // A fixed probe avoids cancellation in MINPACK-style relative steps at
    // the tiny initial displacement from the lower bound.
    let p =
        basin::BoundedFiniteDiff::new(p, vec![0.0], vec![1.0]).with_step(1e-6);
    let result =
        Executor::from_start(p, TrustRegionReflective::new(), vec![0.0])
            .max_iter(100)
            .run()
            .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    assert!((result.param()[0] - 1.0).abs() < 1e-7);
}

#[test]
fn malformed_bounds_return_errors_and_nonfinite_starts_panic() {
    for p in [
        Model::linear(&[1.0], &[0.0], &[1.0], &[0.0]),
        Model::linear(&[1.0], &[0.0], &[f64::NAN], &[1.0]),
        Model::linear(&[1.0], &[0.0], &[], &[1.0]),
    ] {
        let result =
            Executor::from_start(p, TrustRegionReflective::new(), vec![0.0])
                .run();
        assert!(matches!(
            result,
            Err(basin::ConstraintSolveError::InvalidConstraints(_))
        ));
    }
    assert!(
        std::panic::catch_unwind(|| Executor::from_start(
            Model::rosenbrock(),
            TrustRegionReflective::new(),
            vec![f64::INFINITY, 2.0]
        )
        .run())
        .is_err()
    );
}
