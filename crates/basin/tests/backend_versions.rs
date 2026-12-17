//! Backend implementations must survive Cargo feature unification.

#[path = "support/bfgs_initial_inverse_hessian.rs"]
mod bfgs_initial_inverse_hessian;
#[path = "support/square_hessians.rs"]
mod square_hessians;

#[cfg(feature = "ndarray_v0_16")]
#[test]
fn ndarray_0_16_norm_survives_newer_features() {
    let x = ::ndarray_0_16::array![3.0_f64, 4.0];
    assert_eq!(basin::NormSquared::norm_squared(&x), 25.0);
}

#[cfg(feature = "ndarray_v0_17")]
#[test]
fn ndarray_0_17_norm() {
    let x = ndarray::array![3.0_f64, 4.0];
    assert_eq!(basin::NormSquared::norm_squared(&x), 25.0);
}

macro_rules! dense_checks {
    ($vector:ty, $matrix:ty, $scalar:ty, $make:expr) => {
        dense_checks!($vector, $matrix, $scalar, $make, dynamic)
    };
    (@dynamic_checks dynamic, $v:ty, $f:ty, $make:expr) => {{
        crate::bfgs_initial_inverse_hessian::check::<$v, $f>($make);
        crate::square_hessians::check::<$v, $f>($make);
    }};
    (@dynamic_checks fixed, $v:ty, $f:ty, $make:expr) => {};
    (@matrix_shapes dynamic) => {
        [(0, 0), (3, 2), (3, 2), (1, 4), (0, 2)]
    };
    (@matrix_shapes fixed) => {
        [(0, 2), (3, 2), (3, 2), (1, 2), (0, 2)]
    };
    ($vector:ty, $matrix:ty, $scalar:ty, $make:expr, $storage:ident) => {{
        use basin::CountsMirror as _;
use basin::{
            Bfgs, CostFunction, Executor, FactorizePivotedQr,
            FirstOrderState, Gradient, Lbfgs, Lbfgsb, LinearSolveSpd, MatVec,
            MatrixIdentity, NormSquared, RegularizedQrSolve, ScaleInPlace,
            State};
        use std::convert::Infallible;
        type V = $vector;
        type M = $matrix;
        type F = $scalar;
        let make = $make;
        let x = make(&[3.0, 4.0]);
        assert_eq!(NormSquared::norm_squared(&x), 25.0);
        let [initial, shapes @ ..] = dense_checks!(@matrix_shapes $storage);
        let mut filled = <V as basin::DenseMatrixFromFn<F>>::dense_from_fn(
            initial.0, initial.1, |_, _| unreachable!(),
        );
        for (rows, cols) in shapes {
            let mut visits = 0;
            <V as basin::DenseMatrixFromFn<F>>::dense_from_fn_into(
                rows, cols,
                |i, j| {
                    visits += 1;
                    (10 * i + j) as F
                },
                &mut filled,
            );
            assert_eq!(visits, rows * cols);
            assert_eq!(basin::MatrixShape::matrix_rows(&filled), rows);
            assert_eq!(basin::MatrixShape::matrix_cols(&filled), cols);
            for i in 0..rows {
                for j in 0..cols {
                    assert_eq!(basin::MatrixIndex::matrix_entry(&filled, i, j), (10 * i + j) as F);
                }
            }
        }
        let identity = <M as MatrixIdentity>::identity(2);
        let product = identity.matvec(&x);
        let solved = identity.solve_spd(&x).unwrap();
        let qr = identity.factorize_pivoted_qr(&x).unwrap();
        let qr_solution =
            qr.solve_regularized(0.0, &make(&[1.0, 1.0]), None).unwrap();
        for actual in [product, solved, qr_solution] {
            for i in 0..2 {
                assert!((actual[i] - x[i]).abs() < 32.0 * F::EPSILON);
            }
        }
        struct Quadratic {
            lower: V,
            upper: V,
            a: M,
            b: V,
        }

        impl basin::Constraints for Quadratic {
            type Set = basin::NoConstraints;
            fn constraints(&self) -> basin::NoConstraints {
                basin::NoConstraints::EMPTY
            }
        }

        impl CostFunction for Quadratic {
            type Param = V;
            type Output = F;
            type Error = Infallible;
            fn cost(&self, x: &V) -> Result<F, Infallible> {
                Ok(NormSquared::norm_squared(x))
            }
        }
        impl Gradient for Quadratic {
            type Gradient = V;
            fn gradient(&self, x: &V) -> Result<V, Infallible> {
                let mut gradient = x.clone();
                gradient.scale_in_place(2.0);
                Ok(gradient)
            }
        }
        impl basin::MiniBatchGradient for Quadratic {
            type Gradient = V;
            fn n_samples(&self) -> usize {
                7
            }
            fn batch_gradient(
                &self,
                x: &V,
                _: &[usize],
            ) -> Result<V, Infallible> {
                self.gradient(x)
            }
        }
        impl basin::Hessian for Quadratic {
            type Hessian = M;
            fn hessian(&self, x: &V) -> Result<M, Infallible> {
                let mut h = <M as MatrixIdentity>::identity(
                    basin::VectorLen::vec_len(x),
                );
                h.scale_in_place(2.0);
                Ok(h)
            }
        }
        impl basin::HessianProduct for Quadratic {
            fn hessian_product(&self, _: &V, v: &V) -> Result<V, Infallible> {
                self.gradient(v)
            }
        }





impl Quadratic  {

            /// Access this problem's constraints.
            pub fn constraints(&self, x: &V) -> Result<V, Infallible> {
                let mut constraints = x.clone();
                constraints[0] = 1.0 - x[0];
                constraints[1] = -1.0;
                Ok(constraints)
            }
        }
        impl basin::NonlinearInequalityValues for Quadratic {
            type Param = V;
            type Values = V;
            type Error = Infallible;
            fn nonlinear_inequalities(
                &self,
                x: &Self::Param,
            ) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>> {
                self.constraints(x)
                    .map_err(basin::ConstraintSolveError::Evaluation)
            }
        }

        impl basin::ConstraintJacobian for Quadratic {
            type Param = V;
            type Jacobian = M;
            type Error = Infallible;
            fn constraint_jacobian(
                &self,
                x: &Self::Param,
            ) -> Result<Self::Jacobian, basin::ConstraintSolveError<Self::Error>> {
                let mut diagonal = x.clone();
                diagonal[0] = -1.0;
                diagonal[1] = 0.0;
                Ok(<M as basin::MatrixFromDiagonal<V>>::from_diagonal(
                    &diagonal,
                ))
            }
        }

        let problem = || Quadratic {
            lower: make(&[-5.0, -5.0]),
            upper: make(&[5.0, 5.0]),
            a: <M as MatrixIdentity>::identity(2),
            b: make(&[1.0, 1.0]),
        };
        let boxed = |p:Quadratic| {let bounds=basin::BoxBounds::new(Some(p.lower.clone()),Some(p.upper.clone()));basin::Constrained::new(p,basin::ConstraintSet::new().with_bounds(bounds))};
        let nonlinear = |p:Quadratic| basin::Constrained::new(p,basin::ConstraintSet::new().with_nonlinear_inequalities(2));
        let full = |p:Quadratic| {let bounds=basin::BoxBounds::new(Some(p.lower.clone()),Some(p.upper.clone()));basin::Constrained::new(p,basin::ConstraintSet::new().with_bounds(bounds).with_nonlinear_inequalities(2))};
        let linear_eq = |p:Quadratic| {let block=basin::LinearBlock::new(p.a.clone(),p.b.clone());basin::Constrained::new(p,basin::ConstraintSet::new().with_linear_equalities(block))};
        let linear_ineq = |p:Quadratic| {let block=basin::LinearBlock::new(p.a.clone(),p.b.clone());basin::Constrained::new(p,basin::ConstraintSet::new().with_linear_inequalities(block))};
        macro_rules! powell_run {
            ($problem:expr, $solver:expr, $seed:expr) => {{
                let result = Executor::from_start($problem, $solver, $seed)
                    .require_evaluated_state()
                    .max_iter(200)
                    .run_with_solver()
                    .unwrap();
                let (point, cost) = result.state.current().unwrap();
                assert_eq!(cost, NormSquared::norm_squared(point));
                assert!(cost < 128.0 * F::EPSILON);
                assert_eq!(result.state.counts(), &result.counts);
                assert_eq!(result.state.cost_evals(), result.counts.cost_evals);
                assert_eq!(
                    result.counts.total_work(),
                    result.counts.cost_evals
                );
                assert!(result.solver.rho().unwrap() <= F::EPSILON.sqrt());
            }};
        }
        powell_run!(
            problem(), basin::Newuoa::new().with_final_radius(F::EPSILON.sqrt()),
            x.clone()
        );
        powell_run!(
            boxed(problem()), basin::Bobyqa::new().with_final_radius(F::EPSILON.sqrt()),
            x.clone()
        );
        powell_run!(
            linear_ineq(problem()), basin::Lincoa::new().with_final_radius(F::EPSILON.sqrt()),
            make(&[0.5, 0.5])
        );
        macro_rules! cobyla_run {
            ($problem:expr, $blocks:expr) => {{
                let result = Executor::from_start(
                    $problem,
                    basin::Cobyla::new().with_final_radius(F::EPSILON.sqrt()),
                    make(&[0.0, 0.0]),
                )
                .require_evaluated_state()
                .max_iter(200)
                .run_with_solver()
                .unwrap();
                let (point, cost, violation) = result.state.current().unwrap();
                assert_eq!(cost, NormSquared::norm_squared(point));
                assert!((cost - 1.0).abs() < 8.0 * F::EPSILON.sqrt());
                assert!(violation.value < 8.0 * F::EPSILON.sqrt());
                assert_eq!(*violation.measure(), basin::ViolationMeasure::LInf);
                assert_eq!(*violation.scaling(), basin::ViolationScaling::Unscaled);
                assert_eq!(*violation.transformation(), basin::ViolationTransformation::PrimaModeration);
                assert_eq!(result.state.current(), result.state.best());
                assert_eq!(result.state.counts(), &result.counts);
                assert_eq!(
                    result.counts.constraint_value_evals,
                    $blocks * result.counts.cost_evals
                );
                assert_eq!(result.state.cost_evals(), result.counts.cost_evals);
                assert!(result.solver.rho().unwrap() <= F::EPSILON.sqrt());
            }};
        }
        cobyla_run!(nonlinear(problem()), 1);
        cobyla_run!(full(problem()), 1);
        macro_rules! mads_run {
            ($problem:expr, $solver:expr, $target:expr, $blocks:expr) => {{
                let result = Executor::from_start(
                    $problem,
                    $solver.with_minimum_poll_size(F::EPSILON.sqrt()),
                    make(&[0.5, 0.5]),
                )
                .require_evaluated_state()
                .max_iter(200)
                .run_with_solver()
                .unwrap();
                assert_eq!(
                    result.state.current_record().unwrap().cost.unwrap(),
                    NormSquared::norm_squared(result.state.param())
                );
                assert!(
                    (result.state.current_record().unwrap().cost.unwrap() - $target).abs()
                        < 8.0 * F::EPSILON.sqrt()
                );
                assert_eq!(result.state.counts(), &result.counts);
                assert_eq!(
                    result.counts.constraint_value_evals,
                    $blocks * result.counts.cost_evals
                );
                assert_eq!(result.state.cost_evals(), result.counts.cost_evals);
                assert!(
                    result.solver.poll_size().unwrap() <= F::EPSILON.sqrt()
                );
                assert!(result.solver.mesh_index().unwrap() > 0);
            }};
        }
        mads_run!(problem(),basin::Mads::new(), 0.0, 0);
        mads_run!(boxed(problem()),basin::Mads::new().bounded(), 0.0, 0);
        mads_run!(nonlinear(problem()),basin::Mads::new().constrained(), 1.0, 1);
        let slsqp = Executor::from_start(
            full(problem()),
            basin::Slsqp::new()
                .with_absolute_accuracy_tolerance(F::EPSILON.sqrt()),
            make(&[0.0, 0.5]),
        )
        .require_evaluated_state()
        .max_iter(50)
        .run_with_solver()
        .unwrap();
        let (point, cost, gradient, violation) = slsqp.state.current().unwrap();
        assert_eq!(cost, NormSquared::norm_squared(point));
        assert_eq!(gradient, &problem().gradient(point).unwrap());
        assert!((cost - 1.0).abs() < 8.0 * F::EPSILON.sqrt());
        assert!(violation.value < 8.0 * F::EPSILON.sqrt());
        assert_eq!(*violation.measure(), basin::ViolationMeasure::L1);
        assert_eq!(*violation.scaling(), basin::ViolationScaling::Unscaled);
        assert_eq!(*violation.transformation(), basin::ViolationTransformation::NonFiniteToInfinity);
        assert_eq!(slsqp.solver.failure(), None);
        assert_eq!(slsqp.state.counts(), &slsqp.counts);
        assert_eq!(slsqp.state.cost_evals(), slsqp.counts.cost_evals);
        assert_eq!(
            basin::GradientState::gradient_evals(&slsqp.state),
            slsqp.counts.gradient_evals
        );
        assert!(slsqp.counts.constraint_value_evals > 0);
        assert!(slsqp.counts.constraint_jacobian_evals > 0);
        macro_rules! cma_run {
            ($solver:expr, $bounded:expr, $problem:expr) => {{
                let result = Executor::new(
                    $problem,
                    $solver,
                    basin::PopulationProgress::from_point(make(&[0.4, -0.4])),
                )
                .require_evaluated_state()
                .max_iter(35)
                .run_with_solver()
                .unwrap();
                for (point, cost) in result
                    .state
                    .candidates()
                    .iter()
                    .zip(result.state.costs().iter().copied())
                    .chain(result.state.current())
                    .chain(result.state.best())
                {
                    assert_eq!(cost, NormSquared::norm_squared(point));
                    if $bounded {
                        for i in 0..2 {
                            assert!((-5.0..=5.0).contains(&point[i]));
                        }
                    }
                }
                assert!(result.state.selected_record().unwrap().cost.unwrap() < 0.01);
                assert_eq!(result.state.counts(), &result.counts);
                assert_eq!(result.state.cost_evals(), result.counts.cost_evals);
                result
            }};
        }
        let cma = cma_run!(
            basin::CmaEs::<V, M, F>::new(91, 0.7)
                .with_lambda(6)
                .with_stds(make(&[1.0, 0.3])),
            false, problem()
        );
        assert_eq!(cma.counts.cost_evals, 36 * 7);
        let bounded_cma = cma_run!(
            basin::BoundedCmaEs::<V, M, F>::new(91, 0.7).with_lambda(6),
            true, boxed(problem())
        );
        assert_eq!(bounded_cma.counts.cost_evals, 36 * 7);
        cma_run!(
            basin::CmaInject::with_inner_solver(
                basin::CmaEs::<V, M, F>::new(91, 0.7).with_lambda(6),
                basin::NelderMead::adaptive()
            )
            .with_inner_max_iter(3),
            false, problem()
        );
        let injected_cma = cma_run!(
            basin::BoundedCmaInject::with_inner_solver(
                basin::BoundedCmaEs::<V, M, F>::new(91, 0.7).with_lambda(6),
                basin::Lbfgsb::new()
            )
            .with_inner_max_iter(3),
            true, boxed(problem())
        );
        assert!(injected_cma.counts.gradient_evals > 0);
        macro_rules! chain_run {
            ($solver:expr) => {{
                let result = Executor::new(
                    basin::SamplingDomain::new(boxed(problem())),
                    $solver
                        .with_pop_size(4)
                        .with_nfrec(2)
                        .with_ls_intensity(18),
                    basin::PopulationProgress::empty(),
                )
                .require_evaluated_state()
                .max_iter(15)
                .run_with_solver()
                .unwrap();
                for (point, &cost) in
                    result.state.candidates().iter().zip(result.state.costs())
                {
                    assert_eq!(cost, NormSquared::norm_squared(point));
                }
                assert!(result.state.selected_record().unwrap().cost.unwrap() < 0.2);
                assert_eq!(result.state.counts(), &result.counts);
                assert_eq!(result.state.cost_evals(), result.counts.cost_evals);
            }};
        }
        chain_run!(basin::MaLsChCma::<V, M, F>::new(71));
        chain_run!(basin::MaLsChSw::<V, F>::new(71));
        macro_rules! population_run {
            ($solver:expr) => {{
                let result = Executor::new(
                    boxed(problem()),
                    $solver,
                    basin::PopulationProgress::from_population(vec![
                        make(&[3.0, 4.0]),
                        make(&[-3.0, -4.0]),
                        make(&[8.0, -8.0]),
                        make(&[-2.0, 1.0]),
                    ]),
                )
                .require_evaluated_state()
                .max_iter(40)
                .run_with_solver()
                .unwrap();
                for (point, &cost) in
                    result.state.candidates().iter().zip(result.state.costs())
                {
                    assert_eq!(cost, NormSquared::norm_squared(point));
                    for i in 0..2 {
                        assert!((-5.0..=5.0).contains(&point[i]));
                    }
                }
                let (best, cost) = result.state.best().unwrap();
                assert_eq!(cost, NormSquared::norm_squared(best));
                assert!(cost <= 5.0);
                assert_eq!(result.state.counts(), &result.counts);
                result
            }};
        }
        let random = population_run!(basin::RandomSearch::new(4, 73));
        assert_eq!(random.state.cost_evals(), 4 * 41);
        let de = population_run!(basin::De::new(73).with_pop_size(4));
        assert_eq!(de.state.cost_evals(), 4 * 41);
        let ssga = population_run!(basin::Ssga::new(73).with_pop_size(4));
        assert_eq!(ssga.state.cost_evals(), 4 + 2 * 40);
        let injected = population_run!(
            basin::DeInject::with_inner_solver(
                basin::De::new(73).with_pop_size(4),
                basin::Lbfgsb::new()
            )
            .with_inner_max_iter(10)
            .with_refine_every(3)
        );
        assert!(injected.state.selected_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        assert!(injected.counts.gradient_evals > 0);
        assert_eq!(injected.state.cost_evals(), injected.counts.cost_evals);
        let swarm = Executor::new(
            boxed(problem()),
            basin::GlobalBestPso::new(73).with_swarm_size(16),
            basin::PopulationProgress::empty(),
        )
        .require_evaluated_state()
        .max_iter(150)
        .run_with_solver()
        .unwrap();
        assert!(swarm.state.selected_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        assert_eq!(swarm.state.cost_evals(), 16 * 151);
        assert_eq!(swarm.state.counts(), &swarm.counts);
        assert_eq!(swarm.solver.velocities().len(), 16);
        for (i, (point, &cost)) in swarm
            .state
            .candidates()
            .iter()
            .zip(swarm.state.costs())
            .enumerate()
        {
            assert_eq!(cost, NormSquared::norm_squared(point));
            assert_eq!(
                swarm.solver.personal_best_costs()[i],
                NormSquared::norm_squared(
                    &swarm.solver.personal_best_positions()[i]
                )
            );
        }
        let gbnm =
            Executor::from_start(boxed(problem()), basin::Gbnm::new(73), x.clone())
                .require_evaluated_state()
                .max_iter(200)
                .run_with_solver()
                .unwrap();
        let (best, cost) = gbnm.state.best().unwrap();
        assert_eq!(cost, NormSquared::norm_squared(best));
        assert!(cost < 1e-3);
        assert_eq!(
            gbnm.state.current().unwrap().0[0],
            gbnm.solver.vertices()[0][0]
        );
        assert_eq!(gbnm.state.counts(), &gbnm.counts);
        assert_eq!(gbnm.state.cost_evals(), gbnm.counts.total_work());
        let simplex = Executor::from_start(
            problem(),
            basin::NelderMead::adaptive(),
            x.clone(),
        )
        .require_evaluated_state()
        .max_iter(200)
        .run()
        .unwrap();
        assert!(simplex.selected_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        assert_eq!(
            simplex.state.counts().total_work(),
            simplex.state.counts().cost_evals
        );
        assert_eq!(
            simplex.state.current().unwrap().1,
            NormSquared::norm_squared(simplex.state.current().unwrap().0)
        );
        let projected_simplex = Executor::from_start(
            boxed(problem()),
            basin::NelderMead::new().projected(),
            x.clone(),
        )
        .require_evaluated_state()
        .max_iter(200)
        .run()
        .unwrap();
        assert!(projected_simplex.selected_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        assert_eq!(
            projected_simplex.state.counts().total_work(),
            projected_simplex.state.counts().cost_evals
        );
        let bfgs = Executor::new(
            problem(),
            Bfgs::<_, F>::with_line_search(basin::Wolfe::<F>::new()),
            FirstOrderState::<V, F>::new(x.clone()),
        )
        .max_iter(50)
        .run()
        .unwrap();
        assert!(bfgs.current_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        let seeded = Executor::from_start(
            problem(),
            Bfgs::<_, F>::with_line_search(basin::Wolfe::<F>::new()),
            x.clone(),
        )
        .max_iter(50)
        .run()
        .unwrap();
        assert!(seeded.current_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        dense_checks!(@dynamic_checks $storage, V, F, make);
        let lbfgs = Executor::new(
            boxed(problem()),
            Lbfgsb::<_, F>::with_line_search(basin::MoreThuente::<F>::new())
                .with_m_capacity(5),
            FirstOrderState::new(x.clone()),
        )
        .max_iter(50)
        .run()
        .unwrap();
        assert!(lbfgs.current_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        let unbounded = Executor::from_start(
            problem(),
            Lbfgs::<_, F>::new().with_m_capacity(5),
            x.clone(),
        )
        .require_evaluated_state()
        .max_iter(50)
        .run()
        .unwrap();
        assert!(unbounded.current_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        let descent = Executor::from_start(
            problem(),
            basin::GradientDescent::new(0.25).with_momentum(0.2),
            x.clone(),
        )
        .require_evaluated_state()
        .max_iter(50)
        .run()
        .unwrap();
        assert!(descent.current_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        let hopping = Executor::from_start(
            problem(),
            basin::BasinHopping::new(
                basin::GradientDescent::new(0.25)
                    .with_absolute_gradient_infinity_tolerance(None),
                73,
            )
            .with_inner_max_iter(25)
            .with_adaptive_interval(2),
            x.clone(),
        )
        .require_evaluated_state()
        .max_iter(3)
        .run()
        .unwrap();
        assert!(hopping.current_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        assert_eq!(hopping.state.counts().cost_evals, 104);
        assert_eq!(hopping.state.counts().gradient_evals, 104);
        let constrained = Executor::from_start(
            linear_eq(problem()),
            basin::AugmentedLagrangianMethod::with_inner_solver(
                basin::GradientDescent::new(0.05),
            )
            .with_inner_max_iter(100),
            make(&[0.0, 0.0]),
        )
        .require_evaluated_state()
        .max_iter(6)
        .run()
        .unwrap();
        let (_, best_cost, violation) = constrained.state.best().unwrap();
        assert!(violation.value < 1e-4);
        assert_eq!(*violation.measure(), basin::ViolationMeasure::L2);
        assert_eq!(*violation.scaling(), basin::ViolationScaling::Unscaled);
        assert_eq!(*violation.transformation(), basin::ViolationTransformation::Identity);
        assert!((best_cost - 2.0).abs() < 1e-3);
        for barrier_mode in [false, true] {
            let probe = Quadratic {
                lower: make(&[-5.0, -5.0]),
                upper: make(&[5.0, 5.0]),
                a: <M as basin::MatrixFromDiagonal<V>>::from_diagonal(&make(
                    &[1.0, 0.0],
                )),
                b: make(if barrier_mode {
                    &[1.0, 1.0]
                } else {
                    &[0.0, 0.0]
                }),
            };
            let start = make(&[0.0, 3.0]);
            let code = if barrier_mode {
                Executor::from_start(
                    linear_ineq(probe),
                    basin::BarrierMethod::with_inner_solver(
                        basin::GradientDescent::new(0.0 as F),
                    )
                    .with_inner_max_iter(1),
                    start,
                )
                .max_iter(12)
                .run()
                .unwrap()
                .report
                .code()
            } else {
                Executor::from_start(
                    linear_eq(probe),
                    basin::AugmentedLagrangianMethod::with_inner_solver(
                        basin::GradientDescent::new(0.0 as F),
                    )
                    .with_inner_max_iter(1),
                    start,
                )
                .max_iter(12)
                .run()
                .unwrap()
                .report
                .code()
            };
            assert_eq!(code, basin::TerminationCode::MaxIter);
        }
        let mut fixed_problem = problem();
        fixed_problem.lower = make(&[1.0, 2.0]);
        fixed_problem.upper = fixed_problem.lower.clone();
        let fixed = Executor::from_start(
            boxed(fixed_problem),
            basin::Gbnm::new(42),
            x.clone(),
        )
        .max_iter(10)
        .run()
        .unwrap();
        assert_eq!(
            fixed.report.code(),
            basin::TerminationCode::SolverConverged
        );
        assert_eq!(fixed.counts.cost_evals, 1);
        assert_eq!(fixed.state.iter(), 0);
        for start in [make(&[0.0, 0.0]), x.clone()] {
            let barrier = Executor::from_start(
                linear_ineq(problem()),
                basin::BarrierMethod::with_inner_solver(
                    basin::GradientDescent::with_line_search(
                        basin::Backtracking::<F>::new(),
                    )
                    .with_absolute_gradient_l2_tolerance(1e-5 as F),
                ),
                start,
            )
            .require_evaluated_state()
            .max_iter(20)
            .run()
            .unwrap();
            let (best, cost) = barrier.state.best().unwrap();
            assert!(best[0] < 1.0 && best[1] < 1.0);
            assert!(cost < 1e-4);
            assert_eq!(cost, NormSquared::norm_squared(best));
            assert!(barrier.state.counts().gradient_evals > 0);
        }
        let annealing = Executor::from_start(
            problem(),
            basin::SimulatedAnnealing::new(
                |x: &V, _: F, _: &mut basin::core::rng::ChaCha8Rng| {
                    let mut candidate = x.clone();
                    candidate.scale_in_place(0.5);
                    candidate
                },
                1.0,
                basin::TemperatureSchedule::<F>::geometric(0.9),
                73,
            )
            .with_reannealing_fixed(7),
            x.clone(),
        )
        .require_evaluated_state()
        .max_iter(30)
        .run_with_solver()
        .unwrap();
        assert!(annealing.current_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        assert_eq!(annealing.state.accepted_moves(), 30);
        assert_eq!(annealing.state.rejected_moves(), 0);
        assert_eq!(annealing.state.last_accepted_iter(), 30);
        assert_eq!(annealing.state.counts().cost_evals, 31);
        assert_eq!(annealing.state.counts().total_work(), 31);
        assert_eq!(annealing.solver.reannealings(), 4);
        let stochastic = Executor::from_start(
            problem(),
            basin::Sgd::new(0.25, 2, 73).with_momentum(0.2),
            x.clone(),
        )
        .require_evaluated_state()
        .max_iter(50)
        .run()
        .unwrap();
        assert!(stochastic.current_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        assert_eq!(stochastic.state.counts().gradient_evals, 50);
        assert_eq!(stochastic.state.counts().cost_evals, 17);
        let random_walk = Executor::from_start(
            problem(),
            basin::SolisWets::new(73).with_initial_step_size(0.4),
            x.clone(),
        )
        .require_evaluated_state()
        .max_iter(500)
        .run()
        .unwrap();
        assert!(random_walk.current_record().unwrap().cost.unwrap() < 1e-4);
        let projected = Executor::from_start(
            boxed(problem()),
            basin::ProjectedGradientDescent::new(0.25),
            x.clone(),
        )
        .require_evaluated_state()
        .max_iter(50)
        .run()
        .unwrap();
        assert!(projected.current_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        let exact = Executor::from_start(
            problem(),
            basin::TrustRegion::with_subproblem(basin::Steihaug::new()),
            x.clone(),
        )
        .require_evaluated_state()
        .max_iter(50)
        .run()
        .unwrap();
        assert!(exact.current_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
        let matrix_free = Executor::from_start(
            problem(),
            basin::TrustRegion::matrix_free_with(basin::Steihaug::new()),
            x,
        )
        .require_evaluated_state()
        .max_iter(50)
        .run()
        .unwrap();
        assert!(matrix_free.current_record().unwrap().cost.unwrap() < 128.0 * F::EPSILON);
    }};
}

#[test]
fn vec_f32_dense_and_solvers() {
    dense_checks!(Vec<f32>, basin::DenseMatrix<f32>, f32, |x: &[f32]| x
        .to_vec());
}

#[test]
fn vec_f64_dense_and_solvers() {
    dense_checks!(Vec<f64>, basin::DenseMatrix, f64, |x: &[f64]| x.to_vec());
}

#[cfg(any(
    feature = "nalgebra_all",
    feature = "ndarray_all",
    feature = "faer_all"
))]
macro_rules! simplex_check {
    ($make:expr) => {{
        use basin::IntoInitialSimplex;
        let initial = ($make)(&[2.0_f64, 0.0]);
        let simplex = initial.into_initial_simplex(0.05);
        assert_eq!(simplex.len(), 3);
        assert_eq!(simplex[0][0], 2.0);
        assert_eq!(simplex[1][0], 2.1);
        assert_eq!(simplex[2][1], 0.00025);
    }};
}

#[cfg(all(
    feature = "problems",
    any(
        feature = "nalgebra_all",
        feature = "ndarray_all",
        feature = "faer_all"
    )
))]
macro_rules! corpus_checks {
    ($vector:ty, $matrix:ty, $make:expr) => {{
        use basin::problems::*;
        use basin::{
            CostFunction, Gradient, Jacobian, MatrixIdentity, NormSquared,
            Residual,
        };
        type V = $vector;
        type M = $matrix;
        let make = $make;
        let x = make(&[3.0, 4.0]);

        fn cost<P: CostFunction<Param = V, Output = f64>>() {}
        fn gradient<
            P: Gradient<Gradient = V> + CostFunction<Param = V, Output = f64>,
        >() {
        }
        fn jacobian<
            P: Jacobian<Jacobian = M> + Residual<Param = V, Output = V>,
        >() {
        }
        cost::<Ackley<V>>();
        cost::<AckleyBoxed<V>>();
        cost::<Beale<V>>();
        cost::<Booth<V>>();
        cost::<BoothBoxed<V>>();
        cost::<BoothBoxedResiduals<V>>();
        cost::<BoothResiduals<V>>();
        cost::<BukinN6<V>>();
        cost::<CrossInTray<V>>();
        cost::<Easom<V>>();
        cost::<Eggholder<V>>();
        cost::<ExponentialFit<V>>();
        cost::<GoldsteinPrice<V>>();
        cost::<Himmelblau<V>>();
        cost::<HolderTable<V>>();
        cost::<Levy<V>>();
        cost::<LevyBoxed<V>>();
        cost::<Matyas<V>>();
        cost::<McCormick<V>>();
        cost::<Picheny<V>>();
        cost::<PowellSingular<V>>();
        cost::<Rastrigin<V>>();
        cost::<RastriginBoxed<V>>();
        cost::<Rosenbrock<V>>();
        cost::<RosenbrockResiduals<V>>();
        cost::<SchafferN2<V>>();
        cost::<SchafferN4<V>>();
        cost::<Sphere<V>>();
        cost::<SphereBoxed<V>>();
        cost::<Step<V>>();
        cost::<StyblinskiTang<V>>();
        cost::<StyblinskiTangBoxed<V>>();
        cost::<ThreeHumpCamel<V>>();
        cost::<Zero<V>>();
        gradient::<Beale<V>>();
        gradient::<Booth<V>>();
        gradient::<BoothBoxed<V>>();
        gradient::<Easom<V>>();
        gradient::<GoldsteinPrice<V>>();
        gradient::<Himmelblau<V>>();
        gradient::<Levy<V>>();
        gradient::<LevyBoxed<V>>();
        gradient::<Matyas<V>>();
        gradient::<McCormick<V>>();
        gradient::<Picheny<V>>();
        gradient::<Rosenbrock<V>>();
        gradient::<SchafferN2<V>>();
        gradient::<Sphere<V>>();
        gradient::<StyblinskiTang<V>>();
        gradient::<StyblinskiTangBoxed<V>>();
        gradient::<ThreeHumpCamel<V>>();
        gradient::<Zero<V>>();
        jacobian::<BoothBoxedResiduals<V>>();
        jacobian::<BoothResiduals<V>>();
        jacobian::<PowellSingular<V>>();
        jacobian::<RosenbrockResiduals<V>>();
        let sphere = Sphere::<V>::new();
        assert_eq!(sphere.cost(&x).unwrap(), 25.0);
        assert_eq!(
            NormSquared::norm_squared(&sphere.gradient(&x).unwrap()),
            100.0
        );
        let boxed =
            SphereBoxed::<V>::new(make(&[-5.0, -5.0]), make(&[5.0, 5.0]));
        assert_eq!(boxed.lower()[0], -5.0);
        assert_eq!(boxed.upper()[1], 5.0);
        let residuals = RosenbrockResiduals::<V>::new();
        let at_minimum = make(&[1.0, 1.0]);
        assert_eq!(
            NormSquared::norm_squared(
                &residuals.residual(&at_minimum).unwrap()
            ),
            0.0
        );
        let jacobian = residuals.jacobian(&at_minimum).unwrap();
        assert_eq!(basin::MatrixIndex::matrix_entry(&jacobian, 0, 0), -20.0);
        let equality = EqualityConstrainedQuadratic::new(
            make(&[0.0, 0.0]),
            <M as MatrixIdentity>::identity(2),
            make(&[1.0, 1.0]),
        );
        assert_eq!(equality.b()[0], 1.0);
        assert_eq!(equality.cost(&x).unwrap(), 25.0);
    }};
}

#[cfg(all(
    feature = "problems",
    any(feature = "nalgebra_all", feature = "faer_all")
))]
macro_rules! sparse_problem_checks {
    (f32, $a:expr, $make:expr) => {};
    (f64, $a:expr, $make:expr) => {{
        use basin::problems::{SparseLeastSquares, SparseLeastSquaresBoxed};
        use basin::{Executor, GaussNewton, Jacobian, PointState, Residual};
        let a = $a;
        let make = $make;
        let target = make(&[1.0, 2.0]);
        let b = basin::MatVec::matvec(&a, &target);
        let bounded = SparseLeastSquaresBoxed::new(
            a.clone(),
            b.clone(),
            make(&[-5.0, -5.0]),
            make(&[5.0, 5.0]),
        );
        assert_eq!(bounded.lower()[0], -5.0);
        assert_eq!(bounded.upper()[1], 5.0);
        assert_eq!(
            basin::NormSquared::norm_squared(
                &bounded.residual(&target).unwrap()
            ),
            0.0
        );
        let jacobian = bounded.jacobian(&target).unwrap();
        let product = basin::MatVec::matvec(&jacobian, &target);
        assert_eq!(product[0], b[0]);
        let result = Executor::new(
            SparseLeastSquares::new(a, b),
            GaussNewton::new(),
            PointState::new(make(&[0.0, 0.0])),
        )
        .max_iter(10)
        .run()
        .unwrap();
        assert!(result.current_record().unwrap().cost.unwrap() < 1e-10);
    }};
}
#[cfg(any(feature = "nalgebra_all", feature = "faer_all"))]
macro_rules! sparse_checks {
    ($scalar:ident, $make_vector:expr, $make_matrix:expr) => {{
        use basin::{GramMatrix, LinearSolveSpd, MatVec};
        type F = $scalar;
        let make = $make_vector;
        let a = ($make_matrix)();
        let b = make(&[1.0, 2.0]);
        let x = a.solve_spd(&b).unwrap();
        assert!((x[0] - 1.0 / 11.0).abs() < 32.0 * F::EPSILON);
        assert!((x[1] - 7.0 / 11.0).abs() < 32.0 * F::EPSILON);
        let product = a.matvec(&x);
        let gram_product = a.gram().matvec(&x);
        let twice = a.matvec(&product);
        #[cfg(feature = "problems")]
        sparse_problem_checks!($scalar, a, make);
        for i in 0..2 {
            assert!((product[i] - b[i]).abs() < 64.0 * F::EPSILON);
            assert!((gram_product[i] - twice[i]).abs() < 256.0 * F::EPSILON);
        }
    }};
}
#[cfg(feature = "nalgebra_all")]
macro_rules! fixed_rectangular_fits {
    (@types fixed, $f:ty) => {
        type Rows = backend::SVector<$f, 3>;
        type Matrix = backend::SMatrix<$f, 3, 2>;
    };
    (@types runtime, $f:ty) => {
        type Rows = backend::DVector<$f>;
        type Matrix = backend::OMatrix<$f, backend::Dyn, backend::Const<2>>;
    };
    (@matrix fixed, $rows:expr) => { Matrix::from_row_slice(&[1.0, 0.0, 0.0, 2.0, 1.0, 1.0]) };
    (@matrix runtime, $rows:expr) => {
        Matrix::from_fn_generic(backend::Dyn($rows), backend::Const, |i, j| {
            [[1.0, 0.0], [0.0, 2.0], [1.0, 1.0], [2.0, -1.0]][i][j]
        })
    };
    ($shape:ident, $rows:literal, $scalar:ty $(, $finite_diff:path)?) => {{
        use basin::{
            BoundedFiniteDiff, BoundedLevenbergMarquardt, BoxBounds,
            Constrained, ConstraintSet, Dogleg, Executor, GaussNewton,
            HuberLoss, Jacobian, LevenbergMarquardt, LevenbergMarquardtQr,
            Method, MoreSorensen, Residual, RobustLeastSquares, TrustRegion, TrustRegionReflective,
        };
        use std::convert::Infallible;

        type F = $scalar;
        type Param = backend::SVector<F, 2>;
        fixed_rectangular_fits!(@types $shape, F);
        type Gram = backend::SMatrix<F, 2, 2>;

        #[derive(Clone, Copy)]
        struct Fit;

        impl Residual for Fit {
            type Param = Param;
            type Output = Rows;
            type Error = Infallible;

            fn residual(&self, x: &Param) -> Result<Rows, Infallible> {
                let u = x[0] - 2.0;
                let v = x[1] + 1.0;
                Ok(Rows::from_column_slice(&[u, 2.0 * v, u + v, 2.0 * u - v][..$rows]))
            }
        }

        impl Jacobian for Fit {
            type Jacobian = Matrix;

            fn jacobian(&self, _: &Param) -> Result<Matrix, Infallible> {
                Ok(fixed_rectangular_fits!(@matrix $shape, $rows))
            }
        }

        let start = Param::new(0.0, 0.0);
        let target = Param::new(2.0, -1.0);
        let lower = Param::new(0.0, -4.0);
        let upper = Param::new(4.0, 4.0);
        let bounded = |p| {
            Constrained::new(
                p,
                ConstraintSet::new()
                    .with_bounds(BoxBounds::new(Some(lower), Some(upper))),
            )
        };
        let numerical = |method| {
            BoundedFiniteDiff::new(bounded(Fit), lower, upper)
                .jacobian_method(method)
                .with_step(0.125)
        };
        let check = |x: &Param, solver: &str| {
            assert!((x - target).norm() <= (128.0 * F::EPSILON).max(1e-8), "{solver}, {} residuals: {x:?}", $rows);
        };

        macro_rules! solve {
            ($problem:expr, $solver:expr) => {{
                let result = Executor::from_start($problem, $solver, start)
                    .max_iter(100)
                    .run()
                    .unwrap();
                check(result.param(), stringify!($solver));
                let checkpoint = Executor::from_start($problem, $solver, start)
                    .max_iter(1)
                    .run_with_solver()
                    .unwrap()
                    .into_checkpoint().unwrap();
                let resumed = Executor::resume_from_checkpoint($problem, checkpoint)
                    .max_iter(100)
                    .run()
                    .unwrap();
                assert_eq!(resumed.param(), result.param(), stringify!($solver));
                assert_eq!(resumed.counts, result.counts, stringify!($solver));
            }};
        }

        macro_rules! unbounded_solvers {
            ($problem:expr) => {{
                solve!($problem, GaussNewton::<_, _, F, _, Gram>::new_with_gram());
                solve!($problem, LevenbergMarquardt::<_, _, F, _, Gram>::new_with_gram());
                solve!(
                    $problem,
                    LevenbergMarquardtQr::new()
                );
                solve!($problem, TrustRegion::least_squares_with_gram(Dogleg));
                solve!(
                    $problem,
                    TrustRegion::least_squares_with_gram(MoreSorensen::new())
                );
            }};
        }

        macro_rules! bounded_solvers {
            ($problem:expr) => {{
                solve!(
                    $problem,
                    BoundedLevenbergMarquardt::<_, _, F, _, Gram>::new_with_gram()
                );
                solve!(
                    $problem,
                    TrustRegionReflective::new()
                );
            }};
        }

        unbounded_solvers!(Fit);
        bounded_solvers!(bounded(Fit));
        let robust_scale = if $rows == 3 { 4.0 } else { 8.0 };
        unbounded_solvers!(RobustLeastSquares::new(Fit, HuberLoss).with_scale(robust_scale));
        bounded_solvers!(
            RobustLeastSquares::new(bounded(Fit), HuberLoss).with_scale(robust_scale)
        );
        for method in [Method::Forward, Method::Central] {
            let problem = numerical(method);
            let expected = Fit.jacobian(&start).unwrap();
            let (residual, jacobian) =
                problem.residual_and_jacobian(&start).unwrap();
            assert_eq!(residual, Fit.residual(&start).unwrap());
            assert_eq!(jacobian.shape(), ($rows, 2));
            assert_eq!(jacobian.as_slice(), expected.as_slice());
            unbounded_solvers!(numerical(method));
            bounded_solvers!(numerical(method));
        }

        $(
            solve!(Fit, LevenbergMarquardt::new().with_pivoted_qr());
            solve!(
                Fit,
                LevenbergMarquardt::<Param, Matrix, F, Rows, Gram>::new_with_gram()
                    .with_absolute_gradient_infinity_tolerance(1e-10)
                    .with_pivoted_qr()
            );
            for method in [Method::Forward, Method::Central] {
                let problem = $finite_diff(Fit)
                    .jacobian_method(method)
                    .with_step(0.125);
                let expected = Fit.jacobian(&start).unwrap();
                let mut jacobian = backend::OMatrix::zeros_generic(
                    backend::Dyn(1), backend::Const,
                );
                let mut residual = Fit.residual(&start).unwrap();
                problem.residual_and_jacobian_into(
                    &start, &mut residual, &mut jacobian,
                ).unwrap();
                assert_eq!(residual, Fit.residual(&start).unwrap());
                assert_eq!(jacobian.shape(), ($rows, 2));
                assert_eq!(jacobian.as_slice(), expected.as_slice());
                unbounded_solvers!($finite_diff(Fit).jacobian_method(method).with_step(0.125));
                bounded_solvers!(
                    $finite_diff(bounded(Fit)).jacobian_method(method).with_step(0.125)
                );
            }
        )?
    }};
}

#[cfg(feature = "nalgebra_all")]
macro_rules! nalgebra_checks {
    ($module:ident, $dependency:ident, $sparse:ident) => {
        mod $module {
            use $dependency as backend;

            impl<const N: usize> basin::CostFunction for FixedQuadratic<N> {
                type Param = backend::SVector<f64, N>;
                type Output = f64;
                type Error = std::convert::Infallible;

                fn cost(&self, x: &Self::Param) -> Result<f64, Self::Error> {
                    Ok(x.norm_squared())
                }
            }

            impl<const N: usize> basin::Gradient for FixedQuadratic<N> {
                type Gradient = backend::SVector<f64, N>;

                fn gradient(
                    &self,
                    x: &Self::Param,
                ) -> Result<Self::Gradient, Self::Error> {
                    Ok(x * 2.0)
                }
            }

            fn fixed_bfgs<const N: usize>() {
                type F = f64;

                let matrix = backend::SMatrix::<F, N, N>::identity();
                let solver =
                    basin::Bfgs::with_line_search(basin::Backtracking::new())
                        .with_initial_inverse_hessian(matrix);
                let result = basin::Executor::from_start(
                    FixedQuadratic::<N>,
                    solver,
                    backend::SVector::<F, N>::repeat(3.0),
                )
                .max_iter(20)
                .run_with_solver()
                .unwrap();
                let _: &backend::SMatrix<F, N, N> =
                    result.solver.inverse_hessian().unwrap();
                assert!(result.current_record().unwrap().cost.unwrap() < 1e-12);
            }

            struct FixedQuadratic<const N: usize>;

            #[test]
            fn fixed_bfgs_in_geometry_dimensions() {
                fixed_bfgs::<1>();
                fixed_bfgs::<2>();
                fixed_bfgs::<3>();
            }

            #[test]
            fn dynamic_nalgebra_kernels_infer_rhs() {
                use basin::{
                    AddDiagonalVectorInPlace, FactorizePivotedQr, LinearSolveSpd,
                };

                let mut matrix = backend::DMatrix::<f64>::identity(2, 2);
                let solution = matrix.solve_spd(&vec![1.0, 2.0].into()).unwrap();
                assert_eq!(solution.as_slice(), &[1.0, 2.0]);

                matrix.add_diagonal_vector_in_place(&vec![1.0, 2.0].into());
                assert_eq!(matrix[(0, 0)], 2.0);
                assert_eq!(matrix[(1, 1)], 3.0);

                assert!(matrix.factorize_pivoted_qr(&vec![1.0, 2.0].into()).is_ok());
            }

            #[test]
            fn fixed_finite_difference_hessians() {
                use basin::{CostFunction, Dogleg, Executor, FiniteDiff, Hessian, Jacobian,
                    Method, MoreSorensen, Residual, TrustRegion};
                use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

                struct Quadratic<const N: usize> {
                    calls: AtomicUsize,
                    fail: bool,
                }

                impl<const N: usize> CostFunction for Quadratic<N> {
                    type Param = backend::SVector<f64, N>;
                    type Output = f64;
                    type Error = &'static str;

                    fn cost(&self, x: &Self::Param) -> Result<f64, Self::Error> {
                        self.calls.fetch_add(1, Relaxed);
                        if self.fail && x[0] > 0.0 && x[1] > 0.0 {
                            return Err("mixed probe");
                        }
                        Ok(x.norm_squared() + x.iter().sum::<f64>().powi(2))
                    }
                }

                impl Residual for Quadratic<2> {
                    type Param = backend::SVector<f64, 2>;
                    type Output = backend::DVector<f64>;
                    type Error = &'static str;

                    fn residual(&self, x: &Self::Param) -> Result<Self::Output, Self::Error> {
                        Ok(backend::DVector::from_vec(vec![x[0], x[1], x[0] + x[1]]))
                    }
                }

                impl basin::NonlinearInequalityValues for Quadratic<2> {
                    type Param = backend::SVector<f64, 2>;
                    type Values = backend::DVector<f64>;
                    type Error = &'static str;

                    fn nonlinear_inequalities(&self, x: &Self::Param) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>> {
                        Ok(backend::DVector::from_vec(vec![x[0] + 2.0 * x[1]]))
                    }
                }

                type Matrix = backend::SMatrix<f64, 2, 2>;
                type DynamicRows = backend::OMatrix<f64, backend::Dyn, backend::Const<2>>;
                let problem = || Quadratic::<2> { calls: AtomicUsize::new(0), fail: false };
                let x = backend::SVector::<f64, 2>::new(1.0, -2.0);
                let expected = Matrix::new(4.0, 2.0, 2.0, 4.0);
                for (method, probes) in [(Method::Forward, 6), (Method::Central, 9)] {
                    let square = FiniteDiff::new(problem()).hessian_method(method).with_step(0.125);
                    let actual: Matrix = square.hessian(&x).unwrap();
                    assert_eq!(actual, expected);
                    assert_eq!(square.get_ref().calls.swap(0, Relaxed), probes);
                    let standalone: Matrix = match method {
                        Method::Forward => basin::forward_difference_hessian(square.get_ref(), &x, f64::EPSILON, Some(0.125)),
                        _ => basin::central_difference_hessian(square.get_ref(), &x, f64::EPSILON, Some(0.125)),
                    }.unwrap();
                    assert_eq!(standalone, expected);
                    assert_eq!(square.get_ref().calls.swap(0, Relaxed), probes);
                    let mut out = Matrix::repeat(f64::NAN);
                    square.hessian_into(&x, &mut out).unwrap();
                    assert_eq!(out, expected);
                    assert_eq!(square.get_ref().calls.swap(0, Relaxed), probes);
                    let (cost, mut grad, hessian) = square.cost_and_gradient_and_hessian(&x).unwrap();
                    assert_eq!(hessian, expected);
                    assert_eq!(square.get_ref().calls.swap(0, Relaxed), probes + 4);
                    out.fill(f64::NAN);
                    assert_eq!(square.cost_and_gradient_and_hessian_into(&x, &mut grad, &mut out).unwrap(), cost);
                    assert_eq!(out, expected);
                    assert_eq!(square.get_ref().calls.load(Relaxed), probes + 4);

                    let jac: DynamicRows = square.jacobian(&x).unwrap();
                    assert_eq!(jac.shape(), (3, 2));
                    let constrained = FiniteDiff::new(basin::Constrained::new(
                        problem(), basin::ConstraintSet::new().with_nonlinear_inequalities(1),
                    )).jacobian_method(method).with_step(0.125);
                    let constraint_jacobian: DynamicRows =
                        basin::ConstraintJacobian::constraint_jacobian(&constrained, &x).unwrap();
                    assert_eq!(constraint_jacobian.shape(), (1, 2));
                    assert_eq!(constraint_jacobian.as_slice(), &[1.0, 2.0]);

                    let explicit: DynamicRows = square.with_dense_hessian().hessian(&x).unwrap();
                    assert_eq!(explicit.as_slice(), expected.as_slice());
                    let failing = FiniteDiff::new(Quadratic { fail: true, ..problem() })
                        .hessian_method(method);
                    assert_eq!(failing.hessian_into(&backend::SVector::zeros(), &mut out), Err("mixed probe"));
                    assert_eq!(out, expected);

                    let empty = FiniteDiff::new(Quadratic::<0> { calls: AtomicUsize::new(0), fail: false })
                        .hessian_method(method);
                    let h: backend::SMatrix<f64, 0, 0> = empty.hessian(&backend::SVector::zeros()).unwrap();
                    assert_eq!(h.shape(), (0, 0));
                    assert_eq!(empty.get_ref().calls.load(Relaxed), 1);
                }

                macro_rules! solve {
                    ($strategy:expr) => {
                        let result = Executor::from_start(
                            FiniteDiff::new(problem()),
                            TrustRegion::with_subproblem($strategy),
                            x,
                        ).max_iter(30).run().unwrap();
                        assert!(result.current_record().unwrap().cost.unwrap() < 1e-12);
                    };
                }
                solve!(Dogleg);
                solve!(MoreSorensen::new());
            }

            #[test]
            fn fixed_rectangular_f32_fits() {
                fixed_rectangular_fits!(fixed, 3, f32);
            }

            #[test]
            fn fixed_rectangular_f64_fits() {
                fixed_rectangular_fits!(fixed, 3, f64, basin::FiniteDiff::new);
            }

            #[test]
            fn runtime_rectangular_fits() {
                fixed_rectangular_fits!(runtime, 3, f32);
                fixed_rectangular_fits!(runtime, 4, f32);
                fixed_rectangular_fits!(runtime, 3, f64, basin::FiniteDiff::new);
                fixed_rectangular_fits!(runtime, 4, f64, basin::FiniteDiff::new);
            }

            #[test]
            fn runtime_rectangular_kernels() {
                use basin::{
                    FactorizePivotedQr, GramMatrix, MatTransposeVec,
                    MatTransposeVecInto, MatVec, MatVecInto, QrSolveError,
                    RegularizedQrSolve,
                };
                type Matrix = backend::OMatrix<f64, backend::Dyn, backend::Const<2>>;
                let a = Matrix::from_row_slice_generic(
                    backend::Dyn(3), backend::Const, &[1., 0., 0., 2., 1., 1.],
                );
                let x = backend::SVector::<f64, 2>::new(2., -1.);
                let fixed = a.matvec(&x);
                let fixed_sum = |v: backend::SVector<f64, 3>| v.sum();
                assert_eq!(fixed_sum(fixed), 1.);
                let mut b = backend::DVector::repeat(3, f64::NAN);
                a.matvec_into(&x, b.as_mut_slice());
                assert_eq!(b.as_slice(), &[2., -2., 1.]);
                let mut transpose = x * f64::NAN;
                a.mat_transpose_vec_into(b.as_slice(), &mut transpose);
                assert_eq!(a.mat_transpose_vec(&b), transpose);
                let gram: backend::SMatrix<f64, 2, 2> = a.gram();
                assert_eq!(gram.as_slice(), &[2., 1., 1., 5.]);
                assert_eq!(transpose, gram.matvec(&x));
                assert!(std::panic::catch_unwind(|| a.matvec_into(&x, &mut [0.; 2])).is_err());
                assert!(std::panic::catch_unwind(|| a.mat_transpose_vec_into(&[0.; 2], &mut x.clone())).is_err());
                assert!(std::panic::catch_unwind(|| a.factorize_pivoted_qr(&backend::DVector::zeros(2))).is_err());
                b[0] = f64::NAN;
                assert!(matches!(a.factorize_pivoted_qr(&b), Err(QrSolveError::NonFinite)));

                let wide = Matrix::from_row_slice_generic(
                    backend::Dyn(1), backend::Const, &[1., 2.],
                );
                let qr = wide.factorize_pivoted_qr(&backend::DVector::from_element(1, 5.)).unwrap();
                let diagonal = backend::SVector::repeat(1.);
                assert_eq!(qr.solve_regularized(0., &diagonal, None), Err(QrSolveError::RankDeficient));
                let solved = qr.solve_regularized(1., &diagonal, None).unwrap();
                assert!((solved - backend::SVector::<f64, 2>::new(5. / 6., 10. / 6.)).norm() < 1e-12);
            }

            #[test]
            fn runtime_linear_constraint_products() {
                use basin::{Constrained, ConstraintSet, CostFunction, Gradient, LinearBlock, LogBarrier};
                use std::convert::Infallible;
                type Param = backend::SVector<f64, 2>;

                struct Zero;
                impl CostFunction for Zero {
                    type Param = Param;
                    type Output = f64;
                    type Error = Infallible;
                    fn cost(&self, _: &Param) -> Result<f64, Infallible> {
                        Ok(0.)
                    }
                }
                impl Gradient for Zero {
                    type Gradient = Param;
                    fn gradient(&self, _: &Param) -> Result<Param, Infallible> {
                        Ok(Param::zeros())
                    }
                }
                let a = backend::OMatrix::from_row_slice_generic(
                    backend::Dyn(2), backend::Const::<2>, &[1., 2., -1., 1.],
                );
                let rhs = backend::DVector::from_column_slice(&[4., 3.]);
                let problem = Constrained::new(
                    Zero,
                    ConstraintSet::new().with_linear_inequalities(LinearBlock::new(a, rhs)),
                );
                let barrier = LogBarrier::new(&problem, 2.);
                let x = Param::new(1., 0.);
                assert!((barrier.cost(&x).unwrap() + 2. * 12_f64.ln()).abs() < 1e-12);
                assert!((barrier.gradient(&x).unwrap() - Param::new(1. / 6., 11. / 6.)).norm() < 1e-12);
            }

            #[test]
            fn fixed_rectangular_kernels() {
                use basin::{
                    FactorizePivotedQr, GramMatrix, MatTransposeVec, MatVec,
                    RegularizedQrSolve,
                };
                let a = backend::SMatrix::<f32, 3, 2>::from_row_slice(&[
                    1.0, 0.0, 0.0, 2.0, 1.0, 1.0,
                ]);
                let x = backend::SVector::<f32, 2>::new(2.0, -1.0);
                let b = a.matvec(&x);
                assert_eq!(b.as_slice(), &[2.0, -2.0, 1.0]);
                assert_eq!(a.mat_transpose_vec(&b), a.gram().matvec(&x));
                let qr = a.factorize_pivoted_qr(&b).unwrap();
                let solved = qr
                    .solve_regularized(
                        0.0,
                        &backend::SVector::<f32, 2>::repeat(1.0),
                        None,
                    )
                    .unwrap();
                assert!((solved - x).norm() < 1e-5);
            }

            #[test]
            fn fixed_f32_dense_and_solvers() {
                dense_checks!(
                    backend::SVector<f32, 2>,
                    backend::SMatrix<f32, 2, 2>,
                    f32,
                    |x: &[f32]| backend::SVector::from_column_slice(x),
                    fixed
                );
            }

            #[test]
            fn fixed_f64_dense_and_solvers() {
                dense_checks!(
                    backend::SVector<f64, 2>,
                    backend::SMatrix<f64, 2, 2>,
                    f64,
                    |x: &[f64]| backend::SVector::from_column_slice(x),
                    fixed
                );
            }

            #[test]
            fn f32_dense_and_solvers() {
                dense_checks!(
                    backend::DVector<f32>,
                    backend::DMatrix<f32>,
                    f32,
                    |x: &[f32]| backend::DVector::from_column_slice(x)
                );
            }
            #[test]
            fn f64_dense_and_solvers() {
                dense_checks!(
                    backend::DVector<f64>,
                    backend::DMatrix<f64>,
                    f64,
                    |x: &[f64]| backend::DVector::from_column_slice(x)
                );
            }
            #[test]
            fn simplex() {
                simplex_check!(
                    |x: &[f64]| backend::DVector::from_column_slice(x)
                );
            }
            #[cfg(feature = "problems")]
            #[test]
            fn corpus() {
                corpus_checks!(
                    backend::DVector<f64>,
                    backend::DMatrix<f64>,
                    |x: &[f64]| backend::DVector::from_column_slice(x)
                );
            }
            #[test]
            fn f32_sparse() {
                sparse_checks!(
                    f32,
                    |x: &[f32]| backend::DVector::from_column_slice(x),
                    || {
                        let mut coo = $sparse::CooMatrix::<f32>::new(2, 2);
                        coo.push(0, 0, 4.0);
                        coo.push(0, 1, 1.0);
                        coo.push(1, 0, 1.0);
                        coo.push(1, 1, 3.0);
                        $sparse::CscMatrix::from(&coo)
                    }
                );
            }

            #[test]
            fn f64_sparse() {
                sparse_checks!(
                    f64,
                    |x: &[f64]| backend::DVector::from_column_slice(x),
                    || {
                        let mut coo = $sparse::CooMatrix::<f64>::new(2, 2);
                        coo.push(0, 0, 4.0);
                        coo.push(0, 1, 1.0);
                        coo.push(1, 0, 1.0);
                        coo.push(1, 1, 3.0);
                        $sparse::CscMatrix::from(&coo)
                    }
                );
            }
        }
    };
}

#[cfg(feature = "nalgebra_v0_32")]
nalgebra_checks!(nalgebra_0_32, nalgebra_0_32, nalgebra_sparse_0_9);
#[cfg(feature = "nalgebra_v0_33")]
nalgebra_checks!(nalgebra_0_33, nalgebra_0_33, nalgebra_sparse_0_10);
#[cfg(feature = "nalgebra_v0_34")]
nalgebra_checks!(nalgebra_0_34, nalgebra_0_34, nalgebra_sparse_0_11);
#[cfg(feature = "nalgebra_v0_35")]
nalgebra_checks!(nalgebra_0_35, nalgebra, nalgebra_sparse);

#[cfg(feature = "ndarray_all")]
macro_rules! ndarray_checks {
    ($module:ident, $dependency:ident, $blas_feature:literal) => {
        mod $module {
            use $dependency as backend;
            use backend::{Array1, Array2, ShapeBuilder, s};
            use basin::{LinearSolveError, LinearSolveSpd, Scalar, SymmetricEigen};

            #[test]
            fn trf_lapack_is_version_specific() {
                fn check<F: basin::Scalar>() {
                    use basin::MatrixIndex;

                    let kernel = backend::Array2::<F>::thin_svd_kernel();
                    assert_eq!(kernel.is_some(), cfg!(feature = $blas_feature));
                    if let Some(factor) = kernel {
                        assert!(factor(48, 7, &[F::one(); 48 * 7]).is_none());
                        assert!(factor(40, 8, &[F::one(); 40 * 8]).is_none());
                        assert!(factor(48, 8, &[F::one(); 48 * 8]).is_some());
                        assert!(factor(32, 16, &[F::one(); 32 * 16]).is_some());
                    }
                }

                check::<f32>();
                check::<f64>();
            }

            fn check_symmetric_eigen<F: Scalar>() {
                let n = 40;
                let one = F::one();
                let weight = F::from_f64(0.0625).unwrap();
                let tolerance = F::from_usize(n * 8).unwrap() * F::epsilon();
                // A = I + uuᵀ with uᵢ = ±1/4. It has one simple eigenvalue
                // 1 + n/16 and n-1 unit eigenvalues.
                let entry = |i, j| {
                    let update = if (i + j) % 2 == 0 { weight } else { -weight };
                    if i == j { one + update } else { update }
                };
                let lower = |(i, j)| if i >= j { entry(i, j) } else { F::nan() };
                let row_major = Array2::from_shape_fn((n, n), lower);
                let column_major = Array2::from_shape_fn((n, n).f(), lower);
                let strided = Array2::from_shape_fn((n * 2, n * 2), |(i, j)| {
                    lower((n - 1 - i / 2, j / 2))
                })
                .slice_move(s![..;-2, ..;2]);

                for matrix in [row_major, column_major, strided] {
                    let (basis, eigs) = matrix.try_eigh().unwrap();
                    let largest = one + F::from_usize(n).unwrap() * weight;
                    assert_eq!(
                        eigs.iter()
                            .filter(|&&value| (value - largest).abs() <= tolerance)
                            .count(),
                        1
                    );
                    assert_eq!(
                        eigs.iter()
                            .filter(|&&value| (value - one).abs() <= tolerance)
                            .count(),
                        n - 1
                    );
                    for i in 0..n {
                        for j in 0..n {
                            let reconstructed = (0..n)
                                .map(|k| basis[(i, k)] * eigs[k] * basis[(j, k)])
                                .sum::<F>();
                            assert!((reconstructed - entry(i, j)).abs() <= tolerance);
                            let dot = (0..n)
                                .map(|k| basis[(k, i)] * basis[(k, j)])
                                .sum::<F>();
                            let identity = if i == j { one } else { F::zero() };
                            assert!((dot - identity).abs() <= tolerance);
                        }
                    }
                }
            }

            #[test]
            fn symmetric_eigen_uses_lower_triangle_across_layouts() {
                check_symmetric_eigen::<f32>();
                check_symmetric_eigen::<f64>();
            }

            fn check_cholesky_layouts<F: Scalar>() {
                for n in [2, 64] {
                    let diagonal = F::from_u8(4).unwrap();
                    let target = |i| F::from_usize(i % 5).unwrap();
                    let entry = |i, j| {
                        if i < j {
                            F::nan()
                        } else if i == j {
                            diagonal
                        } else if i == j + 1 {
                            F::one()
                        } else {
                            F::zero()
                        }
                    };
                    let row = Array2::from_shape_fn((n, n), |(i, j)| entry(i, j));
                    let col = Array2::from_shape_fn((n, n).f(), |(i, j)| entry(i, j));
                    let strided = Array2::from_shape_fn((2 * n, 2 * n), |(i, j)| {
                        entry(n - 1 - i / 2, j / 2)
                    })
                    .slice_move(s![..;-2, ..;2]);
                    let rhs = Array1::from_shape_fn(2 * n, |i| {
                        let i = i / 2;
                        let mut value = diagonal * target(i);
                        if i > 0 {
                            value = value + target(i - 1);
                        }
                        if i + 1 < n {
                            value = value + target(i + 1);
                        }
                        value
                    })
                    .slice_move(s![..;2]);
                    let tolerance = F::from_u8(64).unwrap() * F::epsilon();
                    for matrix in [row, col, strided] {
                        let x = matrix.solve_spd(&rhs).unwrap();
                        for (i, &actual) in x.iter().enumerate() {
                            assert!((actual - target(i)).abs() <= tolerance);
                        }
                    }
                }
            }

            #[test]
            fn cholesky_solves_use_only_the_lower_triangle_in_all_layouts() {
                check_cholesky_layouts::<f32>();
                check_cholesky_layouts::<f64>();
            }

            fn check_cholesky_pivots<F: Scalar>() {
                let n = 64;
                let mut a = Array2::<F>::eye(n);
                let rhs = Array1::ones(n);
                for pivot in [F::zero(), -F::one()] {
                    a[(n - 1, n - 1)] = pivot;
                    assert_eq!(
                        a.solve_spd(&rhs),
                        Err(LinearSolveError::NotPositiveDefinite)
                    );
                }
                a[(n - 1, n - 1)] = F::nan();
                assert!(a.solve_spd(&rhs).unwrap()[n - 1].is_nan());

                let empty = Array2::<F>::zeros((0, 0));
                assert!(empty.solve_spd(&Array1::zeros(0)).unwrap().is_empty());
            }

            #[test]
            fn cholesky_solves_preserve_pivot_and_empty_behavior() {
                check_cholesky_pivots::<f32>();
                check_cholesky_pivots::<f64>();
            }

            #[test]
            fn f32_dense_and_solvers() {
                dense_checks!(
                    backend::Array1<f32>,
                    backend::Array2<f32>,
                    f32,
                    |x: &[f32]| backend::Array1::from_vec(x.to_vec())
                );
            }
            #[test]
            fn f64_dense_and_solvers() {
                dense_checks!(
                    backend::Array1<f64>,
                    backend::Array2<f64>,
                    f64,
                    |x: &[f64]| backend::Array1::from_vec(x.to_vec())
                );
            }
            #[test]
            fn simplex() {
                simplex_check!(|x: &[f64]| backend::Array1::from_vec(
                    x.to_vec()
                ));
            }
            #[cfg(feature = "problems")]
            #[test]
            fn corpus() {
                corpus_checks!(
                    backend::Array1<f64>,
                    backend::Array2<f64>,
                    |x: &[f64]| backend::Array1::from_vec(x.to_vec())
                );
            }
        }
    };
}

#[cfg(feature = "ndarray_v0_15")]
ndarray_checks!(ndarray_0_15, ndarray_0_15, "ndarray_v0_15-blas");
#[cfg(feature = "ndarray_v0_16")]
ndarray_checks!(ndarray_0_16, ndarray_0_16, "ndarray_v0_16-blas");
#[cfg(feature = "ndarray_v0_17")]
ndarray_checks!(ndarray_0_17, ndarray, "ndarray_v0_17-blas");

#[cfg(feature = "faer_all")]
macro_rules! faer_checks {
    ($module:ident, $dependency:ident) => {
        mod $module {
            use $dependency as backend;
            #[test]
            fn f32_dense_and_solvers() {
                dense_checks!(
                    backend::Col<f32>,
                    backend::Mat<f32>,
                    f32,
                    |x: &[f32]| backend::Col::from_fn(x.len(), |i| x[i])
                );
            }
            #[test]
            fn f64_dense_and_solvers() {
                dense_checks!(
                    backend::Col<f64>,
                    backend::Mat<f64>,
                    f64,
                    |x: &[f64]| backend::Col::from_fn(x.len(), |i| x[i])
                );
            }
            #[test]
            fn simplex() {
                simplex_check!(|x: &[f64]| backend::Col::from_fn(
                    x.len(),
                    |i| x[i]
                ));
            }
            #[cfg(feature = "problems")]
            #[test]
            fn corpus() {
                corpus_checks!(
                    backend::Col<f64>,
                    backend::Mat<f64>,
                    |x: &[f64]| { backend::Col::from_fn(x.len(), |i| x[i]) }
                );
            }
            #[test]
            fn f32_sparse() {
                sparse_checks!(
                    f32,
                    |x: &[f32]| backend::Col::from_fn(x.len(), |i| x[i]),
                    || {
                        use backend::sparse::{SparseColMat, Triplet};
                        SparseColMat::<usize, f32>::try_new_from_triplets(
                            2,
                            2,
                            &[
                                Triplet::new(0, 0, 4.0),
                                Triplet::new(0, 1, 1.0),
                                Triplet::new(1, 0, 1.0),
                                Triplet::new(1, 1, 3.0),
                            ],
                        )
                        .unwrap()
                    }
                );
            }

            #[test]
            fn f64_sparse() {
                sparse_checks!(
                    f64,
                    |x: &[f64]| backend::Col::from_fn(x.len(), |i| x[i]),
                    || {
                        use backend::sparse::{SparseColMat, Triplet};
                        SparseColMat::<usize, f64>::try_new_from_triplets(
                            2,
                            2,
                            &[
                                Triplet::new(0, 0, 4.0),
                                Triplet::new(0, 1, 1.0),
                                Triplet::new(1, 0, 1.0),
                                Triplet::new(1, 1, 3.0),
                            ],
                        )
                        .unwrap()
                    }
                );
            }
        }
    };
}

#[cfg(feature = "faer_v0_22")]
faer_checks!(faer_0_22, faer_0_22);
#[cfg(feature = "faer_v0_23")]
faer_checks!(faer_0_23, faer_0_23);
#[cfg(feature = "faer_v0_24")]
faer_checks!(faer_0_24, faer);
