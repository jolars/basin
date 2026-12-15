use basin::solver::least_squares_diagnostics::LeastSquaresDiagnostics;
use basin::{
    BoundedLevenbergMarquardt, BoxBounds, Checkpoint, ConstraintDescription,
    ConstraintSet, Constraints, DenseMatrix, EvaluationKind, Executor,
    GaussNewton, Jacobian, LevenbergMarquardt, LevenbergMarquardtQr,
    PointState, Residual, Scalar, Solver, StepOutcome, TrustRegionReflective,
    VectorIndex,
};
use std::{cell::RefCell, convert::Infallible, fmt::Debug, rc::Rc};

#[cfg(all(
    feature = "serde",
    any(feature = "nalgebra_all", feature = "ndarray_all")
))]
#[path = "support/backend_aliases.rs"]
mod backend_aliases;

type Evaluations<F> = Rc<RefCell<Vec<(EvaluationKind, F)>>>;

struct QuadraticFit<F, V, M> {
    vector: fn(F) -> V,
    matrix: fn(F) -> M,
    lower: V,
    upper: V,
    evaluations: Evaluations<F>,
    nonfinite: bool,
}

impl<F: Scalar, V, M> QuadraticFit<F, V, M> {
    fn new(vector: fn(F) -> V, matrix: fn(F) -> M) -> Self {
        Self {
            vector,
            matrix,
            lower: vector(F::zero()),
            upper: vector(F::from_f64(10.0).unwrap()),
            evaluations: Evaluations::default(),
            nonfinite: false,
        }
    }
}

impl<F, V, M> Constraints for QuadraticFit<F, V, M> {
    type Set = ConstraintSet<BoxBounds<V>>;

    fn constraints(
        &self,
    ) -> <Self::Set as ConstraintDescription>::Borrowed<'_> {
        ConstraintSet::new()
            .with_bounds(BoxBounds::new(Some(&self.lower), Some(&self.upper)))
    }
}

impl<F: Scalar, V: VectorIndex<F>, M> Residual for QuadraticFit<F, V, M> {
    type Param = V;
    type Output = V;
    type Error = Infallible;

    fn residual(&self, x: &V) -> Result<V, Infallible> {
        let x = x.get_scalar(0);
        self.evaluations
            .borrow_mut()
            .push((EvaluationKind::Residual, x));
        let value = if self.nonfinite {
            F::nan()
        } else {
            x * x - F::one()
        };
        Ok((self.vector)(value))
    }
}

impl<F: Scalar, V: VectorIndex<F>, M> Jacobian for QuadraticFit<F, V, M> {
    type Jacobian = M;

    fn jacobian(&self, x: &V) -> Result<M, Infallible> {
        let x = x.get_scalar(0);
        self.evaluations
            .borrow_mut()
            .push((EvaluationKind::Jacobian, x));
        Ok((self.matrix)(x + x))
    }
}

fn vec_fit<F: Scalar>() -> QuadraticFit<F, Vec<F>, DenseMatrix<F>> {
    QuadraticFit::new(|x| vec![x], |j| DenseMatrix::from_row_slice(1, 1, &[j]))
}

fn check_clone<S>(solver: S)
where
    S: Solver<QuadraticFit<f64, Vec<f64>, DenseMatrix>, PointState<Vec<f64>>>
        + Clone
        + LeastSquaresDiagnostics,
    S::Error: Debug,
{
    let mut original =
        Executor::new(vec_fit(), solver, PointState::new(vec![0.1]))
            .into_stepper()
            .unwrap();
    assert_eq!(original.step().unwrap(), StepOutcome::Continue);
    let observations = original.solver().least_squares_observations();
    let sequence = observations.last().unwrap().sequence;
    let copy = original.solver().clone();
    assert_eq!(
        copy.least_squares_observations().last().unwrap().sequence,
        sequence
    );

    let checkpoint = Checkpoint::from_parts(
        copy,
        original.state().clone(),
        *original.counts(),
    );
    let mut resumed = Executor::resume_from_checkpoint(vec_fit(), checkpoint)
        .into_stepper()
        .unwrap();
    assert_eq!(original.step().unwrap(), resumed.step().unwrap());
    assert_eq!(original.state(), resumed.state());
    assert_eq!(original.counts(), resumed.counts());
    let expected = original
        .solver()
        .least_squares_observations()
        .last()
        .unwrap();
    let actual = resumed
        .solver()
        .least_squares_observations()
        .last()
        .unwrap();
    assert!(actual.sequence > sequence);
    assert_eq!(actual.sequence, expected.sequence);
}

#[test]
fn clones_retain_the_live_solver_and_trial_diagnostics() {
    check_clone(GaussNewton::new().with_trial_diagnostics(true));
    check_clone(BoundedLevenbergMarquardt::new().with_trial_diagnostics(true));
    check_clone(LevenbergMarquardt::new().with_trial_diagnostics(true));
    check_clone(LevenbergMarquardtQr::new().with_trial_diagnostics(true));
    check_clone(TrustRegionReflective::new().with_trial_diagnostics(true));
}

#[cfg(feature = "serde")]
mod serialized {
    use super::*;
    use basin::{
        LmDamping, NativeConvergenceDiagnostics, NativeConvergenceTest,
        RobustLeastSquares, SoftL1Loss, State, TerminationCode,
    };
    use serde::{Serialize, de::DeserializeOwned};

    fn encode<T: Serialize>(value: &T) -> Vec<u8> {
        postcard::to_allocvec(value).unwrap()
    }

    // The test callbacks log semantic evaluations regardless of buffer reuse.
    fn check_round_trips<P, V, F, S>(
        problem: impl Fn(Evaluations<F>) -> P,
        solver: S,
        start: V,
        expected_code: TerminationCode,
    ) -> bool
    where
        V: Clone + Serialize + DeserializeOwned,
        F: Scalar + Serialize + DeserializeOwned,
        S: Solver<P, PointState<V, F>> + Clone + Serialize + DeserializeOwned,
        S::Error: Debug,
    {
        let original_log = Evaluations::default();
        let resumed_log = Evaluations::default();
        let mut original = Executor::new(
            problem(original_log.clone()),
            solver.clone(),
            PointState::new(start.clone()),
        )
        .max_iter(100)
        .into_stepper()
        .unwrap();
        let mut resumed = Executor::new(
            problem(resumed_log.clone()),
            solver,
            PointState::new(start),
        )
        .into_stepper()
        .unwrap();
        let mut accepted = false;
        let mut rejected = false;

        loop {
            let expected = Checkpoint::from_parts(
                original.solver(),
                original.state(),
                *original.counts(),
            );
            let encoded = encode(&resumed.into_checkpoint().unwrap());
            assert_eq!(
                encoded,
                encode(&expected),
                "iteration {}",
                original.iter()
            );
            assert_eq!(
                encode(&original_log.take()),
                encode(&resumed_log.take())
            );
            if let Some(report) = original.finished() {
                assert_eq!(report.code(), expected_code, "{report:?}");
                if expected_code == TerminationCode::SolverConverged {
                    assert!(accepted, "the fit must take an accepted step");
                }
                return rejected;
            }

            let restored: Checkpoint<S, PointState<V, F>> =
                postcard::from_bytes(&encoded).unwrap();
            assert_eq!(encode(&restored), encoded);
            resumed = Executor::resume_from_checkpoint(
                problem(resumed_log.clone()),
                restored,
            )
            .max_iter(100)
            .into_stepper()
            .unwrap();

            let before = encode(original.state().param());
            let iteration = original.iter();
            match (original.step().unwrap(), resumed.step().unwrap()) {
                (StepOutcome::Continue, StepOutcome::Continue) => (),
                (
                    StepOutcome::Stopped(expected),
                    StepOutcome::Stopped(actual),
                ) => assert_eq!(encode(&expected), encode(&actual)),
                (expected, actual) => {
                    panic!("expected {expected:?}, got {actual:?}")
                }
            }
            if original.iter() > iteration {
                let moved = encode(original.state().param()) != before;
                accepted |= moved;
                rejected |= !moved;
            }
        }
    }

    fn check_vec<F: Scalar + Serialize + DeserializeOwned>() {
        let problem = |evaluations| QuadraticFit {
            evaluations,
            ..vec_fit::<F>()
        };
        let start = || vec![F::from_f64(0.1).unwrap()];
        let converged = TerminationCode::SolverConverged;
        check_round_trips(problem, GaussNewton::default(), start(), converged);
        assert!(check_round_trips(
            problem,
            BoundedLevenbergMarquardt::default()
                .with_absolute_cost_change_tolerance(F::zero()),
            start(),
            converged,
        ));
        for damping in [LmDamping::TrustRegion, LmDamping::Nielsen] {
            assert!(check_round_trips(
                problem,
                LevenbergMarquardt::default()
                    .with_damping(damping)
                    .with_absolute_cost_change_tolerance(F::zero()),
                start(),
                converged,
            ));
            assert!(check_round_trips(
                problem,
                LevenbergMarquardtQr::default()
                    .with_damping(damping)
                    .with_absolute_cost_change_tolerance(F::zero()),
                start(),
                converged,
            ));
        }
        check_round_trips(
            problem,
            TrustRegionReflective::default()
                .with_initial_radius(F::from_f64(10.0).unwrap()),
            start(),
            converged,
        );
    }

    #[test]
    fn every_boundary_matches_an_uninterrupted_run() {
        check_vec::<f32>();
        check_vec::<f64>();
    }

    #[test]
    fn robust_model_and_initial_failure_survive_round_trips() {
        let robust = |evaluations| {
            RobustLeastSquares::new(
                QuadraticFit {
                    evaluations,
                    ..vec_fit()
                },
                SoftL1Loss,
            )
        };
        check_round_trips(
            robust,
            GaussNewton::new(),
            vec![0.6],
            TerminationCode::SolverConverged,
        );
        check_round_trips(
            robust,
            BoundedLevenbergMarquardt::new(),
            vec![0.6],
            TerminationCode::SolverConverged,
        );
        check_round_trips(
            |evaluations| {
                RobustLeastSquares::new(
                    QuadraticFit {
                        evaluations,
                        nonfinite: true,
                        ..vec_fit()
                    },
                    SoftL1Loss,
                )
            },
            BoundedLevenbergMarquardt::new(),
            vec![0.6],
            TerminationCode::SolverFailed,
        );
    }

    #[test]
    fn native_convergence_survives_without_trial_diagnostics() {
        let result = Executor::from_start(
            vec_fit(),
            LevenbergMarquardtQr::new().with_trial_diagnostics(true),
            vec![1.0],
        )
        .run_with_solver()
        .unwrap();
        assert!(!result.solver.least_squares_observations().is_empty());
        let checkpoint = result.into_checkpoint().unwrap();
        let restored: Checkpoint<
            LevenbergMarquardtQr<Vec<f64>, DenseMatrix>,
            PointState<Vec<f64>>,
        > = postcard::from_bytes(&encode(&checkpoint)).unwrap();
        assert_eq!(
            restored.solver().native_convergence_tests(),
            &[NativeConvergenceTest::AbsoluteGradient],
        );
        assert!(restored.solver().least_squares_observations().is_empty());
    }

    #[test]
    fn array_qr_checkpoints_keep_the_factorization() {
        check_round_trips(
            |evaluations| QuadraticFit {
                evaluations,
                ..QuadraticFit::new(|x| [x], |j| [[j]])
            },
            LevenbergMarquardtQr::new(),
            [0.1],
            TerminationCode::SolverConverged,
        );
    }

    #[test]
    fn array_qr_decode_checks_the_fixed_column_count() {
        use basin::FactorizePivotedQr;
        type TwoColumns = <[[f64; 2]; 1] as FactorizePivotedQr<
            [f64; 2],
            f64,
            [f64; 1],
        >>::Factorization;
        let factor = [[1.0_f64]].factorize_pivoted_qr(&[1.0]).unwrap();
        assert!(postcard::from_bytes::<TwoColumns>(&encode(&factor)).is_err());
    }

    #[cfg(feature = "nalgebra_all")]
    #[test]
    fn nalgebra_fixed_qr_checkpoints_keep_the_factorization() {
        use backend_aliases::nalgebra::{SMatrix, SVector};
        check_round_trips(
            |evaluations| QuadraticFit {
                evaluations,
                ..QuadraticFit::new(
                    SVector::<f64, 1>::new,
                    SMatrix::<f64, 1, 1>::new,
                )
            },
            LevenbergMarquardtQr::new(),
            SVector::<f64, 1>::new(0.1),
            TerminationCode::SolverConverged,
        );
    }

    #[cfg(feature = "nalgebra_all")]
    #[test]
    fn nalgebra_qr_decode_checks_the_fixed_column_count() {
        use backend_aliases::nalgebra::{SMatrix, SVector};
        use basin::FactorizePivotedQr;
        type TwoColumns = <SMatrix<f64, 1, 2> as FactorizePivotedQr<
            SVector<f64, 2>,
            f64,
            SVector<f64, 1>,
        >>::Factorization;
        let factor = SMatrix::<f64, 1, 1>::new(1.0)
            .factorize_pivoted_qr(&SVector::<f64, 1>::new(1.0))
            .unwrap();
        assert!(postcard::from_bytes::<TwoColumns>(&encode(&factor)).is_err());
    }

    #[cfg(feature = "ndarray_all")]
    #[test]
    fn ndarray_checkpoints_keep_the_jacobian() {
        use backend_aliases::ndarray::{arr1, arr2};
        assert!(check_round_trips(
            |evaluations| QuadraticFit {
                evaluations,
                ..QuadraticFit::new(|x| arr1(&[x]), |j| arr2(&[[j]]))
            },
            BoundedLevenbergMarquardt::new(),
            arr1(&[0.1]),
            TerminationCode::SolverConverged,
        ));
    }

    #[cfg(feature = "ndarray_all")]
    mod ndarray_layout {
        use super::*;
        use backend_aliases::ndarray::{Array1, Array2, ShapeBuilder, arr1};

        struct Fit {
            lower: Array1<f64>,
            upper: Array1<f64>,
        }

        impl Fit {
            fn new() -> Self {
                Self {
                    lower: arr1(&[f64::NEG_INFINITY; 2]),
                    upper: arr1(&[f64::INFINITY; 2]),
                }
            }
        }

        impl Constraints for Fit {
            type Set = ConstraintSet<BoxBounds<Array1<f64>>>;

            fn constraints(
                &self,
            ) -> <Self::Set as ConstraintDescription>::Borrowed<'_>
            {
                ConstraintSet::new().with_bounds(BoxBounds::new(
                    Some(&self.lower),
                    Some(&self.upper),
                ))
            }
        }

        // A sequential reduction loses row 1 between the large values.
        // A contiguous dot can cancel rows 0 and 4 before adding row 1.
        fn entry((row, col): (usize, usize)) -> f64 {
            match (row, col) {
                (0, 0) => 1e16,
                (1, 0) | (5, 1) => 1.0,
                (4, 0) => -1e16,
                _ => 0.0,
            }
        }

        impl Residual for Fit {
            type Param = Array1<f64>;
            type Output = Array1<f64>;
            type Error = Infallible;

            fn residual(
                &self,
                x: &Self::Param,
            ) -> Result<Self::Output, Infallible> {
                Ok(Array1::from_shape_fn(64, |row| {
                    let offset = if row < 5 { 1.0 } else { 0.0 };
                    offset + entry((row, 0)) * x[0] + entry((row, 1)) * x[1]
                }))
            }
        }

        impl Jacobian for Fit {
            type Jacobian = Array2<f64>;

            fn jacobian(
                &self,
                _: &Self::Param,
            ) -> Result<Self::Jacobian, Infallible> {
                Ok(Array2::from_shape_fn((64, 2).f(), entry))
            }

            fn jacobian_into(
                &self,
                _: &Self::Param,
                out: &mut Self::Jacobian,
            ) -> Result<(), Infallible> {
                *out = Array2::from_shape_fn((64, 2), entry);
                Ok(())
            }
        }

        macro_rules! check_layout {
            ($start:expr, $solver:expr) => {{
                let make = || {
                    Executor::from_start(
                        Fit::new(),
                        $solver,
                        arr1(&[0.0, $start]),
                    )
                    .into_stepper()
                    .unwrap()
                };
                let mut reference = make();
                let mut resumed = make();
                for _ in 0..2 {
                    let bytes = encode(&resumed.into_checkpoint().unwrap());
                    let restored = postcard::from_bytes(&bytes).unwrap();
                    resumed =
                        Executor::resume_from_checkpoint(Fit::new(), restored)
                            .into_stepper()
                            .unwrap();
                    let outcome = reference.step().unwrap();
                    assert_eq!(outcome, resumed.step().unwrap());
                    assert_eq!(
                        encode(reference.state()),
                        encode(resumed.state())
                    );
                    assert_eq!(
                        encode(reference.solver()),
                        encode(resumed.solver())
                    );
                    assert_eq!(reference.counts(), resumed.counts());
                    if matches!(outcome, StepOutcome::Stopped(_)) {
                        break;
                    }
                }
                *reference.counts()
            }};
        }

        #[test]
        fn checkpoint_continuation_does_not_depend_on_cached_jacobian_layout() {
            let _ = check_layout!(
                0.0,
                GaussNewton::new()
                    .with_absolute_gradient_infinity_tolerance(0.0)
            );
            let _ = check_layout!(
                0.0,
                BoundedLevenbergMarquardt::new()
                    .with_absolute_scaled_gradient_tolerance(0.0)
            );
        }

        #[test]
        fn checkpoint_continuation_does_not_depend_on_refreshed_jacobian_layout()
         {
            assert_eq!(
                check_layout!(
                    1.0,
                    LevenbergMarquardt::new()
                        .with_absolute_gradient_infinity_tolerance(0.0)
                )
                .jacobian_evals,
                2
            );
            assert_eq!(
                check_layout!(
                    1.0,
                    LevenbergMarquardtQr::new()
                        .with_absolute_gradient_infinity_tolerance(0.0)
                )
                .jacobian_evals,
                2
            );
        }
    }
}
