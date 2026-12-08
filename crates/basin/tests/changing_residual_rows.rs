use basin::solver::trust_region::diagnostics::Phase;
use basin::{
    BoundedLevenbergMarquardt, BoxBounds, Constrained, ConstraintDescription,
    ConstraintSet, ConstraintSolveError, Constraints, CountsMirror,
    DenseMatrix, DenseMatrixFromFn, Dogleg, Executor, FactorizePivotedQr,
    FirstOrderState, GaussNewton, GaussNewtonModel, HuberLoss, InitialState,
    Jacobian, LevenbergMarquardt, LevenbergMarquardtQr, NumericalFailure,
    PointState, Residual, RobustLeastSquares, Scalar, Solver, State,
    Termination, TerminationCode, TerminationStage, TrustRegion,
    TrustRegionReflective, VectorIndex,
};
use std::convert::Infallible;
use std::fmt::Debug;

#[path = "support/backend_aliases.rs"]
mod backend_aliases;

fn num<F: Scalar>(value: f64) -> F {
    F::from_f64(value).unwrap()
}

struct SwitchingFit<V, F> {
    make: fn(&[F]) -> V,
    sides: &'static [f64],
    padded: bool,
    lower: V,
    upper: V,
}

impl<V, F: Scalar> SwitchingFit<V, F> {
    fn new(make: fn(&[F]) -> V, sides: &'static [f64], padded: bool) -> Self {
        Self {
            make,
            sides,
            padded,
            lower: make(&[num(-3.0)]),
            upper: make(&[num(3.0)]),
        }
    }

    fn rows(&self, x: F) -> impl Iterator<Item = (F, F)> + '_ {
        let error = x - num(0.75);
        std::iter::once((error, F::one())).chain(self.sides.iter().filter_map(
            move |&side| {
                let sign = num::<F>(side);
                let gate = (sign * x).max(F::zero());
                let square = gate * gate;
                (self.padded || gate > F::zero()).then_some((
                    square * error,
                    square + num::<F>(2.0) * sign * gate * error,
                ))
            },
        ))
    }
}

impl<V, F> Constraints for SwitchingFit<V, F> {
    type Set = ConstraintSet<BoxBounds<V>>;

    fn constraints(
        &self,
    ) -> <Self::Set as ConstraintDescription>::Borrowed<'_> {
        ConstraintSet::new()
            .with_bounds(BoxBounds::new(Some(&self.lower), Some(&self.upper)))
    }
}

impl<V: VectorIndex<F>, F: Scalar> Residual for SwitchingFit<V, F> {
    type Param = V;
    type Output = V;
    type Error = Infallible;

    fn residual(&self, x: &V) -> Result<V, Infallible> {
        let values = self
            .rows(x.get_scalar(0))
            .map(|(r, _)| r)
            .collect::<Vec<_>>();
        Ok((self.make)(&values))
    }
}

impl<V, F> Jacobian for SwitchingFit<V, F>
where
    V: VectorIndex<F> + DenseMatrixFromFn<F>,
    F: Scalar,
{
    type Jacobian = V::Matrix;

    fn jacobian(&self, x: &V) -> Result<Self::Jacobian, Infallible> {
        let rows = self.rows(x.get_scalar(0)).collect::<Vec<_>>();
        Ok(V::dense_from_fn(rows.len(), 1, |i, _| rows[i].1))
    }
}

#[track_caller]
fn assert_fit<P, So, S, V, F>(problem: P, solver: So, start: V)
where
    So: Solver<P, S> + InitialState<V, State = S>,
    So::Error: Debug,
    S: State<Param = V, Float = F> + CountsMirror,
    V: VectorIndex<F>,
    F: Scalar,
{
    let result = Executor::from_start(problem, solver, start)
        .max_iter(100)
        .run()
        .unwrap();
    assert_eq!(
        result.report.code(),
        TerminationCode::SolverConverged,
        "{:?}",
        result.report
    );
    let tolerance: F = if F::epsilon() > num(1e-10) {
        num(2e-6)
    } else {
        num(2e-8)
    };
    let x = result.param().get_scalar(0);
    assert!((x - num(0.75)).abs() < tolerance, "x = {x:?}");
    assert!(
        result.current_record().unwrap().cost.unwrap() < tolerance * tolerance
    );
}

fn check_row_count_changes<V, M, F>(make: fn(&[F]) -> V)
where
    F: Scalar,
    V: Clone + DenseMatrixFromFn<F, Matrix = M> + VectorIndex<F>,
    M: FactorizePivotedQr<V, F>,
    GaussNewton<V, M, F>:
        Solver<SwitchingFit<V, F>, PointState<V, F>, Error = Infallible>,
    LevenbergMarquardt<V, M, F>:
        Solver<SwitchingFit<V, F>, PointState<V, F>, Error = Infallible>,
    LevenbergMarquardtQr<V, M, F>:
        Solver<SwitchingFit<V, F>, PointState<V, F>, Error = Infallible>,
    BoundedLevenbergMarquardt<V, M, F>: Solver<
            SwitchingFit<V, F>,
            PointState<V, F>,
            Error = ConstraintSolveError<Infallible>,
        >,
    TrustRegion<Dogleg, F, GaussNewtonModel<V, M>>:
        Solver<SwitchingFit<V, F>, FirstOrderState<V, F>, Error = Infallible>,
    TrustRegionReflective<F, V, M>: Solver<
            SwitchingFit<V, F>,
            PointState<V, F>,
            Error = ConstraintSolveError<Infallible>,
        > + Solver<
            RobustLeastSquares<SwitchingFit<V, F>, HuberLoss, F>,
            PointState<V, F>,
            Error = ConstraintSolveError<Infallible>,
        >,
{
    // Both starts are negative and the unique solution is positive. Each run
    // must pass through a change in row count, in one direction or the other.
    for sides in [&[1.0][..], &[-1.0][..]] {
        let fit = || SwitchingFit::new(make, sides, false);
        let start = || make(&[num(-0.5)]);
        assert_fit(fit(), GaussNewton::default(), start());
        assert_fit(fit(), LevenbergMarquardt::default(), start());
        assert_fit(fit(), LevenbergMarquardtQr::new(), start());
        assert_fit(fit(), BoundedLevenbergMarquardt::default(), start());
        assert_fit(fit(), TrustRegion::least_squares_with(Dogleg), start());

        for padded in [false, true] {
            let fit = || SwitchingFit::new(make, sides, padded);
            assert_fit(fit(), TrustRegionReflective::<F>::new(), start());
            assert_fit(
                RobustLeastSquares::new(fit(), HuberLoss),
                TrustRegionReflective::<F>::new(),
                start(),
            );
        }
    }
}

#[test]
fn vec_row_count_changes() {
    check_row_count_changes(<[f64]>::to_vec);
    check_row_count_changes(<[f32]>::to_vec);
}

#[cfg(feature = "nalgebra_all")]
#[test]
fn nalgebra_row_count_changes() {
    use backend_aliases::nalgebra::DVector;
    check_row_count_changes(DVector::<f64>::from_column_slice);
    check_row_count_changes(DVector::<f32>::from_column_slice);
}

#[cfg(feature = "ndarray_all")]
#[test]
fn ndarray_row_count_changes() {
    use backend_aliases::ndarray::Array1;
    check_row_count_changes(|x: &[f64]| Array1::from_vec(x.to_vec()));
    check_row_count_changes(|x: &[f32]| Array1::from_vec(x.to_vec()));
}

#[cfg(feature = "faer_all")]
#[test]
fn faer_row_count_changes() {
    use backend_aliases::faer::Col;
    check_row_count_changes(|x: &[f64]| Col::from_fn(x.len(), |i| x[i]));
    check_row_count_changes(|x: &[f32]| Col::from_fn(x.len(), |i| x[i]));
}

#[test]
fn dogleg_cost_reduction_when_equal_length_rows_swap() {
    let cost = |x: f64| 0.5 * (x - 0.75).powi(2) * (1.0 + x.powi(4));
    let start = -0.5;
    for padded in [false, true] {
        // The negative-side term vanishes and the positive-side term takes
        // its place. The compact vector has two rows at both endpoints.
        let fit = SwitchingFit::new(<[f64]>::to_vec, &[-1.0, 1.0], padded);
        let solver = TrustRegion::least_squares_with(Dogleg)
            .with_radius(1.0)
            .with_trial_diagnostics(true);
        let result = Executor::from_start(&fit, solver, vec![start])
            .max_iter(1)
            .run_with_solver()
            .unwrap();

        let x = result.param()[0];
        assert!(x > 0.0, "x = {x}");
        let len = if padded { 3 } else { 2 };
        assert_eq!(fit.residual(&vec![start]).unwrap().len(), len);
        assert_eq!(fit.residual(result.param()).unwrap().len(), len);
        let trial = &result.solver.trial_observations()[0];
        assert_eq!(trial.phase, Phase::Accepted);
        assert!(
            (result.current_record().unwrap().cost.unwrap() - cost(x)).abs()
                < 1e-14
        );
        let reduction =
            trial.ratio.unwrap() * trial.predicted_reduction.unwrap();
        assert!((reduction - (cost(start) - cost(x))).abs() < 1e-14);
    }
}

struct RowCallbacks {
    residual: fn(f64) -> Vec<f64>,
    jacobian: fn(f64) -> DenseMatrix,
}

impl RowCallbacks {
    fn bounded(self) -> Constrained<Self, ConstraintSet<BoxBounds<Vec<f64>>>> {
        Constrained::new(
            self,
            ConstraintSet::new().with_bounds(BoxBounds::new(
                Some(vec![f64::NEG_INFINITY]),
                Some(vec![f64::INFINITY]),
            )),
        )
    }
}

impl Residual for RowCallbacks {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Error = Infallible;

    fn residual(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok((self.residual)(x[0]))
    }
}

impl Jacobian for RowCallbacks {
    type Jacobian = DenseMatrix;

    fn jacobian(&self, x: &Vec<f64>) -> Result<DenseMatrix, Infallible> {
        Ok((self.jacobian)(x[0]))
    }
}

#[test]
fn reflective_trf_accepts_empty_residuals() {
    for (start, jacobians) in [(0.25, 2), (1.25, 1)] {
        let fit = RowCallbacks {
            residual: |x| {
                if x.abs() < 1.0 {
                    vec![(1.0 - x * x).powi(2)]
                } else {
                    vec![]
                }
            },
            jacobian: |x| {
                if x.abs() < 1.0 {
                    DenseMatrix::from_row_slice(
                        1,
                        1,
                        &[-4.0 * x * (1.0 - x * x)],
                    )
                } else {
                    DenseMatrix::from_row_slice(0, 1, &[])
                }
            },
        };
        let result = Executor::from_start(
            fit.bounded(),
            TrustRegionReflective::new().with_initial_radius(1.0),
            vec![start],
        )
        .max_iter(10)
        .run()
        .unwrap();
        assert_eq!(result.report.code(), TerminationCode::SolverConverged);
        assert!(result.param()[0] >= 1.0);
        assert_eq!(result.current_record().unwrap().cost, Some(0.0));
        assert_eq!(result.counts.jacobian_evals, jacobians);
    }
}

#[test]
fn reflective_trf_reports_mismatched_jacobian_rows() {
    for (start, stage) in [
        (0.5, TerminationStage::Initialization { resumable: false }),
        (-0.5, TerminationStage::Step { completed: false }),
    ] {
        let fit = RowCallbacks {
            residual: |x| {
                if x > 0.0 {
                    vec![x - 1.0, 0.0]
                } else {
                    vec![x - 1.0]
                }
            },
            jacobian: |_| DenseMatrix::from_row_slice(1, 1, &[1.0]),
        };
        // The shape check must happen before the robust model scales rows.
        let fit =
            RobustLeastSquares::new(fit.bounded(), HuberLoss).with_scale(2.0);
        let result = Executor::from_start(
            fit,
            TrustRegionReflective::new().with_initial_radius(2.0),
            vec![start],
        )
        .max_iter(10)
        .require_evaluated_state()
        .run()
        .unwrap();
        assert_eq!(result.report.stage, stage);
        assert_eq!(result.param(), &[start]);
        assert_eq!(result.iter(), 0);
        assert_eq!(
            result.current_record().unwrap().cost,
            Some(0.5 * (start - 1.0).powi(2))
        );
        let Termination::Failed(NumericalFailure::Solver { message, .. }) =
            result.report.termination
        else {
            panic!("expected a Jacobian shape failure");
        };
        assert!(message.contains("expected a 2 × 1 Jacobian"), "{message}");
        assert!(message.contains("got 1 × 1"), "{message}");
    }
}

#[test]
fn reflective_trf_rejects_nonfinite_new_rows() {
    let fit = RowCallbacks {
        residual: |x| {
            let residual = x.exp() - 2.0;
            if x > 1.0 {
                vec![residual, f64::NAN]
            } else {
                vec![residual]
            }
        },
        jacobian: |x| {
            assert!(x <= 1.0);
            DenseMatrix::from_row_slice(1, 1, &[x.exp()])
        },
    };
    let result = Executor::from_start(
        fit.bounded(),
        TrustRegionReflective::new().with_initial_radius(10.0),
        vec![-1.0],
    )
    .max_iter(100)
    .run()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
    assert!((result.param()[0] - 2.0_f64.ln()).abs() < 1e-8);
    assert!(result.counts.residual_evals > result.counts.jacobian_evals);
    assert_eq!(result.counts.jacobian_evals, result.iter() + 1);
}
