//! Limited-memory models belong to the solver, including during exact continuation.

use basin::{
    CostFunction, Executor, FirstOrderState, Gradient, Lbfgs, Lbfgsb,
    LineSearch, LineSearchContext, LineSearchResult, State, TerminationCode,
};
use std::convert::Infallible;

struct Quadratic {
    lower: Vec<f64>,
    upper: Vec<f64>,
}
impl Quadratic {
    fn new(n: usize) -> Self {
        Self {
            lower: vec![-5.0; n],
            upper: vec![5.0; n],
        }
    }
}

impl basin::Constraints for Quadratic {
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
impl CostFunction for Quadratic {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(x.iter()
            .enumerate()
            .map(|(i, x)| (i + 1) as f64 * x * x)
            .sum())
    }
}
impl Gradient for Quadratic {
    type Gradient = Vec<f64>;
    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok(x.iter()
            .enumerate()
            .map(|(i, x)| 2.0 * (i + 1) as f64 * x)
            .collect())
    }
}

macro_rules! lifecycle {
    ($name:ident, $solver:expr, $prepare:expr) => {
        #[test]
        fn $name() {
            let make = || {
                Executor::new(
                    ($prepare)(Quadratic::new(2)),
                    $solver,
                    FirstOrderState::new(vec![3.0, 2.0]),
                )
                .require_evaluated_state()
            };
            let complete = make().max_iter(5).run_with_solver().unwrap();
            for split in [0, 1, 3] {
                let initial = make().max_iter(split).run_with_solver().unwrap();
                assert!(initial.solver.history_len() <= 2);
                assert_eq!(initial.state.counts(), &initial.counts);
                let continued = Executor::resume_from_checkpoint(
                    ($prepare)(Quadratic::new(2)),
                    initial.into_checkpoint().unwrap(),
                )
                .require_evaluated_state()
                .max_iter(5)
                .run_with_solver()
                .unwrap();
                assert_eq!(continued.state, complete.state);
                assert_eq!(continued.counts, complete.counts);
                assert_eq!(
                    continued.solver.history_len(),
                    complete.solver.history_len()
                );
            }
            let mut state = complete.state;
            state
                .replace(vec![3.0, 2.0, 1.0], 20.0, vec![6.0, 8.0, 6.0])
                .unwrap();
            let fresh = Executor::new(
                ($prepare)(Quadratic::new(3)),
                complete.solver,
                state,
            )
            .require_evaluated_state()
            .max_iter(0)
            .run_with_solver()
            .unwrap();
            assert_eq!(fresh.state.iter(), 0);
            assert_eq!(fresh.state.selected_record().unwrap().iter, 0);
            assert_eq!(fresh.counts.cost_evals, 1);
            assert_eq!(fresh.counts.gradient_evals, 1);
            assert_eq!(fresh.solver.history_len(), 0);
            assert_eq!(fresh.solver.history_capacity(), 2);
            let continued = Executor::resume_from_checkpoint(
                ($prepare)(Quadratic::new(3)),
                fresh.into_checkpoint().unwrap(),
            )
            .max_iter(3)
            .run_with_solver()
            .unwrap();
            let rebuilt = Executor::from_start(
                ($prepare)(Quadratic::new(3)),
                $solver,
                vec![3.0, 2.0, 1.0],
            )
            .max_iter(3)
            .run_with_solver()
            .unwrap();
            assert_eq!(continued.state, rebuilt.state);
            assert_eq!(continued.counts, rebuilt.counts);
        }
    };
}

lifecycle!(
    bounded_history_and_exact_continuation,
    Lbfgsb::new().with_m_capacity(2),
    |p| p
);
lifecycle!(
    unbounded_history_and_exact_continuation,
    Lbfgs::new().with_m_capacity(2),
    basin::SamplingDomain::new
);

// Deliberately not Clone: exact continuation retains components by ownership.
struct StatefulSearch {
    calls: u64,
}

impl<P: CostFunction<Param = Vec<f64>, Output = f64, Error = Infallible>>
    basin::LineSearch<P, Vec<f64>> for StatefulSearch
{
    type Error = Infallible;

    fn reset(&mut self) {
        self.calls = 0;
    }

    fn search(
        &mut self,
        context: &mut basin::LineSearchContext<'_, P, Vec<f64>>,
    ) -> Result<basin::LineSearchResult<Vec<f64>>, Infallible> {
        self.calls += 1;
        let step = 0.1 / self.calls as f64;
        Ok(basin::LineSearchResult::Step(
            context
                .bounds()
                .map_or(step, |bounds| step.min(bounds.max())),
        ))
    }
}

lifecycle!(
    bounded_search_resets_fresh_history_and_retains_exact_history,
    Lbfgsb::with_line_search(StatefulSearch { calls: 99 }).with_m_capacity(2),
    |p| p
);
lifecycle!(
    unbounded_search_resets_fresh_history_and_retains_exact_history,
    Lbfgs::with_line_search(StatefulSearch { calls: 99 }).with_m_capacity(2),
    basin::SamplingDomain::new
);

struct RoundedStep {
    evaluate: bool,
}

impl LineSearch<Quadratic, Vec<f64>> for RoundedStep {
    type Error = Infallible;

    fn search(
        &mut self,
        context: &mut LineSearchContext<'_, Quadratic, Vec<f64>>,
    ) -> Result<LineSearchResult<Vec<f64>>, Infallible> {
        let step = f64::EPSILON / 64.0;
        if self.evaluate {
            let mut trial = context.trial(step).unwrap();
            let (cost, gradient) = trial.cost_and_gradient()?;
            Ok(trial.accept(cost, Some(gradient)))
        } else {
            Ok(LineSearchResult::Step(step))
        }
    }
}

#[test]
fn unbounded_lbfgs_stops_when_a_positive_step_rounds_to_the_current_point() {
    for evaluate in [false, true] {
        let result = Executor::from_start(
            Quadratic::new(2),
            Lbfgs::with_line_search(RoundedStep { evaluate }),
            vec![3.0, 2.0],
        )
        .max_iter(5)
        .require_evaluated_state()
        .run_with_solver()
        .unwrap();

        assert_eq!(result.report.code(), TerminationCode::NumericalNoProgress);
        assert_eq!(result.state.iter(), 0);
        assert_eq!(result.solver.history_len(), 0);
        let (param, cost, gradient) = result.state.current().unwrap();
        assert_eq!(param, &[3.0, 2.0]);
        assert_eq!(cost, 17.0);
        assert_eq!(gradient, &[6.0, 8.0]);
        assert_eq!(result.counts.cost_evals, 2);
        assert_eq!(result.counts.gradient_evals, 2);
    }
}

#[cfg(feature = "serde")]
fn round_trip<T: serde::Serialize + serde::de::DeserializeOwned>(
    value: &T,
) -> T {
    postcard::from_bytes(&postcard::to_allocvec(value).unwrap()).unwrap()
}

#[cfg(feature = "serde")]
#[test]
fn serialized_checkpoints_preserve_models_after_rollover() {
    macro_rules! check {
        ($solver:expr, $prepare:expr) => {{
            let make = || {
                Executor::from_start(
                    ($prepare)(Quadratic::new(8)),
                    $solver,
                    vec![3.0; 8],
                )
            };
            let expected = make().max_iter(7).run_with_solver().unwrap();
            let first = make().max_iter(4).run_with_solver().unwrap();
            assert_eq!(first.solver.history_len(), 2);
            let checkpoint = round_trip(&first.into_checkpoint().unwrap());
            let resumed = Executor::resume_from_checkpoint(
                ($prepare)(Quadratic::new(8)),
                checkpoint,
            )
            .require_evaluated_state()
            .max_iter(7)
            .run_with_solver()
            .unwrap();
            assert_eq!(resumed.state, expected.state);
            assert_eq!(resumed.counts, expected.counts);
            assert_eq!(
                postcard::to_allocvec(&resumed.solver).unwrap(),
                postcard::to_allocvec(&expected.solver).unwrap()
            );
        }};
    }
    check!(Lbfgsb::new().with_m_capacity(2), |p| p);
    check!(Lbfgs::new().with_m_capacity(2), basin::SamplingDomain::new);
}

#[test]
fn custom_contiguous_backend_needs_no_matrix_capabilities() {
    use basin::solver::lbfgs::{AsFloatSlice, AsFloatSliceMut};
    use basin::{Dot, ScaledAdd, VectorLen};

    #[derive(Clone)]
    struct Vector(Vec<f64>);
    impl AsFloatSlice for Vector {
        fn as_float_slice(&self) -> &[f64] {
            &self.0
        }
    }
    impl AsFloatSliceMut for Vector {
        fn as_float_slice_mut(&mut self) -> &mut [f64] {
            &mut self.0
        }
    }
    impl VectorLen for Vector {
        fn vec_len(&self) -> usize {
            self.0.len()
        }
    }
    impl Dot for Vector {
        fn dot(&self, other: &Self) -> f64 {
            self.0.dot(&other.0)
        }
    }
    impl ScaledAdd for Vector {
        fn scaled_add(&mut self, scale: f64, other: &Self) {
            self.0.scaled_add(scale, &other.0);
        }
    }
    struct Sphere {
        lower: Vector,
        upper: Vector,
    }

    impl basin::Constraints for Sphere {
        type Set = basin::ConstraintSet<basin::BoxBounds<Vector>>;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new().with_bounds(basin::BoxBounds::new(
                Some(&self.lower),
                Some(&self.upper),
            ))
        }
    }
    impl CostFunction for Sphere {
        type Param = Vector;
        type Output = f64;
        type Error = Infallible;
        fn cost(&self, x: &Vector) -> Result<f64, Infallible> {
            Ok(x.dot(x))
        }
    }
    impl Gradient for Sphere {
        type Gradient = Vector;
        fn gradient(&self, x: &Vector) -> Result<Vector, Infallible> {
            Ok(Vector(x.0.iter().map(|x| 2.0 * x).collect()))
        }
    }

    let problem = || Sphere {
        lower: Vector(vec![-5.0; 2]),
        upper: Vector(vec![5.0; 2]),
    };
    let bounded =
        Executor::from_start(problem(), Lbfgsb::new(), Vector(vec![3.0, 2.0]))
            .require_evaluated_state()
            .max_iter(10)
            .run()
            .unwrap();
    assert!(bounded.current_record().unwrap().cost.unwrap() < 1e-12);
    let unbounded = Executor::from_start(
        basin::SamplingDomain::new(problem()),
        Lbfgs::new(),
        Vector(vec![3.0, 2.0]),
    )
    .require_evaluated_state()
    .max_iter(10)
    .run()
    .unwrap();
    assert!(unbounded.current_record().unwrap().cost.unwrap() < 1e-12);
}
