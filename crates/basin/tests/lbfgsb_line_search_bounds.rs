use std::{cell::RefCell, convert::Infallible, rc::Rc};

use basin::{
    Backtracking, Constant, CostFunction, Executor, FirstOrderState, Gradient,
    GradientState, HagerZhang, Lbfgsb, LineSearch, LineSearchBounds,
    LineSearchContext, LineSearchResult, MoreThuente, Problem, State,
    TerminationCode, Wolfe,
};

#[derive(Clone)]
struct Quadratic {
    center: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    scale: f64,
    probes: Rc<RefCell<Vec<Vec<f64>>>>,
}

impl Quadratic {
    fn new(center: Vec<f64>) -> Self {
        let n = center.len();
        Self {
            center,
            lower: vec![0.0; n],
            upper: vec![1.0; n],
            scale: 1.0,
            probes: Rc::default(),
        }
    }

    fn assert_feasible(&self, x: &[f64]) {
        for (i, &xi) in x.iter().enumerate() {
            assert!(
                xi.is_finite() && self.lower[i] <= xi && xi <= self.upper[i],
                "infeasible evaluation: x[{i}] = {xi}, bounds = [{}, {}]",
                self.lower[i],
                self.upper[i],
            );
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
        self.assert_feasible(x);
        self.probes.borrow_mut().push(x.clone());
        Ok(self.scale
            * x.iter()
                .zip(&self.center)
                .map(|(xi, ci)| (xi - ci).powi(2))
                .sum::<f64>())
    }
}

impl Gradient for Quadratic {
    type Gradient = Vec<f64>;

    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        self.assert_feasible(x);
        Ok(x.iter()
            .zip(&self.center)
            .map(|(xi, ci)| 2.0 * self.scale * (xi - ci))
            .collect())
    }
}

#[test]
fn distant_optima_keep_every_evaluation_and_cached_value_feasible() {
    for center in [
        vec![5.0; 2],
        vec![8.0; 2],
        vec![50.0; 2],
        vec![-50.0; 2],
        vec![-50.0, 50.0],
    ] {
        for scale in [1.0, 0.001] {
            let expected: Vec<_> =
                center.iter().map(|&c: &f64| c.clamp(0.0, 1.0)).collect();
            let mut problem = Quadratic::new(center.clone());
            problem.scale = scale;
            let result = Executor::new(
                problem.clone(),
                Lbfgsb::default(),
                FirstOrderState::new(vec![0.5; 2]),
            )
            .require_evaluated_state()
            .max_iter(100)
            .run()
            .unwrap();
            assert_eq!(
                result.report.code(),
                TerminationCode::ProjectedGradientTolerance
            );
            assert_eq!(result.param(), &expected);
            assert_eq!(result.selected_record().unwrap().param, &expected);
            assert_eq!(
                result.current_record().unwrap().cost.unwrap(),
                problem.cost(result.param()).unwrap()
            );
            assert_eq!(
                result.state.selected_record().unwrap().cost.unwrap(),
                problem
                    .cost(result.selected_record().unwrap().param)
                    .unwrap()
            );
            assert_eq!(
                result.state.gradient().unwrap(),
                &problem.gradient(result.param()).unwrap()
            );
        }
    }
}

#[test]
fn one_sided_bounds_use_the_normalized_initial_step() {
    let mut problem = Quadratic::new(vec![50.0; 2]);
    problem.lower.fill(f64::NEG_INFINITY);
    problem.upper.fill(100.0);
    let probes = problem.probes.clone();
    Executor::new(
        problem,
        Lbfgsb::default(),
        FirstOrderState::new(vec![0.0; 2]),
    )
    .max_iter(1)
    .run()
    .unwrap();
    let probes = probes.borrow();
    let norm = probes[1].iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(
        (norm - 1.0).abs() < 1e-14,
        "initial displacement norm = {norm}"
    );
}

#[test]
fn rounded_endpoints_are_feasible_before_evaluation() {
    for sign in [-1.0, 1.0] {
        let mut problem = Quadratic::new(vec![sign * 50.0]);
        let bound = sign * 7.963295525789484;
        if sign < 0.0 {
            problem.lower[0] = bound;
            problem.upper[0] = 10.0;
        } else {
            problem.lower[0] = -10.0;
            problem.upper[0] = bound;
        }
        let result = Executor::new(
            problem.clone(),
            Lbfgsb::default(),
            FirstOrderState::new(vec![-sign * 9.269342184833151]),
        )
        .require_evaluated_state()
        .max_iter(100)
        .run()
        .unwrap();
        assert_eq!(
            result.report.code(),
            TerminationCode::ProjectedGradientTolerance
        );
        assert!((result.param()[0] - bound).abs() < 1e-12);
        assert_eq!(
            result.current_record().unwrap().cost.unwrap(),
            problem.cost(result.param()).unwrap()
        );
        assert_eq!(
            result.state.gradient().unwrap(),
            &problem.gradient(result.param()).unwrap()
        );
    }
}

#[test]
fn one_sided_and_fixed_bounds_keep_evaluations_feasible() {
    for (center, lower, upper, expected) in [
        (-50.0, 0.0, f64::INFINITY, 0.0),
        (50.0, f64::NEG_INFINITY, 1.0, 1.0),
        (50.0, 0.25, 0.25, 0.25),
    ] {
        let mut problem = Quadratic::new(vec![center; 2]);
        problem.lower.fill(lower);
        problem.upper.fill(upper);
        let result = Executor::new(
            problem,
            Lbfgsb::default(),
            FirstOrderState::new(vec![0.5; 2]),
        )
        .require_evaluated_state()
        .max_iter(100)
        .run()
        .unwrap();
        assert_eq!(
            result.report.code(),
            TerminationCode::ProjectedGradientTolerance
        );
        assert_eq!(result.param(), &[expected; 2]);
        assert_eq!(result.selected_record().unwrap().param, result.param());
    }
}

fn check_builtin<S: LineSearch<Quadratic, Vec<f64>, Error = Infallible>>(
    search: S,
) {
    let problem = Quadratic::new(vec![-50.0, 50.0]);
    let result = Executor::new(
        problem.clone(),
        Lbfgsb::with_line_search(search),
        FirstOrderState::new(vec![0.5; 2]),
    )
    .require_evaluated_state()
    .max_iter(100)
    .run()
    .unwrap();
    assert_eq!(
        result.report.code(),
        TerminationCode::ProjectedGradientTolerance
    );
    assert_eq!(result.param(), &[0.0, 1.0]);
    assert_eq!(result.selected_record().unwrap().param, result.param());
    assert_eq!(
        result.current_record().unwrap().cost.unwrap(),
        problem.cost(result.param()).unwrap()
    );
    assert_eq!(
        result.state.gradient().unwrap(),
        &problem.gradient(result.param()).unwrap()
    );
}

#[test]
fn all_builtin_searches_respect_the_box() {
    check_builtin(MoreThuente::new().alpha_init(100.0));
    check_builtin(Backtracking::new().alpha_init(100.0));
    check_builtin(Wolfe::new().alpha_init(100.0));
    check_builtin(HagerZhang::new().alpha_init(100.0));
    check_builtin(Constant::new(100.0));
}

struct OutOfRangeSearch;

impl LineSearch<Quadratic, Vec<f64>> for OutOfRangeSearch {
    type Error = Infallible;

    fn search(
        &mut self,
        context: &mut LineSearchContext<'_, Quadratic, Vec<f64>>,
    ) -> Result<LineSearchResult<Vec<f64>>, Infallible> {
        let max = context.bounds().unwrap().max();
        for step in [max * 2.0, -0.1, f64::NAN, f64::INFINITY] {
            assert!(context.trial(step).is_none());
        }
        Ok(LineSearchResult::Failed)
    }
}

#[test]
fn out_of_range_trials_never_reach_callbacks_or_change_state() {
    let problem = Quadratic::new(vec![50.0; 2]);
    let result = Executor::new(
        problem,
        Lbfgsb::with_line_search(OutOfRangeSearch),
        FirstOrderState::new(vec![0.5; 2]),
    )
    .require_evaluated_state()
    .max_iter(100)
    .run()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::SolverFailed);
    assert_eq!(result.param(), &[0.5; 2]);
    assert_eq!(result.selected_record().unwrap().param, result.param());
    assert_eq!(result.cost_evals(), 1);
    assert_eq!(result.state.gradient_evals(), 1);
}

struct InvalidSearch(LineSearchResult<Vec<f64>, f64>);

impl LineSearch<Quadratic, Vec<f64>> for InvalidSearch {
    type Error = Infallible;

    fn search(
        &mut self,
        _: &mut LineSearchContext<'_, Quadratic, Vec<f64>>,
    ) -> Result<LineSearchResult<Vec<f64>>, Infallible> {
        Ok(self.0.clone())
    }
}

#[test]
fn invalid_selected_steps_and_cached_points_leave_a_feasible_best() {
    let mut results: Vec<_> = [0.0, -1.0, 2.0, f64::NAN, f64::INFINITY]
        .into_iter()
        .map(LineSearchResult::Step)
        .collect();
    results.push(LineSearchResult::with_evaluation(
        1.0,
        vec![2.0; 2],
        -1.0,
        vec![0.0; 2],
    ));
    for nonfinite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        results.push(LineSearchResult::with_evaluation(
            1.0,
            vec![0.75; 2],
            nonfinite,
            vec![-1.0; 2],
        ));
        results.push(LineSearchResult::with_evaluation(
            1.0,
            vec![0.75; 2],
            1.0,
            vec![nonfinite; 2],
        ));
    }
    for search_result in results {
        let problem = Quadratic::new(vec![50.0; 2]);
        let result = Executor::new(
            problem.clone(),
            Lbfgsb::with_line_search(InvalidSearch(search_result)),
            FirstOrderState::new(vec![0.5; 2]),
        )
        .require_evaluated_state()
        .max_iter(100)
        .run()
        .unwrap();
        assert_eq!(result.report.code(), TerminationCode::SolverFailed);
        assert_eq!(result.param(), &[0.5; 2]);
        assert_eq!(result.selected_record().unwrap().param, result.param());
        assert_eq!(result.cost_evals(), 1);
        assert_eq!(result.state.gradient_evals(), 1);
        assert_eq!(
            result.current_record().unwrap().cost.unwrap(),
            problem.cost(result.param()).unwrap()
        );
        assert_eq!(
            result.state.gradient().unwrap(),
            &problem.gradient(result.param()).unwrap()
        );
    }
}

#[test]
fn per_call_bounds_do_not_change_more_thuente_configuration() {
    let mut problem = Problem::new(Quadratic::new(vec![50.0]));
    let param = vec![0.5];
    let (cost, gradient) = problem.cost_and_gradient(&param).unwrap();
    let mut search = MoreThuente::new().alpha_init(3.0).stpmax(4.0);
    let result = search
        .search(
            &mut LineSearchContext::new(
                &mut problem,
                &param,
                cost,
                &gradient,
                &vec![2.0],
            )
            .with_bounds(LineSearchBounds::new(0.1, 0.25)),
        )
        .unwrap();
    assert_eq!(result.step(), Some(0.25));
    assert!(
        matches!(result, LineSearchResult::Accepted { param, .. } if param == [1.0])
    );
    assert_eq!(problem.inner().probes.borrow()[1], &[0.7]);
    assert_eq!(search.alpha_init, 3.0);
    assert_eq!(search.stpmax, 4.0);
}

struct CappedMoreThuente;

impl LineSearch<Quadratic, Vec<f64>> for CappedMoreThuente {
    type Error = Infallible;

    fn search(
        &mut self,
        context: &mut LineSearchContext<'_, Quadratic, Vec<f64>>,
    ) -> Result<LineSearchResult<Vec<f64>>, Infallible> {
        let bounds = LineSearchBounds::new(0.5, 0.5);
        context.with_restricted_bounds(bounds, |context| {
            MoreThuente::new().search(context)
        })
    }
}

#[test]
fn capped_more_thuente_retains_the_evaluation_through_lbfgsb() {
    let problem = Quadratic::new(vec![50.0]);
    let probes = problem.probes.clone();
    let result = Executor::new(
        problem,
        Lbfgsb::with_line_search(CappedMoreThuente),
        FirstOrderState::new(vec![0.5]),
    )
    .require_evaluated_state()
    .max_iter(1)
    .run()
    .unwrap();
    assert_eq!(result.report.code(), TerminationCode::MaxIter);
    assert_eq!(result.param(), &[0.75]);
    assert_eq!(
        result.current_record().unwrap().cost,
        Some(49.25_f64.powi(2))
    );
    assert_eq!(result.state.gradient().unwrap(), &[-98.5]);
    assert_eq!(*probes.borrow(), [vec![0.5], vec![0.75]]);
    assert_eq!(result.cost_evals(), 2);
    assert_eq!(result.state.gradient_evals(), 2);
}

macro_rules! backend_regression {
    ($name:ident, $float:ty, $vector:ty, $make:expr) => {
        mod $name {
            use super::*;
            type Float = $float;
            type Vector = $vector;

            struct BoundedQuadratic {
                lower: Vector,
                upper: Vector,
            }

            impl basin::Constraints for BoundedQuadratic {
                type Set = basin::ConstraintSet<basin::BoxBounds<Vector>>;
                fn constraints(
                    &self,
                ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_>
                {
                    basin::ConstraintSet::new().with_bounds(
                        basin::BoxBounds::new(
                            Some(&self.lower),
                            Some(&self.upper),
                        ),
                    )
                }
            }
            impl CostFunction for BoundedQuadratic {
                type Param = Vector;
                type Output = Float;
                type Error = Infallible;

                fn cost(&self, x: &Vector) -> Result<Float, Infallible> {
                    for i in 0..2 {
                        assert!(0.0 <= x[i] && x[i] <= 1.0);
                    }
                    Ok((x[0] + 50.0).powi(2) + (x[1] - 50.0).powi(2))
                }
            }

            impl Gradient for BoundedQuadratic {
                type Gradient = Vector;
                fn gradient(&self, x: &Vector) -> Result<Vector, Infallible> {
                    for i in 0..2 {
                        assert!(0.0 <= x[i] && x[i] <= 1.0);
                    }
                    Ok(($make)(vec![2.0 * (x[0] + 50.0), 2.0 * (x[1] - 50.0)]))
                }
            }

            #[test]
            fn lower_and_upper_active_bounds() {
                let problem = BoundedQuadratic {
                    lower: ($make)(vec![0.0; 2]),
                    upper: ($make)(vec![1.0; 2]),
                };
                let solver =
                    basin::Lbfgsb::<_, Float>::with_line_search(MoreThuente::<
                        Float,
                    >::new(
                    ));
                let result = Executor::new(
                    problem,
                    solver,
                    FirstOrderState::new(($make)(vec![0.5; 2])),
                )
                .require_evaluated_state()
                .max_iter(100)
                .run()
                .unwrap();
                assert_eq!(
                    result.report.code(),
                    TerminationCode::ProjectedGradientTolerance
                );
                assert_eq!(result.param()[0], 0.0);
                assert_eq!(result.param()[1], 1.0);
                assert_eq!(
                    result.selected_record().unwrap().param,
                    result.param()
                );
                assert_eq!(
                    result.current_record().unwrap().cost.unwrap(),
                    50.0 * 50.0 + 49.0 * 49.0
                );
                assert_eq!(result.state.gradient().unwrap()[0], 100.0);
                assert_eq!(result.state.gradient().unwrap()[1], -98.0);
            }
        }
    };
}

backend_regression!(vec_f32, f32, Vec<f32>, |v| v);

#[cfg(feature = "nalgebra_all")]
backend_regression!(
    nalgebra_f64,
    f64,
    crate::backend_aliases::nalgebra::DVector<f64>,
    crate::backend_aliases::nalgebra::DVector::from_vec
);
#[cfg(feature = "ndarray_all")]
backend_regression!(
    ndarray_f64,
    f64,
    crate::backend_aliases::ndarray::Array1<f64>,
    crate::backend_aliases::ndarray::Array1::from_vec
);
#[cfg(feature = "faer_all")]
backend_regression!(
    faer_f64,
    f64,
    crate::backend_aliases::faer::Col<f64>,
    |v: Vec<f64>| crate::backend_aliases::faer::Col::from_fn(v.len(), |i| v[i])
);

#[path = "support/backend_aliases.rs"]
mod backend_aliases;

#[derive(Clone, Copy)]
enum CustomSearch {
    StepOnly,
    CostOnly,
    Retained,
    Failed,
}

impl LineSearch<Quadratic, Vec<f64>> for CustomSearch {
    type Error = Infallible;

    fn search(
        &mut self,
        context: &mut LineSearchContext<'_, Quadratic, Vec<f64>>,
    ) -> Result<LineSearchResult<Vec<f64>>, Self::Error> {
        let step = context.bounds().unwrap().initial();
        let mut trial =
            context.trial(step).expect("the initial step is feasible");
        let cost = trial.cost()?;
        Ok(match self {
            Self::StepOnly => LineSearchResult::Step(step),
            Self::CostOnly => trial.accept(cost, None),
            Self::Retained => {
                let gradient = trial.gradient()?;
                trial.accept(cost, Some(gradient))
            }
            Self::Failed => LineSearchResult::Failed,
        })
    }
}

#[test]
fn custom_bounded_searches_publish_matching_records_and_counts() {
    for (
        search,
        expected_probes,
        param,
        cost,
        gradient,
        gradient_evals,
        iter,
        code,
    ) in [
        (
            CustomSearch::StepOnly,
            vec![vec![0.5], vec![1.0], vec![1.0]],
            1.0,
            2401.0,
            -98.0,
            2,
            1,
            TerminationCode::MaxIter,
        ),
        (
            CustomSearch::CostOnly,
            vec![vec![0.5], vec![1.0]],
            1.0,
            2401.0,
            -98.0,
            2,
            1,
            TerminationCode::MaxIter,
        ),
        (
            CustomSearch::Retained,
            vec![vec![0.5], vec![1.0]],
            1.0,
            2401.0,
            -98.0,
            2,
            1,
            TerminationCode::MaxIter,
        ),
        (
            CustomSearch::Failed,
            vec![vec![0.5], vec![1.0]],
            0.5,
            2450.25,
            -99.0,
            1,
            0,
            TerminationCode::SolverFailed,
        ),
    ] {
        let problem = Quadratic::new(vec![50.0]);
        let probes = problem.probes.clone();
        let result = Executor::new(
            problem,
            Lbfgsb::with_line_search(search),
            FirstOrderState::new(vec![0.5]),
        )
        .max_iter(1)
        .run()
        .unwrap();
        assert_eq!(*probes.borrow(), expected_probes);
        assert_eq!(result.cost_evals(), expected_probes.len() as u64);
        assert_eq!(result.state.gradient_evals(), gradient_evals);
        assert_eq!(result.iter(), iter);
        assert_eq!(result.report.code(), code);
        assert_eq!(
            result.state.current(),
            Some((&vec![param], cost, &vec![gradient]))
        );
        assert_eq!(result.selected_record().unwrap().param, &[param]);
        assert_eq!(result.state.selected_record().unwrap().cost.unwrap(), cost);
    }
}
