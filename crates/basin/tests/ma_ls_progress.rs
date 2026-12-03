//! Shared outer progress and solver-owned persistent local-search chains.
use basin::{
    CostFunction, CountsMirror, EvalCounts, Executor, MaLsChSw,
    PopulationProgress, State,
};
use std::convert::Infallible;
struct Sphere {
    lo: Vec<f64>,
    hi: Vec<f64>,
}
impl Sphere {
    fn new(n: usize) -> Self {
        Self {
            lo: vec![-5.0; n],
            hi: vec![5.0; n],
        }
    }
}

impl basin::Constraints for Sphere {
    type Set = basin::ConstraintSet<basin::BoxBounds<Vec<f64>>>;
    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        basin::ConstraintSet::new()
            .with_bounds(basin::BoxBounds::new(Some(&self.lo), Some(&self.hi)))
    }
}
impl CostFunction for Sphere {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        assert_eq!(x.len(), self.lo.len());
        Ok(x.iter().map(|v| v * v).sum())
    }
}

#[test]
fn fresh_run_resets_outer_iteration_and_chain_history() {
    let prior = Executor::new(
        basin::SamplingDomain::new(Sphere::new(2)),
        MaLsChSw::new(71)
            .with_pop_size(4)
            .with_ls_intensity(8)
            .with_nfrec(2),
        PopulationProgress::empty(),
    )
    .max_iter(4)
    .run_with_solver()
    .unwrap();
    let fresh = Executor::new(
        basin::SamplingDomain::new(Sphere::new(2)),
        prior.solver,
        prior.state,
    )
    .max_iter(0)
    .run_with_solver()
    .unwrap();
    assert_eq!(fresh.iter(), 0);
    assert_eq!(fresh.counts.cost_evals, 4);
}
#[test]
fn all_categories_remain_separate() {
    let mut state = PopulationProgress::<Vec<f64>>::empty();
    let mut counts = EvalCounts::default();
    counts.cost_evals = 2;
    counts.gradient_evals = 3;
    counts.residual_evals = 4;
    counts.jacobian_evals = 5;
    counts.hessian_evals = 6;
    counts.hessian_product_evals = 7;
    state.mirror(&counts);
    assert_eq!(state.cost_evals(), 2);
}

fn coherent<S: basin::ResumableInner<Vec<f64>>>(
    state: &PopulationProgress<Vec<f64>>,
    solver: &basin::MaLsCh<Vec<f64>, S>,
) {
    for (i, (x, &f)) in state.candidates().iter().zip(state.costs()).enumerate()
    {
        assert_eq!(f, x.iter().map(|v| v * v).sum::<f64>());
        if let Some((_, inner)) = solver.chain(i) {
            assert!(solver.ls_application_count(i) > 0);
            assert_eq!(inner.selected_record().unwrap().cost.unwrap(), f);
            assert_eq!(inner.selected_record().unwrap().param, x);
        }
    }
    let (best, f) = state.best().unwrap();
    assert_eq!(f, best.iter().map(|v| v * v).sum::<f64>());
}

macro_rules! lifecycle {
    ($name:ident, $constructor:expr) => {
        #[test]
        fn $name() {
            let solver = || {
                $constructor
                    .with_pop_size(4)
                    .with_nfrec(3)
                    .with_ls_intensity(18)
                    .with_ls_improvement_threshold(0.0)
            };
            let make = || {
                Executor::new(
                    basin::SamplingDomain::new(Sphere::new(2)),
                    solver(),
                    PopulationProgress::empty(),
                )
            };
            let expected = make().max_iter(14).run_with_solver().unwrap();
            coherent(&expected.state, &expected.solver);
            for split in [0, 1, 4, 13] {
                let checkpoint = make()
                    .max_iter(split)
                    .run_with_solver()
                    .unwrap()
                    .into_checkpoint()
                    .unwrap();
                #[cfg(feature = "serde")]
                let checkpoint = {
                    fn restore<
                        T: serde::Serialize + serde::de::DeserializeOwned,
                    >(
                        value: T,
                    ) -> T {
                        postcard::from_bytes(
                            &postcard::to_allocvec(&value).unwrap(),
                        )
                        .unwrap()
                    }
                    restore(checkpoint)
                };
                let resumed = Executor::resume_from_checkpoint(
                    basin::SamplingDomain::new(Sphere::new(2)),
                    checkpoint,
                )
                .require_evaluated_state()
                .max_iter(14)
                .run_with_solver()
                .unwrap();
                coherent(&resumed.state, &resumed.solver);
                assert_eq!(resumed.state, expected.state);
                assert_eq!(resumed.counts, expected.counts);
                #[cfg(feature = "serde")]
                assert_eq!(
                    postcard::to_allocvec(&resumed.solver).unwrap(),
                    postcard::to_allocvec(&expected.solver).unwrap()
                );
            }
            let warm = expected.state.candidates().to_vec();
            let fresh = Executor::new(
                basin::SamplingDomain::new(Sphere::new(2)),
                expected.solver,
                expected.state,
            )
            .max_iter(0)
            .run_with_solver()
            .unwrap();
            let initialized = Executor::new(
                basin::SamplingDomain::new(Sphere::new(2)),
                solver(),
                PopulationProgress::from_population(warm),
            )
            .max_iter(0)
            .run_with_solver()
            .unwrap();
            assert_eq!(fresh.state, initialized.state);
            for i in 0..4 {
                assert_eq!(fresh.solver.ls_application_count(i), 0);
                assert!(fresh.solver.chain(i).is_none());
            }
            #[cfg(feature = "serde")]
            assert_eq!(
                postcard::to_allocvec(&fresh.solver).unwrap(),
                postcard::to_allocvec(&initialized.solver).unwrap()
            );
            let resized = Executor::new(
                basin::SamplingDomain::new(Sphere::new(3)),
                fresh.solver,
                PopulationProgress::empty(),
            )
            .max_iter(2)
            .run_with_solver()
            .unwrap();
            let initialized = Executor::new(
                basin::SamplingDomain::new(Sphere::new(3)),
                solver(),
                PopulationProgress::empty(),
            )
            .max_iter(2)
            .run_with_solver()
            .unwrap();
            assert_eq!(resized.state, initialized.state);
            #[cfg(feature = "serde")]
            assert_eq!(
                postcard::to_allocvec(&resized.solver).unwrap(),
                postcard::to_allocvec(&initialized.solver).unwrap()
            );
        }
    };
}
lifecycle!(
    sw_chains_continue_exactly_and_fresh_runs_drop_history,
    basin::MaLsChSw::<Vec<f64>>::new(71)
);
lifecycle!(
    cma_chains_continue_exactly_and_fresh_runs_drop_history,
    basin::MaLsChCma::<Vec<f64>, basin::DenseMatrix>::new(71)
);

#[test]
fn explicit_population_is_repaired_and_incumbent_counts_match_publication() {
    let result = Executor::new(
        basin::SamplingDomain::new(Sphere::new(2)),
        MaLsChSw::new(71).with_pop_size(4),
        PopulationProgress::from_population(vec![
            vec![9.0, 0.0],
            vec![-9.0, 0.0],
            vec![1.0; 2],
            vec![2.0; 2],
        ]),
    )
    .max_iter(0)
    .run_with_solver()
    .unwrap();
    coherent(&result.state, &result.solver);
    assert_eq!(
        result.state.candidates(),
        &[vec![1.0; 2], vec![2.0; 2], vec![5.0, 0.0], vec![-5.0, 0.0]]
    );
    assert_eq!(result.state.best_counts(), Some(&result.counts));
    assert_eq!(result.state.selected_record().unwrap().iter, 0);
    assert_eq!(result.counts.cost_evals, 4);
}

#[test]
fn nonfinite_chain_without_an_incumbent_does_not_read_best_param() {
    struct Nonfinite(Sphere);

    impl basin::Constraints for Nonfinite {
        type Set = basin::ConstraintSet<basin::BoxBounds<Vec<f64>>>;
        fn constraints(
            &self,
        ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
            basin::ConstraintSet::new().with_bounds(basin::BoxBounds::new(
                Some(&self.0.lo),
                Some(&self.0.hi),
            ))
        }
    }
    impl CostFunction for Nonfinite {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = Infallible;
        fn cost(&self, _: &Vec<f64>) -> Result<f64, Infallible> {
            Ok(f64::INFINITY)
        }
    }

    let result = Executor::new(
        basin::SamplingDomain::new(Nonfinite(Sphere::new(2))),
        basin::MaLsChCma::<_, basin::DenseMatrix>::new(71)
            .with_pop_size(4)
            .with_nfrec(1)
            .with_ls_intensity(8)
            .with_ls_improvement_threshold(0.0),
        PopulationProgress::empty(),
    )
    .max_iter(3)
    .run_with_solver()
    .unwrap();
    assert!(result.selected_record().is_none());
    assert!((0..4).any(|i| result.solver.ls_application_count(i) > 0));
    assert!((0..4).all(|i| result.solver.chain(i).is_none()));
    assert_eq!(result.state.best_counts(), None);
    assert_eq!(result.iter(), 3);
}

#[test]
fn zero_threshold_retains_the_chain_until_its_finite_probe() {
    use basin::{
        BoxBounds, ConstraintDescription, ConstraintSet, Constraints, MaLsCh,
        PointState, Problem, ResumableInner, SamplingDomain, Solver,
        SolverStep,
    };

    struct Fixture {
        lo: Vec<f64>,
        hi: Vec<f64>,
    }

    impl Constraints for Fixture {
        type Set = ConstraintSet<BoxBounds<Vec<f64>>>;
        fn constraints(
            &self,
        ) -> <Self::Set as ConstraintDescription>::Borrowed<'_> {
            ConstraintSet::new()
                .with_bounds(BoxBounds::new(Some(&self.lo), Some(&self.hi)))
        }
    }

    impl CostFunction for Fixture {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = Infallible;

        fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
            Ok(match x[0] {
                0.0 => 0.0,
                3.0 => f64::INFINITY,
                _ => 1.0,
            })
        }
    }

    struct Explore;

    impl ResumableInner<Vec<f64>> for Explore {
        type State = PointState<Vec<f64>>;
        fn seed_chain(
            &self,
            x: &Vec<f64>,
            _: f64,
            _: f64,
            _: u64,
        ) -> (Self, Self::State) {
            (Self, PointState::new(x.clone()))
        }
        fn prepare_resume(&self, state: &mut Self::State) {
            state.reset_progress();
        }
    }

    impl Solver<SamplingDomain<Fixture>, PointState<Vec<f64>>> for Explore {
        type Error = Infallible;
        fn init(
            &mut self,
            problem: &mut Problem<SamplingDomain<Fixture>>,
            state: &mut PointState<Vec<f64>>,
        ) -> Result<basin::SolverInit<f64>, Infallible> {
            let probe = vec![3.0];
            let cost = problem.cost(&probe)?;
            state.replace(probe, cost);
            Ok(basin::SolverInit::Ready)
        }
        fn next_iter(
            &mut self,
            problem: &mut Problem<SamplingDomain<Fixture>>,
            state: &mut PointState<Vec<f64>>,
        ) -> Result<SolverStep<f64>, Infallible> {
            let probe = vec![0.0];
            let cost = problem.cost(&probe)?;
            state.replace(probe, cost);
            Ok(SolverStep::completed())
        }
    }

    let result = Executor::new(
        SamplingDomain::new(Fixture {
            lo: vec![1.0],
            hi: vec![2.0],
        }),
        MaLsCh::with_inner(1, Explore)
            .with_pop_size(4)
            .with_nfrec(1)
            .with_ls_intensity(1)
            .with_ls_improvement_threshold(0.0),
        PopulationProgress::empty(),
    )
    .max_iter(2)
    .run()
    .unwrap();

    assert_eq!(result.selected_record().unwrap().cost.unwrap(), 0.0);
}

#[test]
fn initialization_stop_can_improve_a_member_without_retaining_its_chain() {
    use basin::{
        MaLsCh, PointState, Problem, ResumableInner, SamplingDomain, Solver,
        SolverInit, SolverStep, Termination,
    };

    struct Probe;

    impl ResumableInner<Vec<f64>> for Probe {
        type State = PointState<Vec<f64>>;

        fn seed_chain(
            &self,
            x: &Vec<f64>,
            _: f64,
            _: f64,
            _: u64,
        ) -> (Self, Self::State) {
            (Self, PointState::new(x.clone()))
        }

        fn prepare_resume(&self, _: &mut Self::State) {
            panic!("a chain that stopped during initialization was retained");
        }
    }

    impl Solver<SamplingDomain<Sphere>, PointState<Vec<f64>>> for Probe {
        type Error = Infallible;

        fn init(
            &mut self,
            problem: &mut Problem<SamplingDomain<Sphere>>,
            state: &mut PointState<Vec<f64>>,
        ) -> Result<SolverInit<f64>, Infallible> {
            let point = vec![0.0, 0.0];
            let cost = problem.cost(&point)?;
            state.replace(point, cost);
            Ok(SolverInit::Stopped {
                termination: Termination::custom(
                    "probe",
                    "Evaluated the probe.",
                    vec![],
                ),
                resumable: false,
            })
        }

        fn next_iter(
            &mut self,
            _: &mut Problem<SamplingDomain<Sphere>>,
            _: &mut PointState<Vec<f64>>,
        ) -> Result<SolverStep<f64>, Infallible> {
            panic!("a stopped probe was stepped");
        }
    }

    let problem = || SamplingDomain::new(Sphere::new(2));
    let result = Executor::new(
        problem(),
        MaLsCh::with_inner(71, Probe)
            .with_pop_size(4)
            .with_nfrec(1)
            .with_ls_improvement_threshold(0.0)
            .with_inner_diagnostics(true),
        PopulationProgress::from_point(vec![1.0, 1.0]),
    )
    .max_iter(1)
    .run_with_solver()
    .unwrap();
    assert_eq!(result.state.best().unwrap().1, 0.0);
    assert!(result.solver.chain(0).is_none());

    let resumed = Executor::resume_from_checkpoint(
        problem(),
        result.into_checkpoint().unwrap(),
    )
    .max_iter(2)
    .run_with_solver()
    .unwrap();
    assert!(!resumed.solver.inner_diagnostics()[1].context.resumed);
}

#[test]
fn segment_honors_the_stricter_cost_budget() {
    use basin::{
        EvaluationKind, ExecutionLimit, LocalHooks, MaLsCh, PointState,
        Problem, ResumableInner, RunControl, SamplingDomain, Solver,
        SolverStep, Termination,
    };

    use std::{cell::Cell, rc::Rc};

    struct Operator(u64, Rc<Cell<u64>>);

    impl ResumableInner<Vec<f64>> for Operator {
        type State = PointState<Vec<f64>>;

        fn seed_chain(
            &self,
            x: &Vec<f64>,
            cost: f64,
            _: f64,
            _: u64,
        ) -> (Self, Self::State) {
            let mut state = PointState::new(x.clone());
            state.replace(x.clone(), cost);
            (Self(self.0, Rc::clone(&self.1)), state)
        }

        fn seeded_chain_is_initialized(&self) -> bool {
            true
        }

        fn prepare_resume(&self, state: &mut Self::State) {
            state.reset_progress();
        }

        fn configure_segment(
            &mut self,
            _: &Self::State,
            control: RunControl<Self::State, LocalHooks>,
        ) -> RunControl<Self::State, LocalHooks> {
            let checks = Rc::clone(&self.1);
            control
                .max_evaluations(EvaluationKind::Cost, self.0)
                .stop_when(move |_| {
                    checks.set(checks.get() + 1);
                    None
                })
        }
    }

    impl Solver<SamplingDomain<Sphere>, PointState<Vec<f64>>> for Operator {
        type Error = Infallible;

        fn next_iter(
            &mut self,
            problem: &mut Problem<SamplingDomain<Sphere>>,
            state: &mut PointState<Vec<f64>>,
        ) -> Result<SolverStep<f64>, Infallible> {
            let point = state.param().clone();
            let cost = problem.cost(&point)?;
            state.replace(point, cost);
            Ok(SolverStep::completed())
        }
    }

    for (intensity, operator_limit) in [(2, 9), (9, 2)] {
        let checks = Rc::new(Cell::new(0));
        let result = Executor::new(
            SamplingDomain::new(Sphere::new(2)),
            MaLsCh::with_inner(
                71,
                Operator(operator_limit, Rc::clone(&checks)),
            )
            .with_pop_size(4)
            .with_nfrec(1)
            .with_ls_intensity(intensity)
            .with_inner_diagnostics(true),
            PopulationProgress::empty(),
        )
        .max_iter(1)
        .run_with_solver()
        .unwrap();

        let diagnostics = result.solver.inner_diagnostics();
        assert_eq!(diagnostics.len(), 1);
        let segment = &diagnostics[0];
        let limit = intensity.min(operator_limit);
        assert_eq!(checks.get(), limit);
        assert_eq!(
            segment.counts_after.unwrap().cost_evals
                - segment.counts_before.cost_evals,
            limit
        );
        assert_eq!(
            segment.report.as_ref().unwrap().termination,
            Termination::Limit(vec![ExecutionLimit::Evaluations {
                kind: EvaluationKind::Cost,
                observed: limit,
                limit,
            }])
        );
    }
}

#[test]
fn inner_failure_preserves_every_category_and_current_population() {
    struct Failing;
    impl basin::ResumableInner<Vec<f64>> for Failing {
        type State = basin::PointState<Vec<f64>>;
        fn seed_chain(
            &self,
            x: &Vec<f64>,
            _: f64,
            _: f64,
            _: u64,
        ) -> (Self, Self::State) {
            (Self, basin::PointState::new(x.clone()))
        }
        fn prepare_resume(&self, _: &mut Self::State) {}
    }
    impl
        basin::Solver<
            basin::SamplingDomain<Sphere>,
            basin::PointState<Vec<f64>>,
        > for Failing
    {
        type Error = Infallible;
        fn init(
            &mut self,
            problem: &mut basin::Problem<basin::SamplingDomain<Sphere>>,
            state: &mut basin::PointState<Vec<f64>>,
        ) -> Result<basin::SolverInit<f64>, Infallible> {
            let cost = problem.cost(state.param())?;
            state.replace(state.param().clone(), cost);
            Ok(basin::SolverInit::Ready)
        }
        fn next_iter(
            &mut self,
            problem: &mut basin::Problem<basin::SamplingDomain<Sphere>>,
            _state: &mut basin::PointState<Vec<f64>>,
        ) -> Result<basin::SolverStep<f64>, Infallible> {
            // A custom adapter can report work performed by an external evaluator.
            let counts = problem.counts_mut();
            counts.gradient_evals += 2;
            counts.residual_evals += 3;
            counts.jacobian_evals += 4;
            counts.hessian_evals += 5;
            counts.hessian_product_evals += 6;
            Ok(basin::SolverStep::stopped(
                basin::Termination::numerical_failure("scripted inner failure"),
            ))
        }
    }
    let solver = basin::MaLsCh::with_inner(71, Failing)
        .with_pop_size(4)
        .with_nfrec(1)
        .with_ls_intensity(8);
    let result = Executor::new(
        basin::SamplingDomain::new(Sphere::new(2)),
        solver,
        PopulationProgress::empty(),
    )
    .max_iter(4)
    .run_with_solver()
    .unwrap();
    coherent(&result.state, &result.solver);
    assert_eq!(result.report.code(), basin::TerminationCode::SolverFailed);
    assert_eq!(result.counts, {
        let mut counts = EvalCounts::default();
        counts.cost_evals = 6;
        counts.gradient_evals = 2;
        counts.residual_evals = 3;
        counts.jacobian_evals = 4;
        counts.hessian_evals = 5;
        counts.hessian_product_evals = 6;
        counts
    });
    assert_eq!(result.state.counts(), &result.counts);
    assert_eq!(result.state.cost_evals(), 6);
}
