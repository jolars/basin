//! Compare stopping rules on Basin's production BFGS trajectory.

use std::time::Duration;

use basin::{
    Bfgs, ConvergenceCriterion, ConvergenceTest, NormInfinity, Problem, Scalar,
    Solver, SolverStep, Termination,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Basin,
    Native,
    Scipy,
    Optim,
    R,
    Absolute,
    Relative,
}

impl Rule {
    const ALL: [Self; 7] = [
        Self::Basin,
        Self::Native,
        Self::Scipy,
        Self::Optim,
        Self::R,
        Self::Absolute,
        Self::Relative,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Basin => "basin",
            Self::Native => "basin_default",
            Self::Scipy => "scipy",
            Self::Optim => "optim_jl",
            Self::R => "r_objective_change",
            Self::Absolute => "precision_absolute",
            Self::Relative => "absolute_or_initial_relative",
        }
    }

    fn measured_as<F: Scalar>(self) -> Self {
        if self == Self::Absolute && absolute_floor::<F>() == scalar::<F>(1e-8)
        {
            Self::Optim
        } else {
            self
        }
    }

    fn gradient_bound<F: Scalar>(self, norm: F, initial: &mut Option<F>) -> F {
        match self {
            Self::Scipy => scalar(1e-5),
            Self::Optim => scalar(1e-8),
            Self::Absolute => absolute_floor(),
            Self::Relative => {
                let initial = *initial.get_or_insert(norm);
                let absolute = absolute_floor::<F>();
                if initial.is_finite() {
                    absolute.max(scalar::<F>(1e-6) * initial)
                } else {
                    absolute
                }
            }
            Self::Basin | Self::Native | Self::R => unreachable!(),
        }
    }
}

fn r_measurement<F: Scalar>(previous: F, current: F) -> (F, F) {
    let r = scalar::<F>(f64::EPSILON.sqrt());
    ((current - previous).abs(), r * (previous.abs() + r))
}

#[path = "support/stationarity.rs"]
mod stationarity;
use stationarity::*;

struct WithRule<F, So> {
    bfgs: So,
    rule: Rule,
    initial_norm: Option<F>,
    previous_cost: Option<F>,
}

impl<F, So> WithRule<F, So> {
    fn new(bfgs: So, rule: Rule) -> Self {
        Self {
            bfgs,
            rule,
            initial_norm: None,
            previous_cost: None,
        }
    }
}

impl<P, F, So> Solver<P, Progress<F>> for WithRule<F, So>
where
    F: Scalar,
    So: Solver<P, Progress<F>>,
{
    type Error = So::Error;

    fn reset_convergence(&mut self) {
        self.bfgs.reset_convergence();
        self.initial_norm = None;
        self.previous_cost = None;
    }

    fn init(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut Progress<F>,
    ) -> Result<basin::SolverInit<F>, Self::Error> {
        self.bfgs.init(problem, state)
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut Progress<F>,
    ) -> Result<SolverStep<F>, Self::Error> {
        if self.rule == Rule::R {
            let previous_cost = state.current().map(|(_, cost, _)| cost);
            let step = self.bfgs.next_iter(problem, state)?;
            if step.completed {
                self.previous_cost = previous_cost;
            }
            Ok(step)
        } else {
            self.bfgs.next_iter(problem, state)
        }
    }

    fn check_convergence(
        &mut self,
        _: &Problem<P>,
        state: &Progress<F>,
    ) -> Option<Termination<F>> {
        let (_, cost, gradient) = state.current()?;
        let (value, bound, tolerance, reference) = match self.rule {
            Rule::Basin => return None,
            Rule::R => {
                let previous = self.previous_cost?;
                let (value, bound) = r_measurement(previous, cost);
                (
                    value,
                    bound,
                    scalar(f64::EPSILON.sqrt()),
                    Some(previous.abs()),
                )
            }
            rule => {
                let norm = gradient.norm_infinity();
                let bound = rule.gradient_bound(norm, &mut self.initial_norm);
                (norm, bound, bound, None)
            }
        };
        if cost.is_finite()
            && value.is_finite()
            && bound.is_finite()
            && value <= bound
        {
            let test = match self.rule {
                Rule::R => ConvergenceTest::Custom {
                    key: "r_bfgs_objective_change".into(),
                    definition: "abs(f - f_prev) <= r * (abs(f_prev) + r)"
                        .into(),
                },
                Rule::Relative => ConvergenceTest::Custom {
                    key: "bfgs_absolute_or_initial_relative_gradient".into(),
                    definition:
                        "max(abs(g)) <= max(a, 1e-6 * max(abs(g_initial)))"
                            .into(),
                },
                _ => ConvergenceTest::AbsoluteGradientInfinity,
            };
            Some(Termination::converged(ConvergenceCriterion::upper_bound(
                test, value, bound, tolerance, reference,
            )))
        } else {
            None
        }
    }
}

fn norm_infinity(gradient: &[f64]) -> f64 {
    gradient.iter().fold(0.0, |norm, v| norm.max(v.abs()))
}

fn diagnose<F: Scalar>(precision: &str, q: f64) {
    for case in cases::<F>() {
        let baseline = trace(&case, WithRule::new(Bfgs::new(), Rule::Basin));
        let native = trace(&case, Bfgs::new());
        let optim = trace(&case, WithRule::new(Bfgs::new(), Rule::Optim));
        for rule in Rule::ALL {
            let policy;
            let run = match rule.measured_as::<F>() {
                Rule::Basin => &baseline,
                Rule::Native => &native,
                Rule::Optim => &optim,
                variant => {
                    policy = trace(&case, WithRule::new(Bfgs::new(), variant));
                    &policy
                }
            };
            assert!(
                baseline.boundaries.starts_with(&run.boundaries),
                "{precision} {} {rule:?} changed the trajectory",
                case.name
            );
            if run.report.termination.is_converged() {
                assert_eq!(Some(&run.final_point), run.boundaries.last());
            } else {
                assert_eq!(run.final_point, baseline.final_point);
                assert_eq!(run.report, baseline.report);
            }
            let fields = diagnostic_fields(
                precision,
                q,
                &case,
                rule.name(),
                run,
                NormInfinity::norm_infinity,
                norm_infinity,
            );
            println!("{}", fields.join(","));
        }
    }
}

fn elapsed<F: Scalar>(case: &Case<F>, rule: Rule, solves: u32) -> Duration {
    match rule {
        Rule::Native => batch(case, solves, Bfgs::new),
        _ => batch(case, solves, || WithRule::new(Bfgs::new(), rule)),
    }
}

fn time<F: Scalar>(precision: &str) {
    // The two absolute checks have identical thresholds in f64.
    let rules: Vec<_> = Rule::ALL
        .into_iter()
        .filter(|&rule| rule == rule.measured_as::<F>())
        .collect();
    for case in cases::<F>() {
        time_case(precision, &case, &rules, Rule::name, elapsed);
    }
}

fn main() {
    match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => {
            println!("{}", diagnostic_columns("inf"));
            diagnose::<f32>("f32", 2e-5);
            diagnose::<f64>("f64", 1e-7);
        }
        [arg] if arg == "--timing" => {
            timing_header("precision");
            time::<f32>("f32");
            time::<f64>("f64");
        }
        [arg] if arg == "--help" => {
            println!(
                "verify_bfgs_stopping [--timing]\nEmit the diagnostic or timing comparison as CSV."
            );
        }
        _ => {
            eprintln!("usage: verify_bfgs_stopping [--timing]");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use basin::{
        LineSearch, LineSearchContext, LineSearchResult, TerminationStage,
    };
    use std::convert::Infallible;

    struct NeverSearch;

    impl<F: Scalar> LineSearch<Objective<F>, Vec<F>, F> for NeverSearch {
        type Error = Infallible;

        fn search(
            &mut self,
            _: &mut LineSearchContext<'_, Objective<F>, Vec<F>, F>,
        ) -> Result<LineSearchResult<Vec<F>, F>, Infallible> {
            panic!("a qualifying initial gradient must bypass the line search");
        }
    }

    fn check_initial_stop<F: Scalar>() {
        let mut case = cases::<F>().remove(0);
        for rule in [Rule::Scipy, Rule::Optim, Rule::Absolute, Rule::Relative] {
            let bound = rule.gradient_bound(F::zero(), &mut None);
            for start in [F::zero(), bound] {
                case.start[0] = start;
                let solver =
                    WithRule::new(Bfgs::with_line_search(NeverSearch), rule);
                let result = executor(&case, solver).run().unwrap();
                assert!(result.report.termination.is_converged());
                assert_eq!(result.report.stage, TerminationStage::Boundary);
                assert_eq!(result.iter(), 0);
                assert_eq!(result.counts.cost_evals, 1);
                assert_eq!(result.counts.gradient_evals, 1);
            }
        }
    }

    #[test]
    fn stationarity_at_initial_point_skips_line_search() {
        check_initial_stop::<f32>();
        check_initial_stop::<f64>();
    }

    fn check_native_default<F: Scalar>(expected: F) {
        let mut case = cases::<F>().remove(0);
        case.start = vec![expected; 2];
        let result = executor(&case, Bfgs::with_line_search(NeverSearch))
            .run()
            .unwrap();
        assert_eq!(result.iter(), 0);
        let Termination::Converged(convergence) = result.report.termination
        else {
            panic!("the initial gradient is exactly at the default bound");
        };
        assert_eq!(
            convergence.criteria()[0],
            ConvergenceCriterion::upper_bound(
                ConvergenceTest::AbsoluteGradientInfinity,
                expected,
                expected,
                expected,
                None,
            ),
        );
        case.start[0] = expected * scalar::<F>(2.0);
        let result = executor(&case, Bfgs::new()).run().unwrap();
        assert_eq!(result.iter(), 1);
        assert!(result.report.termination.is_converged());
    }

    #[test]
    fn bfgs_default_uses_the_threshold_for_its_precision() {
        check_native_default(1e-6_f32);
        check_native_default(1e-8_f64);
    }

    fn check_relative_bound<F: Scalar>() {
        let case = cases::<F>().remove(0);
        let problem = Problem::new(case.objective);
        let mut state = Progress::new(vec![F::zero()]);
        let mut solver = WithRule::new(Bfgs::new(), Rule::Relative);
        let seed_gradient = scalar::<F>(1_048_576.0);
        let bound = scalar::<F>(1e-6) * seed_gradient;
        state
            .replace(vec![F::zero()], F::one(), vec![seed_gradient])
            .unwrap();
        assert!(solver.check_convergence(&problem, &state).is_none());
        state
            .replace(vec![F::zero()], F::one(), vec![bound])
            .unwrap();
        assert!(
            solver
                .check_convergence(&problem, &state)
                .unwrap()
                .is_converged()
        );
        <_ as Solver<Objective<F>, Progress<F>>>::reset_convergence(
            &mut solver,
        );
        assert!(solver.check_convergence(&problem, &state).is_none());
    }

    #[test]
    fn relative_threshold_uses_the_fresh_initial_gradient() {
        check_relative_bound::<f32>();
        check_relative_bound::<f64>();
    }

    fn check_cost_stop<F: Scalar>() {
        let case = cases::<F>().remove(0);
        let problem = Problem::new(case.objective);
        let mut state = Progress::new(vec![F::zero()]);
        let mut solver = WithRule::new(Bfgs::new(), Rule::R);
        let r = scalar::<F>(f64::EPSILON.sqrt());
        state
            .replace(vec![F::zero()], r * r, vec![F::zero()])
            .unwrap();
        assert!(solver.check_convergence(&problem, &state).is_none());
        solver.previous_cost = Some(F::zero());
        assert!(
            solver
                .check_convergence(&problem, &state)
                .unwrap()
                .is_converged()
        );

        // The R comparison uses the previous magnitude and either sign of change.
        let (value, bound) = r_measurement(-F::one(), -F::one() + F::epsilon());
        assert_eq!(value, F::epsilon());
        assert_eq!(bound, r * (F::one() + r));
    }

    #[test]
    fn objective_change_requires_history_and_accepts_equality() {
        check_cost_stop::<f32>();
        check_cost_stop::<f64>();
    }

    #[test]
    fn non_finite_operands_cannot_certify_convergence() {
        let case = cases::<f64>().remove(0);
        let problem = Problem::new(case.objective);
        let mut state = Progress::new(vec![0.0]);
        for rule in [
            Rule::Scipy,
            Rule::Optim,
            Rule::Absolute,
            Rule::Relative,
            Rule::R,
        ] {
            let mut solver = WithRule::new(Bfgs::new(), rule);
            solver.previous_cost = Some(0.0);
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                state.replace(vec![0.0], bad, vec![0.0]).unwrap();
                assert!(solver.check_convergence(&problem, &state).is_none());
                if rule == Rule::R {
                    state.replace(vec![0.0], 0.0, vec![0.0]).unwrap();
                    solver.previous_cost = Some(bad);
                } else {
                    state.replace(vec![0.0], 0.0, vec![bad]).unwrap();
                }
                assert!(solver.check_convergence(&problem, &state).is_none());
                solver.previous_cost = Some(0.0);
            }
        }
    }
}
