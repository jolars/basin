//! Apply alternative stopping rules to Basin's unbounded L-BFGS iterations.

use std::{convert::Infallible, time::Duration};

use basin::{
    ConvergenceCriterion, ConvergenceTest, Lbfgs, NormInfinity, NormSquared,
    Problem, Scalar, Solver, SolverStep, Termination, solver::lbfgs::Unbounded,
};

#[path = "support/stationarity.rs"]
mod stationarity;
use stationarity::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rule {
    Baseline,
    Native,
    Argmin,
    LibLbfgs,
    Optim,
    Absolute,
    Relative,
    BfgsDefault,
    BfgsThresholdL2,
    TightAbsolute,
}

impl Rule {
    const ALL: [Self; 10] = [
        Self::Baseline,
        Self::Native,
        Self::Argmin,
        Self::LibLbfgs,
        Self::Optim,
        Self::Absolute,
        Self::Relative,
        Self::BfgsDefault,
        Self::BfgsThresholdL2,
        Self::TightAbsolute,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "basin_baseline",
            Self::Native => "basin_default",
            Self::Argmin => "argmin",
            Self::LibLbfgs => "liblbfgs",
            Self::Optim => "optim_jl",
            Self::Absolute => "precision_absolute",
            Self::Relative => "absolute_or_initial_relative",
            Self::BfgsDefault => "bfgs_default_inf",
            Self::BfgsThresholdL2 => "bfgs_threshold_l2",
            Self::TightAbsolute => "tight_absolute",
        }
    }

    fn measured_as<F: Scalar>(self) -> Self {
        match self {
            Self::BfgsThresholdL2
                if bfgs_threshold::<F>() == absolute_floor::<F>() =>
            {
                Self::Absolute
            }
            Self::BfgsDefault if bfgs_threshold::<F>() == scalar(1e-8) => {
                Self::Optim
            }
            _ => self,
        }
    }
}

fn bfgs_threshold<F: Scalar>() -> F {
    scalar(
        if std::any::TypeId::of::<F>() == std::any::TypeId::of::<f32>() {
            1e-6
        } else {
            1e-8
        },
    )
}

struct WithRule<F: Scalar> {
    solver: Lbfgs<Vec<F>, F, Unbounded>,
    rule: Rule,
    initial_norm: Option<F>,
    previous_cost: Option<F>,
}

impl<F: Scalar> WithRule<F> {
    fn new(rule: Rule) -> Self {
        Self {
            solver: Lbfgs::new().unbounded(),
            rule,
            initial_norm: None,
            previous_cost: None,
        }
    }
}

impl<F: Scalar> Solver<Objective<F>, Progress<F>> for WithRule<F> {
    type Error = Infallible;

    fn reset_convergence(&mut self) {
        self.initial_norm = None;
        self.previous_cost = None;
    }

    fn init(
        &mut self,
        problem: &mut Problem<Objective<F>>,
        state: Progress<F>,
    ) -> Result<Progress<F>, Self::Error> {
        self.solver.init(problem, state)
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<Objective<F>>,
        state: &mut Progress<F>,
    ) -> Result<SolverStep<F>, Self::Error> {
        if self.rule != Rule::Argmin {
            return self.solver.next_iter(problem, state);
        }
        let cost = state.current().unwrap().1;
        let step = self.solver.next_iter(problem, state)?;
        if step.completed {
            self.previous_cost = Some(cost);
        }
        Ok(step)
    }

    fn check_convergence(
        &mut self,
        problem: &Problem<Objective<F>>,
        state: &Progress<F>,
    ) -> Option<Termination<F>> {
        if let Some(stop) = self
            .solver
            .check_convergence_with_gradient_override(problem, state)
        {
            return Some(stop);
        }
        let (param, cost, gradient) = state.current()?;
        let (norm, bound) = match self.rule {
            Rule::Baseline => return None,
            Rule::Native => unreachable!(),
            Rule::Optim | Rule::BfgsDefault => {
                let norm = gradient.norm_infinity();
                let bound = if self.rule == Rule::Optim {
                    scalar(1e-8)
                } else {
                    bfgs_threshold()
                };
                return (norm <= bound).then(|| {
                    upper_bound(
                        ConvergenceTest::AbsoluteGradientInfinity,
                        norm,
                        bound,
                        bound,
                        None,
                    )
                });
            }
            Rule::Argmin => {
                let norm = gradient.norm_l2();
                let bound = F::epsilon().sqrt();
                if norm < bound {
                    return Some(absolute_gradient(norm, bound));
                }
                let change = (cost - self.previous_cost?).abs();
                return (change < F::epsilon()).then(|| {
                    upper_bound(
                        ConvergenceTest::AbsoluteCostChange,
                        change,
                        F::epsilon(),
                        F::epsilon(),
                        None,
                    )
                });
            }
            Rule::LibLbfgs => {
                let norm = gradient.norm_l2();
                let reference = param.norm_l2().max(F::one());
                let tol = scalar::<F>(1e-5);
                let residual = norm / reference;
                return (reference.is_finite() && residual <= tol).then(|| {
                    upper_bound(
                        ConvergenceTest::Custom {
                            key: "liblbfgs_gradient".into(),
                            definition:
                                "norm2(g) / max(1, norm2(x)) <= tolerance"
                                    .into(),
                        },
                        residual,
                        tol,
                        tol,
                        Some(reference),
                    )
                });
            }
            Rule::Absolute => (gradient.norm_l2(), absolute_floor()),
            Rule::Relative => {
                let norm = gradient.norm_l2();
                let initial = *self.initial_norm.get_or_insert(norm);
                let absolute = absolute_floor::<F>();
                let relative = scalar::<F>(1e-6) * initial;
                if relative.is_finite() && relative > absolute {
                    return (norm <= relative).then(|| {
                        upper_bound(
                            ConvergenceTest::RelativeGradientSquared,
                            norm * norm,
                            relative * relative,
                            scalar(1e-6),
                            Some(initial * initial),
                        )
                    });
                }
                (norm, absolute)
            }
            Rule::BfgsThresholdL2 => (gradient.norm_l2(), bfgs_threshold()),
            Rule::TightAbsolute => {
                (gradient.norm_l2(), bfgs_threshold::<F>() * scalar::<F>(0.1))
            }
        };
        (norm <= bound).then(|| absolute_gradient(norm, bound))
    }
}

fn upper_bound<F: Scalar>(
    test: ConvergenceTest,
    value: F,
    bound: F,
    tolerance: F,
    reference: Option<F>,
) -> Termination<F> {
    Termination::converged(ConvergenceCriterion::upper_bound(
        test, value, bound, tolerance, reference,
    ))
}

fn absolute_gradient<F: Scalar>(norm: F, tolerance: F) -> Termination<F> {
    upper_bound(
        ConvergenceTest::AbsoluteGradientSquared,
        norm * norm,
        tolerance * tolerance,
        tolerance,
        None,
    )
}

fn lbfgs_cases<F: Scalar>() -> Vec<Case<F>> {
    let mut cases = cases::<F>();
    let threshold = bfgs_threshold::<F>().to_f64().unwrap();
    cases.extend([
        Case::new(
            "unit_near_dense",
            Model::Unit,
            1.0,
            0.0,
            vec![threshold * 0.75; 4],
        ),
        Case::new(
            "rosenbrock_100",
            Model::Rosenbrock,
            1.0,
            0.0,
            [-1.2, 1.0].into_iter().cycle().take(100).collect(),
        ),
        Case::new(
            "rosenbrock_scaled_down_12",
            Model::Rosenbrock,
            1.0 / 4096.0,
            0.0,
            vec![-1.2, 1.0],
        ),
        Case::new(
            "rosenbrock_scaled_down_16",
            Model::Rosenbrock,
            1.0 / 65536.0,
            0.0,
            vec![-1.2, 1.0],
        ),
        Case::new("diagonal_1024", Model::Diagonal, 1.0, 0.0, vec![1.0; 1024]),
    ]);
    cases
}

fn independent_norm(gradient: &[f64]) -> f64 {
    gradient.iter().fold(0.0, |norm, &value| norm.hypot(value))
}

fn diagnose<F: Scalar>(precision: &str, q: f64) {
    for case in lbfgs_cases::<F>() {
        let baseline = trace(&case, WithRule::new(Rule::Baseline));
        for rule in Rule::ALL {
            let comparison;
            let run = match rule.measured_as::<F>() {
                Rule::Baseline => &baseline,
                Rule::Native => {
                    comparison = trace(&case, Lbfgs::new().unbounded());
                    &comparison
                }
                rule => {
                    comparison = trace(&case, WithRule::new(rule));
                    &comparison
                }
            };
            assert!(
                baseline.boundaries.starts_with(&run.boundaries),
                "{precision} {} {} changed the trajectory",
                case.name,
                rule.name(),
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
                NormSquared::norm_l2,
                independent_norm,
            );
            println!("{}", fields.join(","));
        }
    }
}

fn elapsed<F: Scalar>(case: &Case<F>, rule: Rule, solves: u32) -> Duration {
    if rule == Rule::Native {
        batch(case, solves, || Lbfgs::new().unbounded())
    } else {
        batch(case, solves, || WithRule::new(rule))
    }
}

fn time<F: Scalar>(precision: &str) {
    let rules: Vec<_> = Rule::ALL
        .into_iter()
        .filter(|&rule| rule == rule.measured_as::<F>())
        .collect();
    for case in lbfgs_cases::<F>() {
        time_case(precision, &case, &rules, Rule::name, elapsed);
    }
}

fn main() {
    match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => {
            println!("{}", diagnostic_columns("l2"));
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
                "verify_lbfgs_stopping [--timing]\nEmit the diagnostic or timing comparison as CSV."
            );
        }
        _ => {
            eprintln!("usage: verify_lbfgs_stopping [--timing]");
            std::process::exit(2);
        }
    }
}
