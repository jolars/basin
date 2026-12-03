//! Compare outer stationarity rules on Basin's three trust-region models.

use std::convert::Infallible;

use basin::{
    ConvergenceTest, DenseMatrix, Dogleg, EvaluationKind, Hessian,
    HessianProduct, Jacobian, NormInfinity, NormSquared, Problem, Residual,
    Scalar, Solver, SolverStep, Steihaug, Termination, TerminationStage,
    TrustRegion,
};

#[path = "support/stationarity.rs"]
mod stationarity;
use stationarity::*;

impl<F: Scalar> Objective<F> {
    fn hessian_entry(&self, x: &[F], row: usize, col: usize) -> F {
        let value = match self.model {
            Model::Rosenbrock if row == col => {
                let mut diagonal = F::zero();
                if row > 0 {
                    diagonal = scalar(200.0);
                }
                if row + 1 < x.len() {
                    diagonal = diagonal
                        + scalar::<F>(2.0)
                        + scalar::<F>(1200.0) * x[row] * x[row]
                        - scalar::<F>(400.0) * x[row + 1];
                }
                diagonal
            }
            Model::Rosenbrock if row.abs_diff(col) == 1 => {
                -scalar::<F>(400.0) * x[row.min(col)]
            }
            Model::InconsistentLinear if row == col => scalar(6.0),
            Model::InconsistentLinear => F::zero(),
            model if row == col => model.curvature(row),
            _ => F::zero(),
        };
        self.scale * value
    }

    fn residual_len(&self, dimension: usize) -> usize {
        let count = match self.model {
            Model::Rosenbrock => 2 * (dimension - 1),
            Model::InconsistentLinear => 3 * dimension,
            _ => dimension,
        };
        count + usize::from(self.offset != F::zero())
    }
}

impl<F: Scalar> Hessian for Objective<F> {
    type Hessian = DenseMatrix<F>;

    fn hessian(&self, x: &Vec<F>) -> Result<Self::Hessian, Infallible> {
        Ok(DenseMatrix::from_fn(x.len(), x.len(), |row, col| {
            self.hessian_entry(x, row, col)
        }))
    }
}

impl<F: Scalar> HessianProduct for Objective<F> {
    fn hessian_product(
        &self,
        x: &Vec<F>,
        v: &Vec<F>,
    ) -> Result<Vec<F>, Infallible> {
        let mut out = Vec::with_capacity(x.len());
        self.hessian_product_into(x, v, &mut out)?;
        Ok(out)
    }

    fn hessian_product_into(
        &self,
        x: &Vec<F>,
        v: &Vec<F>,
        out: &mut Vec<F>,
    ) -> Result<(), Infallible> {
        out.clear();
        for (i, &v_i) in v.iter().enumerate() {
            let mut value = self.hessian_entry(x, i, i) * v_i;
            if matches!(self.model, Model::Rosenbrock) {
                if i > 0 {
                    value = self.hessian_entry(x, i, i - 1) * v[i - 1] + value;
                }
                if i + 1 < x.len() {
                    value = value + self.hessian_entry(x, i, i + 1) * v[i + 1];
                }
            }
            out.push(value);
        }
        Ok(())
    }
}

impl<F: Scalar> Residual for Objective<F> {
    type Param = Vec<F>;
    type Output = Vec<F>;
    type Error = Infallible;

    fn residual(&self, x: &Vec<F>) -> Result<Vec<F>, Infallible> {
        let mut out = Vec::with_capacity(self.residual_len(x.len()));
        match self.model {
            Model::Rosenbrock => {
                let valley = (scalar::<F>(200.0) * self.scale).sqrt();
                let linear = (scalar::<F>(2.0) * self.scale).sqrt();
                for pair in x.windows(2) {
                    out.push(valley * (pair[1] - pair[0] * pair[0]));
                    out.push(linear * (F::one() - pair[0]));
                }
            }
            Model::InconsistentLinear => {
                let scale = self.scale.sqrt();
                for &value in x {
                    let shifted = scale * (value - F::one());
                    out.extend([
                        shifted,
                        shifted,
                        scalar::<F>(2.0) * scale * value,
                    ]);
                }
            }
            model => out.extend(x.iter().enumerate().map(|(i, &value)| {
                (self.scale * model.curvature::<F>(i)).sqrt() * value
            })),
        }
        if self.offset != F::zero() {
            out.push((scalar::<F>(2.0) * self.offset).sqrt());
        }
        Ok(out)
    }
}

impl<F: Scalar> Jacobian for Objective<F> {
    type Jacobian = DenseMatrix<F>;

    fn jacobian(&self, x: &Vec<F>) -> Result<Self::Jacobian, Infallible> {
        let valley = (scalar::<F>(200.0) * self.scale).sqrt();
        let linear = (scalar::<F>(2.0) * self.scale).sqrt();
        Ok(DenseMatrix::from_fn(
            self.residual_len(x.len()),
            x.len(),
            |row, col| match self.model {
                Model::Rosenbrock if row / 2 + 1 < x.len() => {
                    let i = row / 2;
                    match (row % 2, col) {
                        (0, col) if col == i => {
                            -scalar::<F>(2.0) * x[i] * valley
                        }
                        (0, col) if col == i + 1 => valley,
                        (1, col) if col == i => -linear,
                        _ => F::zero(),
                    }
                }
                Model::Rosenbrock => F::zero(),
                Model::InconsistentLinear if row / 3 == col => {
                    let slope =
                        if row % 3 < 2 { F::one() } else { scalar(2.0) };
                    self.scale.sqrt() * slope
                }
                Model::InconsistentLinear => F::zero(),
                model if row == col => {
                    (self.scale * model.curvature::<F>(row)).sqrt()
                }
                _ => F::zero(),
            },
        ))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rule {
    Baseline,
    Native,
    Scipy,
    Optim,
    Matlab,
    Absolute,
    Relative,
    LooseAbsolute,
    ModerateAbsolute,
    EpsilonFloor,
    Tight,
    OptimCutoffL2,
    VeryTight,
}

impl Rule {
    const ALL: [Self; 13] = [
        Self::Baseline,
        Self::Native,
        Self::Scipy,
        Self::Optim,
        Self::Matlab,
        Self::Absolute,
        Self::Relative,
        Self::LooseAbsolute,
        Self::ModerateAbsolute,
        Self::EpsilonFloor,
        Self::Tight,
        Self::OptimCutoffL2,
        Self::VeryTight,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Native => "basin_default",
            Self::Scipy => "scipy",
            Self::Optim => "optim_jl",
            Self::Matlab => "matlab",
            Self::Absolute => "curated_absolute",
            Self::Relative => "curated_relative",
            Self::LooseAbsolute => "absolute_1e-5",
            Self::ModerateAbsolute => "absolute_1e-6",
            Self::EpsilonFloor => "two_epsilon_floor",
            Self::Tight => "tight_absolute",
            Self::OptimCutoffL2 => "optim_cutoff_l2",
            Self::VeryTight => "very_tight_absolute",
        }
    }

    fn absolute_tolerance<F: Scalar>(self) -> F {
        match self {
            Self::Baseline | Self::Native => unreachable!(),
            Self::Scipy => scalar(1e-4),
            Self::Optim | Self::OptimCutoffL2 => scalar(1e-8),
            Self::Matlab => scalar(1e-6),
            Self::Absolute | Self::Relative => absolute_floor(),
            Self::LooseAbsolute => scalar(1e-5),
            Self::ModerateAbsolute => scalar(1e-6),
            Self::EpsilonFloor => {
                scalar::<F>(1e-8).max(scalar::<F>(2.) * F::epsilon())
            }
            Self::Tight => scalar(if F::epsilon() > scalar(1e-10) {
                1e-7
            } else {
                1e-9
            }),
            Self::VeryTight => scalar(1e-10),
        }
    }

    fn is_duplicate<F: Scalar>(self) -> bool {
        matches!(self, Self::OptimCutoffL2 | Self::EpsilonFloor)
            && self.absolute_tolerance::<F>() == absolute_floor()
    }
}

struct WithRule<S, F> {
    solver: S,
    rule: Rule,
    initial_norm: Option<F>,
}

impl<S, F> WithRule<S, F> {
    fn new(solver: S, rule: Rule) -> Self {
        Self {
            solver,
            rule,
            initial_norm: None,
        }
    }
}

impl<S, F: Scalar> Solver<Objective<F>, Progress<F>> for WithRule<S, F>
where
    S: Solver<Objective<F>, Progress<F>, Error = Infallible>,
{
    type Error = Infallible;

    fn init(
        &mut self,
        problem: &mut Problem<Objective<F>>,
        state: &mut Progress<F>,
    ) -> Result<basin::SolverInit<F>, Infallible> {
        self.solver.init(problem, state)
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<Objective<F>>,
        state: &mut Progress<F>,
    ) -> Result<SolverStep<F>, Infallible> {
        self.solver.next_iter(problem, state)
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
        if self.rule == Rule::Baseline {
            return None;
        }
        let (param, cost, gradient) = state.current()?;
        if !cost.is_finite() {
            return None;
        }
        let infinity = matches!(self.rule, Rule::Optim | Rule::Matlab);
        let norm = if infinity {
            gradient.norm_infinity()
        } else {
            gradient.norm_l2()
        };
        let absolute = self.rule.absolute_tolerance::<F>();
        let relative = scalar::<F>(1e-6);
        let bound = if self.rule == Rule::Relative {
            absolute.max(relative * *self.initial_norm.get_or_insert(norm))
        } else {
            absolute
        };
        let meets_bound = if matches!(self.rule, Rule::Scipy | Rule::Matlab) {
            norm < bound
        } else {
            norm <= bound
        };
        if !meets_bound || !param.norm_l2().is_finite() {
            return None;
        }
        Some(if infinity {
            Termination::upper_bound(
                ConvergenceTest::AbsoluteGradientInfinity,
                norm,
                bound,
                bound,
                None,
            )
        } else if bound > absolute {
            Termination::upper_bound(
                ConvergenceTest::RelativeGradientSquared,
                norm * norm,
                bound * bound,
                relative,
                self.initial_norm.map(|initial| initial * initial),
            )
        } else {
            Termination::upper_bound(
                ConvergenceTest::AbsoluteGradientSquared,
                norm * norm,
                bound * bound,
                bound,
                None,
            )
        })
    }
}

fn trust_region_cases<F: Scalar>() -> Vec<Case<F>> {
    let a = absolute_floor::<F>().to_f64().unwrap();
    let mut fixtures = cases();
    fixtures.extend([
        Case::new("unit_near_four", Model::Unit, 1.0, 0.0, vec![0.75 * a; 4]),
        Case::new("diagonal_256", Model::Diagonal, 1.0, 0.0, vec![1.0; 256]),
        Case::new(
            "inconsistent_linear",
            Model::InconsistentLinear,
            1.0,
            0.0,
            vec![1.25],
        ),
        Case::new(
            "inconsistent_linear_16",
            Model::InconsistentLinear,
            1.0,
            0.0,
            vec![1.25; 16],
        ),
        Case::new(
            "rosenbrock_scaled_2m16",
            Model::Rosenbrock,
            1.0 / 65_536.0,
            0.0,
            vec![-1.2, 1.0],
        ),
    ]);
    for fixture in &mut fixtures {
        fixture.extra_evaluation_kinds = &[
            EvaluationKind::Hessian,
            EvaluationKind::HessianProduct,
            EvaluationKind::Residual,
            EvaluationKind::Jacobian,
        ];
    }
    fixtures
}

fn independent_norm(gradient: &[f64]) -> f64 {
    gradient.iter().fold(0.0, |norm, &value| norm.hypot(value))
}

fn compare<F, S>(
    mode: &str,
    precision: &str,
    q: f64,
    timing: bool,
    make_solver: impl Fn() -> S,
) where
    F: Scalar,
    S: Solver<Objective<F>, Progress<F>, Error = Infallible>,
{
    for case in trust_region_cases::<F>() {
        if timing {
            let rules: Vec<_> = Rule::ALL
                .into_iter()
                .filter(|rule| !rule.is_duplicate::<F>())
                .collect();
            time_case(
                &format!("{mode},{precision}"),
                &case,
                &rules,
                Rule::name,
                |case, rule, solves| match rule {
                    Rule::Native => batch(case, solves, &make_solver),
                    _ => batch(case, solves, || {
                        WithRule::new(make_solver(), rule)
                    }),
                },
            );
            continue;
        }

        let baseline =
            trace(&case, WithRule::new(make_solver(), Rule::Baseline));
        for rule in Rule::ALL {
            let comparison;
            let run = match rule {
                Rule::Baseline => &baseline,
                Rule::Native => {
                    comparison = trace(&case, make_solver());
                    &comparison
                }
                _ => {
                    comparison =
                        trace(&case, WithRule::new(make_solver(), rule));
                    &comparison
                }
            };
            assert!(
                baseline.boundaries.starts_with(&run.boundaries),
                "{mode} {precision} {} {} changed the trajectory",
                case.name,
                rule.name(),
            );
            if run.report.stage == TerminationStage::Boundary
                && run.report.termination.is_converged()
            {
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
            let counts = &run.final_point.counts;
            println!(
                "{mode},{},{},{},{},{}",
                fields.join(","),
                counts.hessian_evals,
                counts.hessian_product_evals,
                counts.residual_evals,
                counts.jacobian_evals,
            );
        }
    }
}

fn modes<F: Scalar>(precision: &str, quality: f64, timing: bool) {
    compare::<F, _>("exact_hessian", precision, quality, timing, || {
        TrustRegion::with_subproblem(Steihaug::new())
    });
    compare::<F, _>("matrix_free", precision, quality, timing, || {
        TrustRegion::matrix_free_with(Steihaug::new())
    });
    compare::<F, _>("gauss_newton", precision, quality, timing, || {
        TrustRegion::least_squares_with(Dogleg)
    });
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let timing = match args.as_slice() {
        [] => {
            println!(
                "mode,{},hessian_evals,hessian_product_evals,residual_evals,jacobian_evals",
                diagnostic_columns("l2")
            );
            false
        }
        [arg] if arg == "--timing" => {
            timing_header("mode,precision");
            true
        }
        [arg] if arg == "--help" => {
            println!("verify_trust_region_stopping [--timing]");
            return;
        }
        _ => {
            eprintln!("usage: verify_trust_region_stopping [--timing]");
            std::process::exit(2);
        }
    };
    modes::<f32>("f32", 2e-5, timing);
    modes::<f64>("f64", 1e-7, timing);
}
