//! Compare stopping rules on Basin's production BFGS trajectory.

use std::convert::Infallible;
use std::hint::black_box;
use std::time::{Duration, Instant};

use basin::{
    Bfgs, ConvergenceCriterion, ConvergenceEvidence, ConvergenceTest,
    CostFunction, EvalCounts, EvaluationKind, Executor, FirstOrderState,
    Gradient, NormInfinity, Problem, Scalar, Solver, SolverStep, State,
    StepOutcome, Termination, TerminationReport,
};

const MAX_ITER: u64 = 1_000;
const MAX_EVALUATIONS: u64 = 10_000;
const SAMPLES: usize = 21;
const MIN_BATCH: Duration = Duration::from_millis(3);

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

fn scalar<F: Scalar>(value: f64) -> F {
    F::from_f64(value).unwrap()
}

fn absolute_floor<F: Scalar>() -> F {
    scalar::<F>(1e-8).max(scalar::<F>(32.0) * F::epsilon())
}

fn r_measurement<F: Scalar>(previous: F, current: F) -> (F, F) {
    let r = scalar::<F>(f64::EPSILON.sqrt());
    ((current - previous).abs(), r * (previous.abs() + r))
}

type Progress<F> = FirstOrderState<Vec<F>, F>;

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
        state: Progress<F>,
    ) -> Result<Progress<F>, Self::Error> {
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

#[derive(Clone, Copy)]
enum Model {
    Unit,
    Diagonal,
    IllConditioned,
    Rosenbrock,
}

impl Model {
    fn curvature<F: Scalar>(self, index: usize) -> F {
        match self {
            Self::Unit => F::one(),
            Self::Diagonal => F::from_usize(index + 1).unwrap(),
            Self::IllConditioned if index == 0 => scalar(1_048_576.0),
            Self::IllConditioned => F::one(),
            Self::Rosenbrock => unreachable!(),
        }
    }

    fn optimum(self) -> f64 {
        match self {
            Self::Rosenbrock => 1.0,
            _ => 0.0,
        }
    }
}

#[derive(Clone, Copy)]
struct Objective<F> {
    model: Model,
    scale: F,
    offset: F,
}

impl<F: Scalar> Objective<F> {
    fn unscaled_cost(&self, x: &[F]) -> F {
        match self.model {
            Model::Rosenbrock => {
                let a = x[1] - x[0] * x[0];
                let b = F::one() - x[0];
                scalar::<F>(100.0) * a * a + b * b
            }
            model => x
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    scalar::<F>(0.5) * model.curvature::<F>(i) * v * v
                })
                .sum(),
        }
    }
}

impl<F: Scalar> CostFunction for Objective<F> {
    type Param = Vec<F>;
    type Output = F;
    type Error = Infallible;

    fn cost(&self, x: &Vec<F>) -> Result<F, Infallible> {
        Ok(self.scale * self.unscaled_cost(x) + self.offset)
    }
}

impl<F: Scalar> Gradient for Objective<F> {
    type Gradient = Vec<F>;

    fn gradient(&self, x: &Vec<F>) -> Result<Vec<F>, Infallible> {
        let mut out = Vec::with_capacity(x.len());
        self.gradient_into(x, &mut out)?;
        Ok(out)
    }

    fn gradient_into(
        &self,
        x: &Vec<F>,
        out: &mut Vec<F>,
    ) -> Result<(), Infallible> {
        out.clear();
        match self.model {
            Model::Rosenbrock => {
                let a = x[1] - x[0] * x[0];
                let b = F::one() - x[0];
                out.push(
                    self.scale
                        * (-scalar::<F>(400.0) * x[0] * a
                            - scalar::<F>(2.0) * b),
                );
                out.push(self.scale * scalar::<F>(200.0) * a);
            }
            model => out.extend(
                x.iter()
                    .enumerate()
                    .map(|(i, &v)| self.scale * (model.curvature::<F>(i) * v)),
            ),
        }
        Ok(())
    }
}

struct Case<F> {
    name: &'static str,
    objective: Objective<F>,
    start: Vec<F>,
}

fn cases<F: Scalar>() -> Vec<Case<F>> {
    let case = |name, model, scale, offset, start: Vec<f64>| Case {
        name,
        objective: Objective {
            model,
            scale: scalar(scale),
            offset: scalar(offset),
        },
        start: start.into_iter().map(scalar).collect(),
    };
    let a = absolute_floor::<F>().to_f64().unwrap();
    vec![
        case("unit_exact", Model::Unit, 1.0, 0.0, vec![0.0, 0.0]),
        case("unit_near_below", Model::Unit, 1.0, 0.0, vec![a / 2.0, 0.0]),
        case("unit_near_above", Model::Unit, 1.0, 0.0, vec![2.0 * a, 0.0]),
        case("diagonal_32", Model::Diagonal, 1.0, 0.0, vec![1.0; 32]),
        case(
            "large_initial_gradient",
            Model::IllConditioned,
            1.0,
            0.0,
            vec![1.0, 1.0],
        ),
        case("rosenbrock", Model::Rosenbrock, 1.0, 0.0, vec![-1.2, 1.0]),
        case(
            "rosenbrock_scaled_down",
            Model::Rosenbrock,
            1.0 / 1024.0,
            0.0,
            vec![-1.2, 1.0],
        ),
        case(
            "rosenbrock_scaled_up",
            Model::Rosenbrock,
            1024.0,
            0.0,
            vec![-1.2, 1.0],
        ),
        case(
            "rosenbrock_shifted",
            Model::Rosenbrock,
            1.0,
            1024.0,
            vec![-1.2, 1.0],
        ),
    ]
}

fn executor<F, So>(
    case: &Case<F>,
    solver: So,
) -> Executor<Objective<F>, Progress<F>, So>
where
    F: Scalar,
    So: Solver<Objective<F>, Progress<F>, Error = Infallible>,
{
    Executor::new(case.objective, solver, Progress::new(case.start.clone()))
        .max_iter(MAX_ITER)
        .max_evaluations(EvaluationKind::Cost, MAX_EVALUATIONS)
        .max_evaluations(EvaluationKind::Gradient, MAX_EVALUATIONS)
}

#[derive(Debug, PartialEq)]
struct Boundary<F> {
    x: Vec<F>,
    cost: F,
    gradient: Vec<F>,
    iter: u64,
    counts: EvalCounts,
}

fn boundary<F: Scalar>(
    state: &Progress<F>,
    counts: &EvalCounts,
) -> Boundary<F> {
    let (x, cost, gradient) = state.current().unwrap();
    Boundary {
        x: x.clone(),
        cost,
        gradient: gradient.clone(),
        iter: state.iter(),
        counts: *counts,
    }
}

struct Trace<F: Scalar> {
    boundaries: Vec<Boundary<F>>,
    final_point: Boundary<F>,
    report: TerminationReport<F>,
}

fn trace<F, So>(case: &Case<F>, solver: So) -> Trace<F>
where
    F: Scalar,
    So: Solver<Objective<F>, Progress<F>, Error = Infallible>,
{
    let mut stepper = executor(case, solver).into_stepper().unwrap();
    let mut boundaries = vec![boundary(stepper.state(), stepper.counts())];
    let report = loop {
        match stepper.step().unwrap() {
            StepOutcome::Continue => {
                boundaries.push(boundary(stepper.state(), stepper.counts()))
            }
            StepOutcome::Stopped(report) => break report,
        }
    };
    Trace {
        boundaries,
        final_point: boundary(stepper.state(), stepper.counts()),
        report,
    }
}

struct Quality {
    gap: f64,
    stationarity: f64,
    parameter_error: f64,
}

fn quality<F: Scalar>(model: Model, x: &[F]) -> Quality {
    let x: Vec<_> = x.iter().map(|v| v.to_f64().unwrap()).collect();
    let optimum = model.optimum();
    let parameter_error = x
        .iter()
        .map(|v| v - optimum)
        .collect::<Vec<_>>()
        .norm_infinity()
        / optimum.abs().max(1.0);
    let (gap, stationarity) = match model {
        Model::Rosenbrock => {
            let mut gradient = [0.0; 2];
            basin::problems::rosenbrock_gradient(&x, &mut gradient);
            (basin::problems::rosenbrock(&x), gradient.norm_infinity())
        }
        model => (
            Objective {
                model,
                scale: 1.0,
                offset: 0.0,
            }
            .unscaled_cost(&x),
            x.iter()
                .enumerate()
                .map(|(i, &v)| model.curvature::<f64>(i) * v)
                .collect::<Vec<_>>()
                .norm_infinity(),
        ),
    };
    Quality {
        gap,
        stationarity,
        parameter_error,
    }
}

fn write_trace<F: Scalar>(
    precision: &str,
    q: f64,
    case: &Case<F>,
    rule: Rule,
    trace: &Trace<F>,
) {
    let final_point = &trace.final_point;
    let model = case.objective.model;
    let initial_gap = quality(model, &case.start).gap;
    let gap_limit = q * q * initial_gap.max(1.0);
    let meets_target = |quality: &Quality| {
        quality.parameter_error <= q && quality.gap <= gap_limit
    };
    let final_quality = quality(model, &final_point.x);
    let first = trace
        .boundaries
        .iter()
        .find(|point| meets_target(&quality(model, &point.x)));
    let optional =
        |value: Option<u64>| value.map(|v| v.to_string()).unwrap_or_default();
    let mut fields = vec![
        precision.into(),
        case.name.into(),
        rule.name().into(),
        case.start.len().to_string(),
        format!("{:.17e}", case.objective.scale.to_f64().unwrap()),
        format!("{:.17e}", case.objective.offset.to_f64().unwrap()),
        format!("{:?}", trace.report.code()),
        format!("{:?}", trace.report.stage),
        final_point.iter.to_string(),
        final_point.counts.cost_evals.to_string(),
        final_point.counts.gradient_evals.to_string(),
        format!("{:.17e}", final_point.cost.to_f64().unwrap()),
        format!(
            "{:.17e}",
            trace.boundaries[0]
                .gradient
                .norm_infinity()
                .to_f64()
                .unwrap()
        ),
        format!(
            "{:.17e}",
            final_point.gradient.norm_infinity().to_f64().unwrap()
        ),
        format!("{:.17e}", final_quality.gap),
        format!("{:.17e}", final_quality.stationarity),
        format!("{:.17e}", final_quality.parameter_error),
        format!("{q:.17e}"),
        format!("{gap_limit:.17e}"),
        meets_target(&final_quality).to_string(),
        optional(first.map(|point| point.iter)),
        optional(first.map(|point| point.counts.cost_evals)),
        optional(first.map(|point| point.counts.gradient_evals)),
        optional(first.map(|point| {
            final_point.counts.cost_evals - point.counts.cost_evals
        })),
        optional(first.map(|point| {
            final_point.counts.gradient_evals - point.counts.gradient_evals
        })),
    ];
    let evidence = match &trace.report.termination {
        Termination::Converged(convergence) => {
            Some(&convergence.criteria()[0].evidence)
        }
        _ => None,
    };
    fields.extend(match evidence {
        Some(ConvergenceEvidence::UpperBound { value, bound, .. }) => {
            [value, bound].map(|v| format!("{:.17e}", v.to_f64().unwrap()))
        }
        _ => [String::new(), String::new()],
    });
    println!("{}", fields.join(","));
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
            write_trace(precision, q, &case, rule, run);
        }
    }
}

fn elapsed<F: Scalar>(case: &Case<F>, rule: Rule, solves: u32) -> Duration {
    fn batch<F, So>(
        case: &Case<F>,
        solves: u32,
        mut make_solver: impl FnMut() -> So,
    ) -> Duration
    where
        F: Scalar,
        So: Solver<Objective<F>, Progress<F>, Error = Infallible>,
    {
        let start = Instant::now();
        for _ in 0..solves {
            black_box(executor(black_box(case), make_solver()).run().unwrap());
        }
        start.elapsed()
    }
    match rule {
        Rule::Native => batch(case, solves, Bfgs::new),
        _ => batch(case, solves, || WithRule::new(Bfgs::new(), rule)),
    }
}

fn quartiles(mut samples: [f64; SAMPLES]) -> [f64; 3] {
    samples.sort_by(f64::total_cmp);
    [samples[5], samples[10], samples[15]]
}

fn time<F: Scalar>(precision: &str) {
    for case in cases::<F>() {
        // The two absolute checks have identical thresholds in f64.
        let rules: Vec<_> = Rule::ALL
            .into_iter()
            .filter(|&rule| rule == rule.measured_as::<F>())
            .collect();
        let batches: Vec<_> = rules
            .iter()
            .map(|&rule| {
                let mut solves = 1;
                while elapsed(&case, rule, solves) < MIN_BATCH {
                    solves *= 2;
                }
                solves
            })
            .collect();

        let mut timings = vec![[0.0; SAMPLES]; rules.len()];
        for sample in 0..SAMPLES {
            for position in 0..rules.len() {
                let index = (position + sample) % rules.len();
                let solves = batches[index];
                timings[index][sample] =
                    elapsed(&case, rules[index], solves).as_secs_f64() * 1e9
                        / f64::from(solves);
            }
        }
        for (index, &rule) in rules.iter().enumerate() {
            let [q1, median, q3] = quartiles(timings[index]);
            let [ratio_q1, ratio, ratio_q3] =
                quartiles(std::array::from_fn(|i| {
                    timings[index][i] / timings[0][i]
                }));
            let samples = timings[index].map(|ns| format!("{ns:.3}")).join(",");
            println!(
                "{precision},{},{},{},{SAMPLES},{q1:.3},{median:.3},{q3:.3},{ratio_q1:.6},{ratio:.6},{ratio_q3:.6},{samples}",
                case.name,
                rule.name(),
                batches[index]
            );
        }
    }
}

fn main() {
    match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => {
            println!(concat!(
                "precision,case,rule,dimension,objective_scale,objective_offset,stop,stage,",
                "iterations,cost_evals,gradient_evals,cost,initial_gradient_inf,gradient_inf,",
                "unscaled_gap,unscaled_gradient_inf,relative_parameter_error,",
                "parameter_error_limit,unscaled_gap_limit,meets_target,target_iter,",
                "target_cost_evals,target_gradient_evals,cost_evals_after_target,",
                "gradient_evals_after_target,stop_value,stop_bound"
            ));
            diagnose::<f32>("f32", 2e-5);
            diagnose::<f64>("f64", 1e-7);
        }
        [arg] if arg == "--timing" => {
            let samples = (1..=SAMPLES)
                .map(|i| format!("batch_{i:02}_ns"))
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "precision,case,rule,solves_per_batch,batches,q1_ns,median_ns,q3_ns,ratio_q1,ratio_median,ratio_q3,{samples}"
            );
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
