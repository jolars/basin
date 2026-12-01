//! Matched analytic fixtures, executor budgets, and timing for gradient stopping comparisons.

use std::{
    convert::Infallible,
    hint::black_box,
    time::{Duration, Instant},
};

use basin::{
    ConvergenceEvidence, CostFunction, EvalCounts, EvaluationKind, Executor,
    FirstOrderState, Gradient, NormInfinity, Scalar, Solver, State,
    StepOutcome, Termination, TerminationReport,
};

const MAX_ITER: u64 = 1_000;
const MAX_EVALUATIONS: u64 = 10_000;
const SAMPLES: usize = 21;
const MIN_BATCH: Duration = Duration::from_millis(3);

pub(super) fn scalar<F: Scalar>(value: f64) -> F {
    F::from_f64(value).unwrap()
}

pub(super) fn absolute_floor<F: Scalar>() -> F {
    scalar::<F>(1e-8).max(scalar::<F>(32.0) * F::epsilon())
}

pub(super) type Progress<F> = FirstOrderState<Vec<F>, F>;

#[derive(Clone, Copy)]
pub(super) enum Model {
    Unit,
    Diagonal,
    IllConditioned,
    Rosenbrock,
    #[allow(dead_code, reason = "Used by the trust-region comparison")]
    InconsistentLinear,
}

impl Model {
    pub(super) fn curvature<F: Scalar>(self, index: usize) -> F {
        match self {
            Self::Unit => F::one(),
            Self::Diagonal => F::from_usize(index + 1).unwrap(),
            Self::IllConditioned if index == 0 => scalar(1_048_576.0),
            Self::IllConditioned => F::one(),
            Self::Rosenbrock | Self::InconsistentLinear => unreachable!(),
        }
    }

    fn optimum(self) -> f64 {
        match self {
            Self::Rosenbrock => 1.0,
            Self::InconsistentLinear => 1.0 / 3.0,
            _ => 0.0,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Objective<F> {
    pub(super) model: Model,
    pub(super) scale: F,
    pub(super) offset: F,
}

impl<F: Scalar> Objective<F> {
    fn unscaled_cost(&self, x: &[F]) -> F {
        match self.model {
            Model::Rosenbrock => x
                .windows(2)
                .map(|pair| {
                    let a = pair[1] - pair[0] * pair[0];
                    let b = F::one() - pair[0];
                    scalar::<F>(100.0) * a * a + b * b
                })
                .sum(),
            Model::InconsistentLinear => x
                .iter()
                .map(|&value| {
                    let error = value - F::one();
                    error * error + scalar::<F>(2.0) * value * value
                })
                .sum(),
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
                out.resize(x.len(), F::zero());
                for (i, pair) in x.windows(2).enumerate() {
                    let a = pair[1] - pair[0] * pair[0];
                    let b = F::one() - pair[0];
                    out[i] = out[i]
                        + self.scale
                            * (-scalar::<F>(400.0) * pair[0] * a
                                - scalar::<F>(2.0) * b);
                    out[i + 1] = self.scale * scalar::<F>(200.0) * a;
                }
            }
            Model::InconsistentLinear => out.extend(x.iter().map(|&value| {
                self.scale
                    * (scalar::<F>(2.0) * (value - F::one())
                        + scalar::<F>(4.0) * value)
            })),
            model => out.extend(
                x.iter()
                    .enumerate()
                    .map(|(i, &v)| self.scale * (model.curvature::<F>(i) * v)),
            ),
        }
        Ok(())
    }
}

pub(super) struct Case<F> {
    pub(super) name: &'static str,
    pub(super) objective: Objective<F>,
    pub(super) start: Vec<F>,
    pub(super) extra_evaluation_kinds: &'static [EvaluationKind],
}

impl<F: Scalar> Case<F> {
    pub(super) fn new(
        name: &'static str,
        model: Model,
        scale: f64,
        offset: f64,
        start: Vec<f64>,
    ) -> Self {
        Self {
            name,
            objective: Objective {
                model,
                scale: scalar(scale),
                offset: scalar(offset),
            },
            start: start.into_iter().map(scalar).collect(),
            extra_evaluation_kinds: &[],
        }
    }
}

pub(super) fn cases<F: Scalar>() -> Vec<Case<F>> {
    let case = Case::new;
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

pub(super) fn executor<F, So>(
    case: &Case<F>,
    solver: So,
) -> Executor<Objective<F>, Progress<F>, So>
where
    F: Scalar,
    So: Solver<Objective<F>, Progress<F>, Error = Infallible>,
{
    let mut run = Executor::new(
        case.objective,
        solver,
        Progress::new(case.start.clone()),
    )
    .max_iter(MAX_ITER)
    .max_evaluations(EvaluationKind::Cost, MAX_EVALUATIONS)
    .max_evaluations(EvaluationKind::Gradient, MAX_EVALUATIONS);
    for &kind in case.extra_evaluation_kinds {
        run = run.max_evaluations(kind, MAX_EVALUATIONS);
    }
    run
}

#[derive(Debug, PartialEq)]
pub(super) struct Boundary<F> {
    pub(super) x: Vec<F>,
    pub(super) cost: F,
    pub(super) gradient: Vec<F>,
    pub(super) iter: u64,
    pub(super) counts: EvalCounts,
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

pub(super) struct Trace<F: Scalar> {
    pub(super) boundaries: Vec<Boundary<F>>,
    pub(super) final_point: Boundary<F>,
    pub(super) report: TerminationReport<F>,
}

pub(super) fn trace<F, So>(case: &Case<F>, solver: So) -> Trace<F>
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
    pub(super) gap: f64,
    pub(super) stationarity: f64,
    pub(super) parameter_error: f64,
}

fn quality<F: Scalar>(
    model: Model,
    x: &[F],
    norm: impl Fn(&[f64]) -> f64,
) -> Quality {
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
            let mut gradient = vec![0.0; x.len()];
            basin::problems::rosenbrock_gradient(&x, &mut gradient);
            (basin::problems::rosenbrock(&x), norm(&gradient))
        }
        Model::InconsistentLinear => {
            let errors: Vec<_> = x.iter().map(|v| v - optimum).collect();
            let gap = errors.iter().map(|error| 3.0 * error * error).sum();
            let gradient: Vec<_> =
                errors.iter().map(|error| 6.0 * error).collect();
            (gap, norm(&gradient))
        }
        model => (
            Objective {
                model,
                scale: 1.0,
                offset: 0.0,
            }
            .unscaled_cost(&x),
            norm(
                &x.iter()
                    .enumerate()
                    .map(|(i, &v)| model.curvature::<f64>(i) * v)
                    .collect::<Vec<_>>(),
            ),
        ),
    };
    Quality {
        gap,
        stationarity,
        parameter_error,
    }
}

fn quartiles(mut samples: [f64; SAMPLES]) -> [f64; 3] {
    samples.sort_by(f64::total_cmp);
    [samples[5], samples[10], samples[15]]
}

pub(super) fn time_case<F, R: Copy>(
    prefix: &str,
    case: &Case<F>,
    rules: &[R],
    name: impl Fn(R) -> &'static str,
    elapsed: impl Fn(&Case<F>, R, u32) -> Duration,
) {
    let batches: Vec<_> = rules
        .iter()
        .map(|&rule| {
            let mut solves = 1;
            while elapsed(case, rule, solves) < MIN_BATCH {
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
                elapsed(case, rules[index], solves).as_secs_f64() * 1e9
                    / f64::from(solves);
        }
    }
    for (index, &rule) in rules.iter().enumerate() {
        let [q1, median, q3] = quartiles(timings[index]);
        let [ratio_q1, ratio, ratio_q3] = quartiles(std::array::from_fn(|i| {
            timings[index][i] / timings[0][i]
        }));
        let samples = timings[index].map(|ns| format!("{ns:.3}")).join(",");
        println!(
            "{prefix},{},{},{},{SAMPLES},{q1:.3},{median:.3},{q3:.3},{ratio_q1:.6},{ratio:.6},{ratio_q3:.6},{samples}",
            case.name,
            name(rule),
            batches[index]
        );
    }
}

pub(super) fn timing_header(prefix_columns: &str) {
    let samples = (1..=SAMPLES)
        .map(|i| format!("batch_{i:02}_ns"))
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "{prefix_columns},case,rule,solves_per_batch,batches,q1_ns,median_ns,q3_ns,ratio_q1,ratio_median,ratio_q3,{samples}"
    );
}

pub(super) fn diagnostic_fields<F: Scalar>(
    precision: &str,
    q: f64,
    case: &Case<F>,
    rule: &str,
    trace: &Trace<F>,
    observed_norm: impl Fn(&Vec<F>) -> F,
    audit_norm: impl Fn(&[f64]) -> f64,
) -> Vec<String> {
    let final_point = &trace.final_point;
    let model = case.objective.model;
    let initial_gap = quality(model, &case.start, &audit_norm).gap;
    let gap_limit = q * q * initial_gap.max(1.0);
    let meets_target = |quality: &Quality| {
        quality.parameter_error <= q && quality.gap <= gap_limit
    };
    let final_quality = quality(model, &final_point.x, &audit_norm);
    let first = trace
        .boundaries
        .iter()
        .chain(std::iter::once(final_point))
        .find(|point| meets_target(&quality(model, &point.x, &audit_norm)));
    let optional =
        |value: Option<u64>| value.map(|v| v.to_string()).unwrap_or_default();
    let mut fields = vec![
        precision.into(),
        case.name.into(),
        rule.into(),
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
            observed_norm(&trace.boundaries[0].gradient)
                .to_f64()
                .unwrap()
        ),
        format!(
            "{:.17e}",
            observed_norm(&final_point.gradient).to_f64().unwrap()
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
    fields
}

pub(super) fn diagnostic_columns(norm: &str) -> String {
    let header = concat!(
        "precision,case,rule,dimension,objective_scale,objective_offset,stop,stage,",
        "iterations,cost_evals,gradient_evals,cost,initial_gradient_NORM,gradient_NORM,",
        "unscaled_gap,unscaled_gradient_NORM,relative_parameter_error,",
        "parameter_error_limit,unscaled_gap_limit,meets_target,target_iter,",
        "target_cost_evals,target_gradient_evals,cost_evals_after_target,",
        "gradient_evals_after_target,stop_value,stop_bound"
    );
    header.replace("NORM", norm)
}

pub(super) fn batch<F, So>(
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
