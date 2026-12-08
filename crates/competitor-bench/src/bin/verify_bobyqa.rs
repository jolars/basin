//! Compare Basin and NLopt BOBYQA on two box-constrained objectives.

use std::cell::{Cell, RefCell};
use std::convert::Infallible;
use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use basin::problems::powell_singular;
use basin::{
    Bobyqa, BoxBounds, ConstraintDescription, ConstraintSet, Constraints,
    CostFunction, EvaluationKind, Executor,
};
use nlopt::{Algorithm, Nlopt, Target};
use serde::Serialize;

const INITIAL_RADIUS: f64 = 0.5;
const FINAL_RADIUS: f64 = 1e-8;
const EVALUATION_BUDGET: u32 = 10_000;
const BOUND_TOLERANCE: f64 = 1e-12;
const SAMPLES: usize = 25;
const PLOT_SAMPLES: usize = 160;

struct Case {
    name: &'static str,
    start: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    cost: fn(&[f64]) -> f64,
    optimum: f64,
    target_gap: f64,
}

fn cases() -> [Case; 2] {
    [
        Case {
            name: "Bounded Powell singular",
            start: [3.0, -1.0, 0.0, 1.0].repeat(5),
            lower: vec![-5.0; 20],
            upper: vec![5.0; 20],
            cost: |x| x.chunks_exact(4).map(powell_singular).sum(),
            optimum: 0.0,
            target_gap: 1e-8,
        },
        Case {
            name: "Rotated quadratic with an active bound",
            start: vec![0.0, 1.0],
            lower: vec![-2.0, -3.0],
            upper: vec![1.0, 2.0],
            // With x[0] <= 1, the first square is at least 3. At
            // (1, 0) the second square vanishes, attaining that bound.
            cost: |x| {
                let a = x[0] - 2.0;
                let b = x[1] + 1.0;
                3.0 * a * a + 2.0 * (a + b).powi(2)
            },
            optimum: 3.0,
            target_gap: 1e-10,
        },
    ]
}

impl Case {
    fn target(&self) -> f64 {
        self.optimum + self.target_gap
    }

    fn violation(&self, x: &[f64]) -> f64 {
        x.iter()
            .zip(self.lower.iter().zip(&self.upper))
            .map(|(&x, (&lo, &hi))| (lo - x).max(x - hi))
            .fold(0.0, f64::max)
    }
}

struct Trace {
    started: Instant,
    best_gaps: Vec<(u128, f64)>,
    max_violation: f64,
    started_at_requested_point: bool,
}

struct Objective<'a> {
    case: &'a Case,
    calls: Cell<u64>,
    trace: Option<&'a RefCell<Trace>>,
}

impl Objective<'_> {
    fn evaluate(&self, x: &[f64]) -> f64 {
        let cost = (self.case.cost)(x);
        self.calls.set(self.calls.get() + 1);
        if let Some(trace) = self.trace {
            let mut trace = trace.borrow_mut();
            let elapsed_ns = trace.started.elapsed().as_nanos();
            if trace.best_gaps.is_empty() {
                trace.started_at_requested_point = x == self.case.start;
            }
            let violation =
                if cost.is_finite() && x.iter().all(|v| v.is_finite()) {
                    self.case.violation(x)
                } else {
                    f64::INFINITY
                };
            trace.max_violation = trace.max_violation.max(violation);
            let best = trace
                .best_gaps
                .last()
                .map_or(f64::INFINITY, |&(_, gap)| gap);
            let next = if violation <= BOUND_TOLERANCE {
                best.min(cost - self.case.optimum)
            } else {
                best
            };
            trace.best_gaps.push((elapsed_ns, next));
        }
        cost
    }
}

impl CostFunction for Objective<'_> {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(self.evaluate(x))
    }
}

impl Constraints for Objective<'_> {
    type Set = ConstraintSet<BoxBounds<Vec<f64>>>;

    fn constraints(
        &self,
    ) -> <Self::Set as ConstraintDescription>::Borrowed<'_> {
        ConstraintSet::new().with_bounds(BoxBounds::new(
            Some(&self.case.lower),
            Some(&self.case.upper),
        ))
    }
}

#[derive(Clone, Copy)]
enum Library {
    Basin,
    Nlopt,
}

impl Library {
    fn name(self) -> &'static str {
        match self {
            Self::Basin => "Basin",
            Self::Nlopt => "NLopt",
        }
    }

    fn solve(self, case: &Case, trace: Option<&RefCell<Trace>>) -> Outcome {
        let objective = Objective {
            case,
            calls: Cell::new(0),
            trace,
        };
        match self {
            Self::Basin => {
                let solver = Bobyqa::new()
                    .with_initial_radius(INITIAL_RADIUS)
                    .with_final_radius(FINAL_RADIUS);
                let result = Executor::from_start(
                    &objective,
                    solver,
                    case.start.clone(),
                )
                .max_iter(u64::MAX)
                .max_evaluations(EvaluationKind::Cost, EVALUATION_BUDGET.into())
                .target_objective(case.target())
                .run()
                .unwrap();
                let best = result.selected_record().expect("BOBYQA incumbent");
                assert_eq!(result.cost_evals(), objective.calls.get());
                Outcome {
                    point: best.param.clone(),
                    cost: best.cost.unwrap(),
                    objective_calls: result.cost_evals(),
                    stop: Stop::Basin(result.report.termination.code()),
                }
            }
            Self::Nlopt => {
                let mut x = case.start.clone();
                let mut opt = Nlopt::new(
                    Algorithm::Bobyqa,
                    x.len(),
                    |x: &[f64], _, objective: &mut &Objective<'_>| {
                        objective.evaluate(x)
                    },
                    Target::Minimize,
                    &objective,
                );
                opt.set_lower_bounds(&case.lower).unwrap();
                opt.set_upper_bounds(&case.upper).unwrap();
                opt.set_initial_step1(INITIAL_RADIUS).unwrap();
                opt.set_xtol_abs1(FINAL_RADIUS).unwrap();
                opt.set_maxeval(EVALUATION_BUDGET).unwrap();
                // NLopt uses a strict comparison. The next f64 makes its
                // target test equivalent to Basin's inclusive comparison.
                opt.set_stopval(case.target().next_up()).unwrap();
                let (stop, cost) = match opt.optimize(&mut x) {
                    Ok((stop, cost)) => (Stop::NloptSuccess(stop), cost),
                    Err((stop, cost)) => (Stop::NloptFailure(stop), cost),
                };
                Outcome {
                    point: x,
                    cost,
                    objective_calls: objective.calls.get(),
                    stop,
                }
            }
        }
    }
}

#[derive(Debug)]
enum Stop {
    Basin(basin::TerminationCode),
    NloptSuccess(nlopt::SuccessState),
    NloptFailure(nlopt::FailState),
}

impl Stop {
    fn name(&self) -> String {
        match self {
            Self::Basin(stop) => format!("{stop:?}"),
            Self::NloptSuccess(stop) => format!("{stop:?}"),
            Self::NloptFailure(stop) => format!("{stop:?}"),
        }
    }
}

#[derive(Debug)]
struct Outcome {
    point: Vec<f64>,
    cost: f64,
    objective_calls: u64,
    stop: Stop,
}

#[derive(Serialize)]
struct Measurement {
    library: &'static str,
    point: Vec<f64>,
    cost: f64,
    objective_calls: u64,
    stop: String,
    bound_violation: f64,
    max_trial_violation: f64,
    points: Vec<(u128, f64)>,
    timing: Option<Timing>,
}

fn verify(case: &Case, library: Library) -> Measurement {
    let untraced = library.solve(case, None);
    let trace = RefCell::new(Trace {
        started: Instant::now(),
        best_gaps: Vec::new(),
        max_violation: 0.0,
        started_at_requested_point: false,
    });
    let outcome = library.solve(case, Some(&trace));
    let stop = outcome.stop.name();
    assert_eq!(stop, untraced.stop.name());
    assert_eq!(outcome.point, untraced.point);
    assert_eq!(outcome.cost, untraced.cost);
    assert_eq!(outcome.objective_calls, untraced.objective_calls);
    let trace = trace.into_inner();
    let violation = case.violation(&outcome.point);
    println!(
        "{} | {}: {stop}; {} calls, objective {:.12e}, bound violation {violation:.1e}",
        case.name,
        library.name(),
        outcome.objective_calls,
        outcome.cost,
    );
    assert_eq!(outcome.cost, (case.cost)(&outcome.point));
    assert!((case.optimum..=case.target()).contains(&outcome.cost));
    assert!(outcome.point.iter().all(|v| v.is_finite()));
    assert!(outcome.objective_calls <= EVALUATION_BUDGET.into());
    assert!(trace.started_at_requested_point);
    assert_eq!(trace.best_gaps.len() as u64, outcome.objective_calls);
    assert!(
        trace.max_violation <= BOUND_TOLERANCE && violation <= BOUND_TOLERANCE
    );
    let last = trace.best_gaps.len() - 1;
    assert_eq!(trace.best_gaps[last].1, outcome.cost - case.optimum);
    let stride = trace.best_gaps.len().div_ceil(PLOT_SAMPLES);
    let points = trace
        .best_gaps
        .into_iter()
        .enumerate()
        .filter(|(i, _)| i % stride == 0 || *i == last)
        .map(|(_, sample)| sample)
        .collect();
    Measurement {
        library: library.name(),
        point: outcome.point,
        cost: outcome.cost,
        objective_calls: outcome.objective_calls,
        stop,
        bound_violation: violation,
        max_trial_violation: trace.max_violation,
        points,
        timing: None,
    }
}

#[derive(Serialize)]
struct Timing {
    median_us: f64,
    p25_us: f64,
    p75_us: f64,
}

fn time_batch(case: &Case, library: Library, count: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..count {
        black_box(library.solve(black_box(case), None));
    }
    start.elapsed().as_secs_f64() * 1e6 / count as f64
}

fn measure(case: &Case, libraries: [Library; 2]) -> [Timing; 2] {
    let counts = libraries.map(|library| {
        let us = time_batch(case, library, 8);
        (5_000.0 / us).ceil().clamp(1.0, 10_000.0) as usize
    });
    let mut samples = [[0.0; SAMPLES]; 2];
    for i in 0..SAMPLES {
        for j in [i % 2, 1 - i % 2] {
            samples[j][i] = time_batch(case, libraries[j], counts[j]);
        }
    }
    samples.map(|mut times| {
        times.sort_unstable_by(f64::total_cmp);
        Timing {
            median_us: times[SAMPLES / 2],
            p25_us: times[SAMPLES / 4],
            p75_us: times[3 * SAMPLES / 4],
        }
    })
}

#[derive(Serialize)]
struct Comparison {
    name: &'static str,
    optimum: f64,
    target_gap: f64,
    results: [Measurement; 2],
}

fn command_output(
    command: &str,
    args: &[&str],
) -> Result<String, Box<dyn Error>> {
    let output = Command::new(command).args(args).output()?;
    if !output.status.success() {
        return Err(format!("{command} {} failed", args.join(" ")).into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

fn proc_field(path: &str, field: &str) -> Option<String> {
    fs::read_to_string(path).ok()?.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        (key.trim() == field).then(|| value.trim().to_owned())
    })
}

fn write_results(
    out: &Path,
    comparisons: &[Comparison],
) -> Result<(), Box<dyn Error>> {
    let data = serde_json::json!({
        "environment": {
            "revision": command_output("git", &["rev-parse", "HEAD"])?,
            "dirty": !command_output("git", &["status", "--short"])?.is_empty(),
            "compiler": command_output("rustc", &["--version"])?,
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "cpu": proc_field("/proc/cpuinfo", "model name"),
            "cpu_affinity": proc_field("/proc/self/status", "Cpus_allowed_list"),
        },
        "initial_radius": INITIAL_RADIUS,
        "final_radius": FINAL_RADIUS,
        "evaluation_budget": EVALUATION_BUDGET,
        "samples": SAMPLES,
        "comparisons": comparisons,
    });
    fs::write(out, format!("{}\n", serde_json::to_string_pretty(&data)?))?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let out = match args.as_slice() {
        [flag] if flag == "--verify-only" => None,
        [flag, path] if flag == "--out" => Some(PathBuf::from(path)),
        _ => {
            return Err(
                "Usage: verify_bobyqa --verify-only | --out PATH".into()
            );
        }
    };
    if out.is_some() && cfg!(debug_assertions) {
        return Err(
            "Build verify_bobyqa with --release to measure solve times".into(),
        );
    }
    let libraries = [Library::Basin, Library::Nlopt];
    let mut comparisons = Vec::new();
    for case in cases() {
        let mut results = libraries.map(|library| verify(&case, library));
        if out.is_some() {
            for (result, timing) in
                results.iter_mut().zip(measure(&case, libraries))
            {
                result.timing = Some(timing);
            }
        }
        comparisons.push(Comparison {
            name: case.name,
            optimum: case.optimum,
            target_gap: case.target_gap,
            results,
        });
    }
    if let Some(out) = out {
        write_results(&out, &comparisons)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_solvers_reach_the_targets_with_feasible_evaluations() {
        for case in cases() {
            for library in [Library::Basin, Library::Nlopt] {
                verify(&case, library);
            }
        }
    }
}
