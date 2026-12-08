//! Compare full-step Gauss–Newton through both public Rust executors.

use std::{
    cell::{Cell, RefCell},
    error::Error,
    fs,
    hint::black_box,
    process::{Command, ExitCode},
    time::Instant,
};

use argmin::core::{
    Error as ArgminError, Executor as ArgminExecutor, IterState, Operator,
    OptimizationResult as ArgminResult, State as _,
};
use argmin::solver::gaussnewton::GaussNewton as ArgminGaussNewton;
#[cfg(test)]
use basin::problems::PowellSingular;
use basin::problems::RosenbrockResiduals;
use basin::{
    Executor, GaussNewton, Jacobian, OptimizationResult, PointState, Residual,
};
use competitor_bench::nist::{Nist, datasets};
use nalgebra::{DMatrix, DVector};
use serde::Serialize;

const MAX_ITER: u64 = 100;
const GAP_LIMIT: f64 = 1e-10;
const PARAMETER_LIMIT: f64 = 1e-4;
const SAMPLES: usize = 25;

type Vector = DVector<f64>;
type Matrix = DMatrix<f64>;
type ArgminProgress = IterState<Vector, (), Matrix, (), Vector, f64>;
type ArgminRun<'a> =
    ArgminResult<Problem<'a>, ArgminGaussNewton<f64>, ArgminProgress>;

#[derive(Clone, Copy)]
enum Model<'a> {
    Rosenbrock,
    Nist(&'a Nist),
    #[cfg(test)]
    Powell,
}

impl Model<'_> {
    fn residual(self, x: &Vector) -> Result<Vector, String> {
        match self {
            Self::Rosenbrock => RosenbrockResiduals::<Vector>::new()
                .residual(x)
                .map_err(|never| match never {}),
            Self::Nist(model) => {
                model.residuals(x.as_slice()).map(Vector::from_vec)
            }
            #[cfg(test)]
            Self::Powell => PowellSingular::<Vector>::new()
                .residual(x)
                .map_err(|never| match never {}),
        }
    }

    fn jacobian(self, x: &Vector) -> Result<Matrix, String> {
        match self {
            Self::Rosenbrock => RosenbrockResiduals::<Vector>::new()
                .jacobian(x)
                .map_err(|never| match never {}),
            Self::Nist(model) => {
                let rows = model.jacobian_rows(x.as_slice())?;
                Ok(Matrix::from_fn(rows.len(), x.len(), |i, j| rows[i][j]))
            }
            #[cfg(test)]
            Self::Powell => PowellSingular::<Vector>::new()
                .jacobian(x)
                .map_err(|never| match never {}),
        }
    }
}

struct Case<'a> {
    name: &'static str,
    model: Model<'a>,
    start: Vector,
    solution: Vector,
    reference_rss: f64,
}

impl Case<'_> {
    fn rss_target(&self) -> f64 {
        self.reference_rss + GAP_LIMIT * self.reference_rss.max(1.0)
    }
}

struct Trace {
    started: Instant,
    rss: RefCell<Vec<(u128, Option<f64>)>>,
    jacobians: Cell<u64>,
}

struct Problem<'a> {
    model: Model<'a>,
    trace: Option<&'a Trace>,
}

impl Residual for Problem<'_> {
    type Param = Vector;
    type Output = Vector;
    type Error = String;

    fn residual(&self, x: &Vector) -> Result<Vector, String> {
        let residual = self.model.residual(x);
        if let Some(trace) = self.trace {
            let elapsed_ns = trace.started.elapsed().as_nanos();
            let rss = residual
                .as_ref()
                .ok()
                .map(Vector::norm_squared)
                .filter(|rss| rss.is_finite());
            trace.rss.borrow_mut().push((elapsed_ns, rss));
        }
        residual
    }
}

impl Jacobian for Problem<'_> {
    type Jacobian = Matrix;

    fn jacobian(&self, x: &Vector) -> Result<Matrix, String> {
        if let Some(trace) = self.trace {
            trace.jacobians.set(trace.jacobians.get() + 1);
        }
        self.model.jacobian(x)
    }
}

impl Operator for Problem<'_> {
    type Param = Vector;
    type Output = Vector;

    fn apply(&self, x: &Vector) -> Result<Vector, ArgminError> {
        self.residual(x).map_err(ArgminError::msg)
    }
}

impl argmin::core::Jacobian for Problem<'_> {
    type Param = Vector;
    type Jacobian = Matrix;

    fn jacobian(&self, x: &Vector) -> Result<Matrix, ArgminError> {
        Jacobian::jacobian(self, x).map_err(ArgminError::msg)
    }
}

fn basin_solve(
    case: &Case<'_>,
    trace: Option<&Trace>,
    max_iter: u64,
) -> Result<OptimizationResult<PointState<Vector>>, String> {
    let problem = Problem {
        model: case.model,
        trace,
    };
    Executor::new(
        problem,
        GaussNewton::new().with_absolute_gradient_infinity_tolerance(None),
        PointState::new(case.start.clone()),
    )
    .max_iter(max_iter)
    .target_objective(0.5 * case.rss_target())
    .run()
}

fn argmin_solve<'a>(
    case: &'a Case<'_>,
    trace: Option<&'a Trace>,
    max_iter: u64,
) -> Result<ArgminRun<'a>, ArgminError> {
    let problem = Problem {
        model: case.model,
        trace,
    };
    let solver = ArgminGaussNewton::new().with_tolerance(f64::MIN_POSITIVE)?;
    ArgminExecutor::new(problem, solver)
        .ctrlc(false)
        .configure(|state: ArgminProgress| {
            state
                .param(case.start.clone())
                .max_iters(max_iter)
                .target_cost(case.rss_target().sqrt())
        })
        .run()
}

#[derive(Clone, Copy)]
enum Library {
    Basin,
    Argmin,
}

impl Library {
    fn name(self) -> &'static str {
        match self {
            Self::Basin => "Basin",
            Self::Argmin => "argmin",
        }
    }
}

struct Outcome {
    point: Vector,
    iterations: u64,
    rss: f64,
    residual_calls: u64,
    jacobian_calls: u64,
    stop: String,
}

#[derive(Serialize)]
struct Quality {
    rss: f64,
    parameter_relative_error: f64,
    gradient_inf: f64,
}

#[derive(Serialize)]
struct Timing {
    median_us: f64,
    p25_us: f64,
    p75_us: f64,
}

#[derive(Serialize)]
struct Measurement {
    library: &'static str,
    stop: String,
    iterations: Option<u64>,
    residual_calls: usize,
    jacobian_calls: u64,
    // Preserve the evaluation index of any non-finite callback.
    rss_trace: Vec<(u128, Option<f64>)>,
    quality: Option<Quality>,
    first_target_call: Option<usize>,
    meets_target: bool,
    timing: Option<Timing>,
}

fn verify(case: &Case<'_>, library: Library, max_iter: u64) -> Measurement {
    let trace = Trace {
        started: Instant::now(),
        rss: RefCell::default(),
        jacobians: Cell::default(),
    };
    let result = match library {
        Library::Basin => {
            basin_solve(case, Some(&trace), max_iter).map(|run| Outcome {
                point: run.param().clone(),
                iterations: run.iter(),
                rss: 2.0 * run.current_record().unwrap().cost.unwrap(),
                residual_calls: run.counts.residual_evals,
                jacobian_calls: run.counts.jacobian_evals,
                stop: format!("{:?}", run.report.code()),
            })
        }
        Library::Argmin => argmin_solve(case, Some(&trace), max_iter)
            .map(|run| {
                let state = run.state();
                Outcome {
                    point: state.get_param().unwrap().clone(),
                    iterations: state.get_iter(),
                    rss: state.get_cost().powi(2),
                    residual_calls: run
                        .problem
                        .counts
                        .get("operator_count")
                        .copied()
                        .unwrap_or(0),
                    jacobian_calls: run
                        .problem
                        .counts
                        .get("jacobian_count")
                        .copied()
                        .unwrap_or(0),
                    stop: format!(
                        "{:?}",
                        state.get_termination_reason().unwrap()
                    ),
                }
            })
            .map_err(|error| error.to_string()),
    };
    let rss_trace = trace.rss.into_inner();
    let residual_calls = rss_trace.len();
    let jacobian_calls = trace.jacobians.into_inner();
    let first_target_call = rss_trace
        .iter()
        .position(|&(_, rss)| rss.is_some_and(|rss| rss <= case.rss_target()))
        .map(|index| index + 1);
    let quality = result.as_ref().ok().and_then(|run| {
        assert_eq!(run.residual_calls, residual_calls as u64);
        assert_eq!(run.jacobian_calls, jacobian_calls);
        assert_eq!(run.residual_calls, 1 + run.iterations);
        let residual = case.model.residual(&run.point).ok()?;
        let jacobian = case.model.jacobian(&run.point).ok()?;
        if run
            .point
            .iter()
            .chain(residual.iter())
            .chain(jacobian.iter())
            .any(|x| !x.is_finite())
        {
            return None;
        }
        let rss = residual.norm_squared();
        let gradient_inf = jacobian.tr_mul(&residual).amax();
        if !rss.is_finite() || !gradient_inf.is_finite() {
            return None;
        }
        assert!((rss - run.rss).abs() <= 64.0 * f64::EPSILON * rss.max(1.0));
        assert_eq!(rss_trace.last().unwrap().1, Some(rss));
        let parameter_relative_error = run
            .point
            .iter()
            .zip(&case.solution)
            .map(|(x, reference)| {
                (x - reference).abs() / reference.abs().max(1e-300)
            })
            .fold(0.0, f64::max);
        Some(Quality {
            rss,
            parameter_relative_error,
            gradient_inf,
        })
    });
    let meets_target = first_target_call == Some(residual_calls)
        && quality.as_ref().is_some_and(|q| {
            (q.rss - case.reference_rss).abs()
                <= GAP_LIMIT * case.reference_rss.max(1.0)
                && q.parameter_relative_error <= PARAMETER_LIMIT
        });
    Measurement {
        library: library.name(),
        iterations: result.as_ref().ok().map(|run| run.iterations),
        stop: match result {
            Ok(run) => run.stop,
            Err(error) => format!("Solver error: {error}"),
        },
        residual_calls,
        jacobian_calls,
        rss_trace,
        quality,
        first_target_call,
        meets_target,
        timing: None,
    }
}

fn time_batch(solve: &mut impl FnMut(), count: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..count {
        solve();
    }
    start.elapsed().as_secs_f64() * 1e6 / count as f64
}

fn measure(case: &Case<'_>) -> [Timing; 2] {
    let mut basin = || {
        black_box(basin_solve(black_box(case), None, MAX_ITER).unwrap());
    };
    let mut argmin = || {
        black_box(argmin_solve(black_box(case), None, MAX_ITER).unwrap());
    };
    for _ in 0..5 {
        basin();
        argmin();
    }
    let batch_size = |estimate_us: f64| {
        (10_000.0 / estimate_us).ceil().clamp(1.0, 100_000.0) as usize
    };
    let basin_batch = batch_size(time_batch(&mut basin, 32));
    let argmin_batch = batch_size(time_batch(&mut argmin, 32));
    let mut samples = [[0.0; SAMPLES]; 2];
    for i in 0..SAMPLES {
        if i % 2 == 0 {
            samples[0][i] = time_batch(&mut basin, basin_batch);
            samples[1][i] = time_batch(&mut argmin, argmin_batch);
        } else {
            samples[1][i] = time_batch(&mut argmin, argmin_batch);
            samples[0][i] = time_batch(&mut basin, basin_batch);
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

fn rosenbrock_case() -> Case<'static> {
    Case {
        name: "Rosenbrock",
        model: Model::Rosenbrock,
        start: Vector::from_vec(vec![-1.2, 1.0]),
        solution: Vector::from_vec(vec![1.0, 1.0]),
        reference_rss: 0.0,
    }
}

fn locked_version(package: &str, prefix: &str) -> &'static str {
    let header = format!("\nname = \"{package}\"\nversion = \"");
    include_str!("../../../../Cargo.lock")
        .split("[[package]]")
        .filter_map(|entry| entry.strip_prefix(&header)?.split('"').next())
        .find(|version| version.starts_with(prefix))
        .expect("benchmark dependency must be in Cargo.lock")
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

fn main() -> Result<ExitCode, Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let out = match args.as_slice() {
        [flag] if flag == "--verify-only" => None,
        [flag, path] if flag == "--out" => Some(path),
        _ => {
            return Err(
                "Usage: verify_gauss_newton --verify-only | --out PATH".into(),
            );
        }
    };
    if out.is_some() && (cfg!(debug_assertions) || cfg!(feature = "parallel")) {
        return Err(
            "Measure with a release build using the default features".into()
        );
    }

    let gauss = Nist::new(
        datasets()?
            .into_iter()
            .find(|dataset| dataset.id == "Gauss1")
            .unwrap(),
    );
    let nist_case = |index, name| Case {
        name,
        model: Model::Nist(&gauss),
        start: Vector::from_vec(gauss.dataset.start(index)),
        solution: Vector::from_vec(gauss.dataset.reference_point()),
        reference_rss: gauss.dataset.rss.midpoint,
    };
    let mut comparisons = Vec::new();
    let mut all_passed = true;
    for case in [
        rosenbrock_case(),
        nist_case(0, "Gauss1, start 1"),
        nist_case(1, "Gauss1, start 2"),
    ] {
        let mut results = [Library::Basin, Library::Argmin]
            .map(|library| verify(&case, library, MAX_ITER));
        let passed = results.iter().all(|result| result.meets_target);
        all_passed &= passed;
        if passed && out.is_some() {
            for (result, timing) in results.iter_mut().zip(measure(&case)) {
                result.timing = Some(timing);
            }
        }
        for result in &results {
            println!(
                "{} | {}: {} residual and {} Jacobian calls, {}, target {}",
                case.name,
                result.library,
                result.residual_calls,
                result.jacobian_calls,
                result.stop,
                if result.meets_target { "met" } else { "missed" }
            );
        }
        comparisons.push(serde_json::json!({
            "name": case.name,
            "reference_rss": case.reference_rss,
            "results": results,
        }));
    }
    if let Some(path) = out {
        let data = serde_json::json!({
            "versions": {
                "basin": locked_version("basin", ""),
                "argmin": locked_version("argmin", ""),
                "argmin_math": locked_version("argmin-math", ""),
                "nalgebra": locked_version("nalgebra", "0.34."),
            },
            "environment": {
                "revision": command_output("git", &["rev-parse", "HEAD"])?,
                "dirty": !command_output("git", &["status", "--short"])?.is_empty(),
                "compiler": command_output("rustc", &["--version"])?,
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "cpu": proc_field("/proc/cpuinfo", "model name"),
                "cpu_affinity": proc_field("/proc/self/status", "Cpus_allowed_list"),
                "threads": 1,
            },
            "samples": SAMPLES,
            "relative_gap_target": GAP_LIMIT,
            "comparisons": comparisons,
        });
        fs::write(path, format!("{}\n", serde_json::to_string_pretty(&data)?))?;
    }
    Ok(if all_passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_full_step_can_increase_rss_and_miss_target() {
        for library in [Library::Basin, Library::Argmin] {
            let run = verify(&rosenbrock_case(), library, 1);
            assert!(!run.meets_target);
            assert_eq!(run.first_target_call, None);
            assert_eq!(run.iterations, Some(1));
            assert_eq!(run.residual_calls, 2);
            assert_eq!(run.jacobian_calls, 1);
            assert!(run.rss_trace[1].0 >= run.rss_trace[0].0);
            assert!(run.rss_trace[1].1.unwrap() > run.rss_trace[0].1.unwrap());
        }
    }

    #[test]
    fn singular_gram_failure_retains_counts() {
        let case = Case {
            name: "Powell singular",
            model: Model::Powell,
            start: Vector::from_vec(vec![1.0, 2.0, 1.0, 1.0]),
            solution: Vector::zeros(4),
            reference_rss: 0.0,
        };
        let basin = verify(&case, Library::Basin, MAX_ITER);
        let argmin = verify(&case, Library::Argmin, MAX_ITER);
        assert_eq!(basin.stop, "SolverFailed");
        assert!(argmin.stop.starts_with("Solver error:"));
        for run in [basin, argmin] {
            assert!(!run.meets_target);
            assert_eq!(run.residual_calls, 1);
            assert_eq!(run.jacobian_calls, 1);
        }
    }
}
