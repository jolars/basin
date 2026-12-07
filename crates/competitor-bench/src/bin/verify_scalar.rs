//! Compare scalar Brent and golden-section methods with argmin.

use std::{convert::Infallible, hint::black_box, time::Instant};

use argmin::core::{self as argmin_core, State as _};
use argmin::solver::brent::{BrentOpt, BrentRoot as ArgminBrentRoot};
use argmin::solver::goldensectionsearch::GoldenSectionSearch;
use basin::{
    BoxBounds, Brent, BrentRoot, ConstraintDescription, ConstraintSet,
    ConstraintSolveError, Constraints, CostFunction, Executor, GoldenSection,
    OptimizationResult, PointState, RootResult, Solver, TerminationCode,
};

const MAX_ITER: u64 = 200;
const MIN_ABSOLUTE: f64 = 1e-12;
const ROOT_ABSOLUTE: f64 = 1e-12;
const ROOT_RELATIVE: f64 = 4.0 * f64::EPSILON;
const SAMPLES: usize = 25;
const SOLVES_PER_SAMPLE: usize = 4_096;

#[derive(Clone, Copy)]
struct ScalarProblem {
    function: fn(f64) -> f64,
    lower: f64,
    upper: f64,
}

impl ScalarProblem {
    fn seed(self) -> f64 {
        self.lower + ((3.0 - 5.0_f64.sqrt()) / 2.0) * (self.upper - self.lower)
    }
}

impl Constraints for ScalarProblem {
    type Set = ConstraintSet<BoxBounds<f64>>;

    fn constraints(
        &self,
    ) -> <Self::Set as ConstraintDescription>::Borrowed<'_> {
        ConstraintSet::new()
            .with_bounds(BoxBounds::new(Some(&self.lower), Some(&self.upper)))
    }
}

impl CostFunction for ScalarProblem {
    type Param = f64;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &f64) -> Result<f64, Infallible> {
        Ok((self.function)(*x))
    }
}

impl argmin_core::CostFunction for ScalarProblem {
    type Param = f64;
    type Output = f64;

    fn cost(&self, x: &f64) -> Result<f64, argmin_core::Error> {
        Ok((self.function)(*x))
    }
}

struct Case {
    name: &'static str,
    problem: ScalarProblem,
    exact: f64,
    position_limit: f64,
    value_limit: f64,
}

struct Run {
    point: f64,
    value: f64,
    calls: u64,
    converged: bool,
    stop: String,
}

type MinState = PointState<f64, f64>;
type ArgminState = argmin_core::IterState<f64, (), (), (), (), f64>;
type ArgminResult<S> =
    argmin_core::OptimizationResult<ScalarProblem, S, ArgminState>;

fn run_basin_min(
    problem: ScalarProblem,
    solver: impl Solver<
        ScalarProblem,
        MinState,
        Error = ConstraintSolveError<Infallible>,
    >,
    seed: f64,
) -> OptimizationResult<MinState> {
    Executor::new(problem, solver, PointState::new(seed))
        .max_iter(MAX_ITER)
        .run()
        .unwrap()
}

fn run_basin_root(problem: ScalarProblem) -> RootResult {
    BrentRoot::new(problem.lower, problem.upper)
        .with_absolute_position_tolerance(ROOT_ABSOLUTE)
        .with_relative_position_tolerance(ROOT_RELATIVE)
        .with_max_iter(MAX_ITER)
        .solve(|x| Ok::<_, Infallible>((problem.function)(x)))
        .unwrap()
}

fn run_argmin<S: argmin_core::Solver<ScalarProblem, ArgminState>>(
    problem: ScalarProblem,
    solver: S,
    seed: Option<f64>,
) -> ArgminResult<S> {
    argmin_core::Executor::new(problem, solver)
        .configure(|state| {
            let state = state.max_iters(MAX_ITER);
            match seed {
                Some(seed) => state.param(seed),
                None => state,
            }
        })
        .ctrlc(false)
        .run()
        .unwrap()
}

fn basin_min_summary(result: OptimizationResult<MinState>) -> Run {
    let best = result.selected_record().unwrap();
    let reason = result.report.code();
    Run {
        point: *best.param,
        value: best.cost.unwrap(),
        calls: result.cost_evals(),
        converged: reason == TerminationCode::SolverConverged,
        stop: format!("{reason:?}"),
    }
}

fn basin_root_summary(result: RootResult) -> Run {
    Run {
        point: result.root(),
        value: result.value(),
        calls: result.function_evals(),
        converged: result.converged(),
        stop: format!("{:?}", result.reason()),
    }
}

fn argmin_summary<S>(result: ArgminResult<S>, root: bool) -> Run {
    let state = result.state();
    let reason = state.get_termination_reason().unwrap();
    let (point, value) = if root {
        (state.get_param().unwrap(), state.get_cost())
    } else {
        (state.get_best_param().unwrap(), state.get_best_cost())
    };
    Run {
        point: *point,
        value,
        calls: result.problem.counts["cost_count"],
        converged: *reason == argmin_core::TerminationReason::SolverConverged,
        stop: format!("{reason:?}"),
    }
}

fn time_batch<T>(solve: &impl Fn() -> T) -> f64 {
    let start = Instant::now();
    for _ in 0..SOLVES_PER_SAMPLE {
        black_box(solve());
    }
    start.elapsed().as_secs_f64() * 1e6 / SOLVES_PER_SAMPLE as f64
}

fn measure<B, A>(
    basin: &impl Fn() -> B,
    argmin: &impl Fn() -> A,
) -> [String; 2] {
    time_batch(basin);
    time_batch(argmin);
    let mut basin_samples = [0.0; SAMPLES];
    let mut argmin_samples = [0.0; SAMPLES];
    for (i, (b, a)) in basin_samples
        .iter_mut()
        .zip(&mut argmin_samples)
        .enumerate()
    {
        if i % 2 == 0 {
            *b = time_batch(basin);
            *a = time_batch(argmin);
        } else {
            *a = time_batch(argmin);
            *b = time_batch(basin);
        }
    }
    [basin_samples, argmin_samples].map(|mut samples| {
        samples.sort_unstable_by(f64::total_cmp);
        let [median, p25, p75] =
            [SAMPLES / 2, SAMPLES / 4, 3 * SAMPLES / 4].map(|i| samples[i]);
        format!("{median:.3} ({p25:.3}–{p75:.3})")
    })
}

fn compare<B, A>(
    case: &Case,
    method: &str,
    basin: impl Fn() -> B,
    argmin: impl Fn() -> A,
    summarize_basin: impl FnOnce(B) -> Run,
    summarize_argmin: impl FnOnce(A) -> Run,
    verify_only: bool,
) -> bool {
    let mut verified = true;
    let rows = [
        ("Basin", summarize_basin(basin())),
        ("argmin", summarize_argmin(argmin())),
    ]
    .map(|(library, run)| {
        let position_error = (run.point - case.exact).abs();
        let value_error = (case.problem.function)(run.point).abs();
        let passed = run.converged
            && run.calls > 0
            && (case.problem.lower..=case.problem.upper).contains(&run.point)
            && position_error <= case.position_limit
            && value_error <= case.value_limit
            && value_error == run.value.abs();
        verified &= passed;
        eprintln!(
            "{} / {method} / {library}: {} (verified: {passed})",
            case.name, run.stop,
        );
        format!(
            "| {} | {method} | {library} | {} | {position_error:.2e} | {value_error:.2e} |",
            case.name, run.calls,
        )
    });
    let times = if verified && !verify_only {
        measure(&basin, &argmin)
    } else {
        ["—".into(), "—".into()]
    };
    for (row, time) in rows.iter().zip(times) {
        println!("{row} {time} |");
    }
    verified
}

fn main() -> Result<(), &'static str> {
    let mut args = std::env::args().skip(1);
    let verify_only = match (args.next().as_deref(), args.next()) {
        (None, None) => false,
        (Some("--verify-only"), None) => true,
        _ => return Err("usage: verify_scalar [--verify-only]"),
    };
    let minimum_cases = [
        Case {
            name: "Shifted quadratic",
            problem: ScalarProblem {
                function: |x| (x - 2.0).powi(2),
                lower: 0.0,
                upper: 5.0,
            },
            exact: 2.0,
            position_limit: 1e-7,
            value_limit: 1e-14,
        },
        Case {
            name: "Asymmetric quartic",
            problem: ScalarProblem {
                function: |x| {
                    let d = x - 1.25;
                    d * d * (1.0 + d + d * d)
                },
                lower: -1.0,
                upper: 4.0,
            },
            exact: 1.25,
            position_limit: 1e-7,
            value_limit: 1e-14,
        },
    ];
    let root_cases = [
        Case {
            name: "Square root of two",
            problem: ScalarProblem {
                function: |x| x * x - 2.0,
                lower: 0.0,
                upper: 2.0,
            },
            exact: 2.0_f64.sqrt(),
            position_limit: 1e-10,
            value_limit: 1e-10,
        },
        Case {
            name: "Cosine fixed point",
            problem: ScalarProblem {
                function: |x| x.cos() - x,
                lower: 0.0,
                upper: 1.0,
            },
            exact: 0.739_085_133_215_160_7,
            position_limit: 1e-10,
            value_limit: 1e-10,
        },
    ];

    println!(
        "| Problem | Method | Library | Calls | Position error | Objective gap or absolute residual | Median µs (25th–75th percentile) |"
    );
    println!("| --- | --- | --- | ---: | ---: | ---: | ---: |");
    let min_relative = f64::EPSILON.sqrt();
    let mut verified = true;
    for case in &minimum_cases {
        verified &= compare(
            case,
            "Brent minimization",
            || {
                let problem = black_box(case.problem);
                run_basin_min(
                    problem,
                    Brent::new()
                        .with_absolute_position_tolerance(MIN_ABSOLUTE)
                        .with_relative_position_tolerance(min_relative),
                    problem.seed(),
                )
            },
            || {
                let problem = black_box(case.problem);
                run_argmin(
                    problem,
                    BrentOpt::new(problem.lower, problem.upper)
                        .set_tolerance(min_relative, MIN_ABSOLUTE),
                    None,
                )
            },
            basin_min_summary,
            |result| argmin_summary(result, false),
            verify_only,
        );
        verified &= compare(
            case,
            "Golden-section search",
            || {
                let problem = black_box(case.problem);
                run_basin_min(
                    problem,
                    GoldenSection::new()
                        .with_absolute_position_tolerance(MIN_ABSOLUTE)
                        .with_relative_position_tolerance(min_relative),
                    problem.lower,
                )
            },
            || {
                let problem = black_box(case.problem);
                run_argmin(
                    problem,
                    GoldenSectionSearch::new(problem.lower, problem.upper)
                        .unwrap()
                        .with_tolerance(min_relative)
                        .unwrap(),
                    Some(problem.seed()),
                )
            },
            basin_min_summary,
            |result| argmin_summary(result, false),
            verify_only,
        );
    }
    for case in &root_cases {
        verified &= compare(
            case,
            "Brent root finding",
            || run_basin_root(black_box(case.problem)),
            || {
                let problem = black_box(case.problem);
                run_argmin(
                    problem,
                    ArgminBrentRoot::new(
                        problem.lower,
                        problem.upper,
                        ROOT_ABSOLUTE,
                    ),
                    None,
                )
            },
            basin_root_summary,
            |result| argmin_summary(result, true),
            verify_only,
        );
    }
    verified
        .then_some(())
        .ok_or("a run missed the shared accuracy target")
}
