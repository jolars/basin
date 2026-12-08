//! Compare Basin's log-barrier method and POUNCE's primal-dual interior-point solver.

use std::cell::{Cell, RefCell};
use std::convert::Infallible;
use std::io;
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

use basin::{
    Backtracking, BarrierMethod, Bfgs, Constrained, ConstraintSet,
    CostFunction, DenseMatrix, Executor, Gradient, LinearBlock,
    TerminationCode,
};
use pounce_rs::prelude::{Nlp, Problem};
use serde::Serialize;

const VARIABLES: usize = 64;
const INEQUALITIES: usize = 16;
const ACTIVE: usize = INEQUALITIES / 2;
const MAX_ITERATIONS: i32 = 200;
const REPETITIONS: usize = 21;
const FEASIBILITY_TOL: f64 = 1e-8;
const STATIONARITY_TOL: f64 = 1e-6;
const OBJECTIVE_TOL: f64 = 1e-7;

struct Quadratic {
    weights: [f64; VARIABLES],
    center: [f64; VARIABLES],
    rows: [f64; VARIABLES * INEQUALITIES],
    rhs: [f64; INEQUALITIES],
    matrix: DenseMatrix,
}

impl Quadratic {
    fn new() -> Self {
        // The first 16 normalized rows of a 64 x 64 Hadamard matrix.
        let rows = std::array::from_fn(|i| {
            let (row, column) = (i / VARIABLES, i % VARIABLES);
            if (row & column).count_ones() % 2 == 0 {
                0.125
            } else {
                -0.125
            }
        });
        let weights = std::array::from_fn(|j| 1.0 + (j % 7) as f64 / 8.0);
        // Put the solution at zero, with multiplier one on each active row.
        // This makes grad f(0) + A^T lambda = 0 for the declared constraints.
        let center = std::array::from_fn(|j| {
            (0..ACTIVE).map(|i| rows[i * VARIABLES + j]).sum::<f64>()
                / weights[j]
        });
        let rhs = std::array::from_fn(|i| if i < ACTIVE { 0.0 } else { 1.0 });
        let matrix =
            DenseMatrix::from_row_slice(INEQUALITIES, VARIABLES, &rows);
        Self {
            weights,
            center,
            rows,
            rhs,
            matrix,
        }
    }

    fn start(&self, active_row_value: f64) -> [f64; VARIABLES] {
        std::array::from_fn(|j| {
            active_row_value
                * (0..ACTIVE)
                    .map(|i| self.rows[i * VARIABLES + j])
                    .sum::<f64>()
        })
    }

    fn cost(&self, x: &[f64]) -> f64 {
        x.iter()
            .zip(self.center.iter().zip(&self.weights))
            .map(|(&x, (&center, &weight))| 0.5 * weight * (x - center).powi(2))
            .sum()
    }

    fn gradient(&self, x: &[f64], out: &mut [f64]) {
        for (j, out) in out.iter_mut().enumerate() {
            *out = self.weights[j] * (x[j] - self.center[j]);
        }
    }

    fn constraint_values(&self, x: &[f64], out: &mut [f64]) {
        for (row, out) in self.rows.chunks_exact(VARIABLES).zip(out) {
            *out = row.iter().zip(x).map(|(a, x)| a * x).sum();
        }
    }

    fn accuracy(&self, x: &[f64]) -> Option<Accuracy> {
        if x.len() != VARIABLES || x.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let objective_gap = (self.cost(x) - self.cost(&[0.0; VARIABLES])).abs();
        if !objective_gap.is_finite() {
            return None;
        }

        let mut values = [0.0; INEQUALITIES];
        self.constraint_values(x, &mut values);
        let max_violation = values
            .iter()
            .zip(&self.rhs)
            .map(|(value, bound)| value - bound)
            .fold(0.0, f64::max);

        let mut gradient = [0.0; VARIABLES];
        self.gradient(x, &mut gradient);
        let step =
            std::array::from_fn::<_, VARIABLES, _>(|j| x[j] - gradient[j]);
        self.constraint_values(&step, &mut values);
        for (value, bound) in values.iter_mut().zip(&self.rhs) {
            *value = (*value - bound).max(0.0);
        }
        // With orthonormal rows, projecting y onto Ax <= b subtracts
        // A^T (Ay - b)_+. Apply this to y = x - grad f(x).
        let stationarity = gradient
            .iter()
            .enumerate()
            .map(|(j, g)| {
                let correction = values
                    .iter()
                    .enumerate()
                    .map(|(i, value)| self.rows[i * VARIABLES + j] * value)
                    .sum::<f64>();
                (g + correction).abs()
            })
            .fold(0.0, f64::max);

        Some(Accuracy {
            objective_gap,
            max_violation,
            stationarity,
        })
    }
}

#[derive(Debug, Serialize)]
struct Accuracy {
    objective_gap: f64,
    max_violation: f64,
    stationarity: f64,
}

impl Accuracy {
    fn error_ratio(&self) -> f64 {
        (self.objective_gap / OBJECTIVE_TOL)
            .max(self.max_violation / FEASIBILITY_TOL)
            .max(self.stationarity / STATIONARITY_TOL)
    }

    fn meets_target(&self) -> bool {
        self.error_ratio() <= 1.0
    }
}

struct ObjectiveTrial {
    x: [f64; VARIABLES],
    t_ns: u128,
}

struct Trace {
    started: Instant,
    trials: RefCell<Vec<ObjectiveTrial>>,
    gradient: Cell<u64>,
}

struct Objective {
    problem: Rc<Quadratic>,
    trace: Option<Rc<Trace>>,
}

impl Objective {
    fn cost_at(&self, x: &[f64]) -> f64 {
        let cost = self.problem.cost(x);
        if let Some(trace) = &self.trace {
            trace.trials.borrow_mut().push(ObjectiveTrial {
                x: x.try_into().expect("benchmark parameter dimension"),
                t_ns: trace.started.elapsed().as_nanos(),
            });
        }
        cost
    }

    fn write_gradient(&self, x: &[f64], out: &mut [f64]) {
        if let Some(trace) = &self.trace {
            trace.gradient.set(trace.gradient.get() + 1);
        }
        self.problem.gradient(x, out);
    }
}

impl CostFunction for Objective {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(self.cost_at(x))
    }
}

impl Gradient for Objective {
    type Gradient = Vec<f64>;

    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        let mut out = vec![0.0; VARIABLES];
        self.write_gradient(x, &mut out);
        Ok(out)
    }

    fn gradient_into(
        &self,
        x: &Vec<f64>,
        out: &mut Vec<f64>,
    ) -> Result<(), Infallible> {
        out.resize(VARIABLES, 0.0);
        self.write_gradient(x, out);
        Ok(())
    }
}

impl Problem for Objective {
    fn objective(&self, x: &[f64]) -> f64 {
        self.cost_at(x)
    }

    fn gradient(&self, x: &[f64], out: &mut [f64]) -> bool {
        self.write_gradient(x, out);
        true
    }

    fn n_constraints(&self) -> usize {
        INEQUALITIES
    }

    fn constraints(&self, x: &[f64], out: &mut [f64]) {
        self.problem.constraint_values(x, out);
    }

    fn jacobian(&self, _x: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&self.problem.rows);
        true
    }
}

struct Solve {
    x: Vec<f64>,
    stop: String,
    converged: bool,
}

fn basin(objective: Objective, start: &[f64]) -> Solve {
    let constraints =
        ConstraintSet::new().with_linear_inequalities(LinearBlock::new(
            objective.problem.matrix.clone(),
            objective.problem.rhs.to_vec(),
        ));
    let inner = Bfgs::with_line_search(Backtracking::new())
        .with_absolute_gradient_infinity_tolerance(STATIONARITY_TOL);
    let solver = BarrierMethod::with_inner_solver(inner)
        .with_absolute_duality_gap_tolerance(OBJECTIVE_TOL);
    let result = Executor::from_start(
        Constrained::new(objective, constraints),
        solver,
        start.to_vec(),
    )
    .max_iter(MAX_ITERATIONS as u64)
    .run()
    .unwrap();
    let stop = result.report.code();
    Solve {
        x: result.param().clone(),
        stop: format!("{stop:?}"),
        converged: stop == TerminationCode::SolverConverged,
    }
}

fn pounce(objective: Objective, start: &[f64]) -> Solve {
    let rhs = objective.problem.rhs;
    let result = Nlp::new(objective)
        .x0(start)
        .constraint_bounds(&[f64::NEG_INFINITY; INEQUALITIES], &rhs)
        .option_str("solver_selection", "nlp")
        .option_str("jac_d_constant", "yes")
        .option_num("bound_relax_factor", 0.0)
        .option_num("tol", OBJECTIVE_TOL)
        .option_int("max_iter", MAX_ITERATIONS)
        .option_int("print_level", 0)
        .try_solve()
        .unwrap();
    Solve {
        x: result.x,
        stop: format!("{:?}", result.status),
        converged: result.success,
    }
}

type Solver = fn(Objective, &[f64]) -> Solve;
const SOLVERS: [(&str, Solver); 2] = [("Basin", basin), ("POUNCE", pounce)];

#[derive(Debug, Serialize)]
struct TracePoint {
    call: usize,
    t_ns: u128,
    error: f64,
}

#[derive(Debug, Serialize)]
struct Measurement {
    solver: &'static str,
    stop: String,
    objective_calls: usize,
    gradient_calls: u64,
    accuracy: Option<Accuracy>,
    passed: bool,
    samples_ns: Vec<u128>,
    median_ns: Option<u128>,
    points: Vec<TracePoint>,
}

#[derive(Debug, Serialize)]
struct Case {
    start: &'static str,
    results: [Measurement; 2],
}

fn measure(
    problem: &Rc<Quadratic>,
    start: &[f64],
    (solver, solve): (&'static str, Solver),
) -> Measurement {
    let trace = Rc::new(Trace {
        started: Instant::now(),
        trials: RefCell::default(),
        gradient: Cell::default(),
    });
    let result = solve(
        Objective {
            problem: Rc::clone(problem),
            trace: Some(Rc::clone(&trace)),
        },
        start,
    );
    let finished_ns = trace.started.elapsed().as_nanos();
    let trials = trace.trials.borrow();
    let accuracy = problem.accuracy(&result.x);
    let passed = result.converged
        && accuracy.as_ref().is_some_and(Accuracy::meets_target);

    let mut best = problem.accuracy(start).unwrap().error_ratio();
    let mut points = vec![TracePoint {
        call: 0,
        t_ns: 0,
        error: best,
    }];
    for (i, trial) in trials.iter().enumerate() {
        if let Some(accuracy) = problem.accuracy(&trial.x) {
            let error = accuracy.error_ratio();
            if error < best {
                best = error;
                points.push(TracePoint {
                    call: i + 1,
                    t_ns: trial.t_ns,
                    error,
                });
            }
        }
    }
    if let Some(accuracy) = &accuracy {
        best = best.min(accuracy.error_ratio());
    }
    points.push(TracePoint {
        call: trials.len(),
        t_ns: finished_ns,
        error: best,
    });

    Measurement {
        solver,
        stop: result.stop,
        objective_calls: trials.len(),
        gradient_calls: trace.gradient.get(),
        accuracy,
        passed,
        samples_ns: Vec::new(),
        median_ns: None,
        points,
    }
}

fn time_case(problem: &Rc<Quadratic>, start: &[f64], case: &mut Case) {
    let mut point_times = case.results.each_ref().map(|result| {
        result
            .points
            .iter()
            .map(|_| Vec::with_capacity(REPETITIONS))
            .collect::<Vec<_>>()
    });

    for repetition in 0..REPETITIONS {
        for offset in 0..SOLVERS.len() {
            let index = (repetition + offset) % SOLVERS.len();
            let measurement = &mut case.results[index];
            let clock = Instant::now();
            let result = SOLVERS[index].1(
                Objective {
                    problem: Rc::clone(problem),
                    trace: None,
                },
                start,
            );
            let elapsed = clock.elapsed().as_nanos();
            assert!(
                result.converged
                    && problem
                        .accuracy(&result.x)
                        .is_some_and(|a| a.meets_target()),
                "{}, {}: {}",
                case.start,
                measurement.solver,
                result.stop,
            );
            measurement.samples_ns.push(elapsed);

            let repeat = measure(problem, start, SOLVERS[index]);
            assert!(repeat.passed);
            assert_eq!(repeat.objective_calls, measurement.objective_calls);
            assert_eq!(repeat.gradient_calls, measurement.gradient_calls);
            assert_eq!(repeat.points.len(), measurement.points.len());
            for ((point, sample), observed) in measurement
                .points
                .iter()
                .zip(&mut point_times[index])
                .zip(repeat.points)
            {
                assert_eq!(
                    (point.call, point.error),
                    (observed.call, observed.error)
                );
                sample.push(observed.t_ns);
            }
        }
    }
    for (result, times) in case.results.iter_mut().zip(point_times) {
        result.median_ns = Some(median(&mut result.samples_ns.clone()));
        for (point, mut samples) in result.points.iter_mut().zip(times) {
            point.t_ns = median(&mut samples);
        }
    }
}

fn median(samples: &mut [u128]) -> u128 {
    *samples.select_nth_unstable(samples.len() / 2).1
}

fn benchmark(timing: bool) -> [Case; 2] {
    let problem = Rc::new(Quadratic::new());
    [("strictly feasible", -0.25), ("infeasible", 0.25)].map(
        |(start_label, active_row_value)| {
            let start = problem.start(active_row_value);
            let mut case = Case {
                start: start_label,
                results: SOLVERS
                    .map(|solver| measure(&problem, &start, solver)),
            };
            if timing && case.results.iter().all(|result| result.passed) {
                time_case(&problem, &start, &mut case);
            }
            case
        },
    )
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let timing = match args.as_slice() {
        [] => true,
        [arg] if arg == "--verify-only" => false,
        _ => {
            eprintln!("Usage: verify_barrier_method [--verify-only]");
            return ExitCode::FAILURE;
        }
    };
    let cases = benchmark(timing);
    serde_json::to_writer_pretty(io::stdout().lock(), &cases).unwrap();
    println!();
    if cases
        .iter()
        .flat_map(|case| &case.results)
        .all(|result| result.passed)
    {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_and_starts_have_the_expected_accuracy() {
        let problem = Quadratic::new();
        assert!(problem.accuracy(&[0.0; VARIABLES]).unwrap().meets_target());
        let mut values = [0.0; INEQUALITIES];
        problem.constraint_values(&problem.start(-0.25), &mut values);
        assert!(
            values
                .iter()
                .zip(&problem.rhs)
                .all(|(value, bound)| value < bound)
        );
        problem.constraint_values(&problem.start(0.25), &mut values);
        assert!(
            values
                .iter()
                .zip(&problem.rhs)
                .any(|(value, bound)| value > bound)
        );
    }

    #[test]
    fn both_solvers_reach_the_target_from_both_starts() {
        for case in benchmark(false) {
            for result in case.results {
                assert!(result.passed, "{}: {result:?}", case.start);
                assert!(
                    result.objective_calls > 1 && result.gradient_calls > 1
                );
                let first = result.points.first().unwrap();
                let last = result.points.last().unwrap();
                assert_eq!((first.t_ns, first.call), (0, 0));
                assert_eq!(last.call, result.objective_calls);
                assert!(first.error > 1.0 && last.error <= 1.0);
                assert!(result.points.windows(2).all(|pair| {
                    pair[0].t_ns <= pair[1].t_ns
                        && pair[0].call <= pair[1].call
                        && pair[0].error >= pair[1].error
                }));
            }
        }
    }
}
