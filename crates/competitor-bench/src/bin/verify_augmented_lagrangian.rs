//! Compare Basin and NLopt AUGLAG with native L-BFGS inner solves.

use std::cell::{Cell, RefCell};
use std::convert::Infallible;
use std::io;
use std::time::Instant;

use basin::{
    AugmentedLagrangianMethod, Constrained, ConstraintSet, CostFunction,
    DenseMatrix, EvaluationKind, Executor, Gradient, Lbfgs, LinearBlock,
    MatTransposeVecInto, MatVecInto, MatrixFinite, MatrixShape,
};
use nlopt::{Algorithm, Nlopt, Target};
use serde::Serialize;

const N: usize = 64;
const COEFFICIENT: f64 = 0.125;
const RHS: f64 = 6.0;
const HISTORY: usize = 10;
const BUDGET: u32 = 10_000;
const REPETITIONS: usize = 11;
const FEASIBILITY_TOL: f64 = 1e-8;
const STATIONARITY_TOL: f64 = 1e-6;
const OBJECTIVE_TOL: f64 = 1e-6;

fn weight(i: usize) -> f64 {
    1.0 + i as f64 / 4.0
}

fn objective(x: &[f64]) -> f64 {
    x.iter()
        .enumerate()
        .map(|(i, x)| 0.5 * weight(i) * (x - 1.0).powi(2))
        .sum()
}

fn gradient(x: &[f64]) -> impl Iterator<Item = f64> + '_ {
    x.iter().enumerate().map(|(i, x)| weight(i) * (x - 1.0))
}

fn equality(x: &[f64]) -> f64 {
    x.iter().map(|x| COEFFICIENT * x).sum::<f64>() - RHS
}

fn optimum() -> [f64; N] {
    let multiplier = (N as f64 * COEFFICIENT - RHS)
        / (0..N).map(|i| COEFFICIENT.powi(2) / weight(i)).sum::<f64>();
    std::array::from_fn(|i| 1.0 - multiplier * COEFFICIENT / weight(i))
}

#[derive(Serialize)]
struct Accuracy {
    feasibility: f64,
    stationarity: f64,
    objective_gap: f64,
}

impl Accuracy {
    fn at(x: &[f64], cost: f64, optimal_cost: f64) -> Option<Self> {
        if !cost.is_finite() || x.iter().any(|x| !x.is_finite()) {
            return None;
        }
        // The equality row has unit norm. Remove the component of the
        // objective gradient normal to the feasible affine space.
        let normal = gradient(x).map(|g| g * COEFFICIENT).sum::<f64>();
        Some(Self {
            feasibility: equality(x).abs(),
            stationarity: gradient(x)
                .map(|g| (g - normal * COEFFICIENT).abs())
                .fold(0.0, f64::max),
            objective_gap: (cost - optimal_cost).abs(),
        })
    }

    fn error_ratio(&self) -> f64 {
        (self.feasibility / FEASIBILITY_TOL)
            .max(self.stationarity / STATIONARITY_TOL)
            .max(self.objective_gap / OBJECTIVE_TOL)
    }
}

struct Trial {
    x: [f64; N],
    cost: f64,
    t_ns: u128,
}

struct Trace {
    start: Instant,
    trials: RefCell<Vec<Trial>>,
    gradient_calls: Cell<u64>,
    equality_calls: Cell<u64>,
    equality_derivative_calls: Cell<u64>,
}

impl Trace {
    fn new() -> Self {
        Self {
            start: Instant::now(),
            trials: RefCell::default(),
            gradient_calls: Cell::default(),
            equality_calls: Cell::default(),
            equality_derivative_calls: Cell::default(),
        }
    }

    fn objective(&self, x: &[f64]) -> f64 {
        let cost = objective(x);
        self.trials.borrow_mut().push(Trial {
            x: x.try_into().expect("benchmark parameter dimension"),
            cost,
            t_ns: self.start.elapsed().as_nanos(),
        });
        cost
    }

    fn gradient_into(&self, x: &[f64], out: &mut [f64]) {
        self.gradient_calls.set(self.gradient_calls.get() + 1);
        out.iter_mut()
            .zip(gradient(x))
            .for_each(|(out, g)| *out = g);
    }

    fn measurement(
        self,
        library: &'static str,
        stop: String,
        x: &[f64],
        budget: u32,
    ) -> Measurement {
        let optimal_cost = objective(&optimum());
        let trials = self.trials.into_inner();
        let objective_calls = trials.len();
        let end = trials.len().min(budget as usize);
        let mut points = Vec::new();
        let mut best = f64::INFINITY;
        let mut first_target_call = None;
        for (i, trial) in trials[..end].iter().enumerate() {
            let call = i + 1;
            if let Some(accuracy) =
                Accuracy::at(&trial.x, trial.cost, optimal_cost)
            {
                let ratio = accuracy.error_ratio();
                if ratio < best {
                    best = ratio;
                    points.push(TracePoint {
                        call,
                        t_ns: trial.t_ns,
                        error: best,
                    });
                    if best <= 1.0 {
                        first_target_call.get_or_insert(call);
                    }
                }
            }
        }
        if points.last().is_some_and(|point| point.call < end) {
            points.push(TracePoint {
                call: end,
                t_ns: trials[end - 1].t_ns,
                error: best,
            });
        }

        Measurement {
            library,
            stop,
            objective_calls,
            gradient_calls: self.gradient_calls.get(),
            equality_calls: self.equality_calls.get(),
            equality_derivative_calls: self.equality_derivative_calls.get(),
            first_target_call,
            returned: Accuracy::at(x, objective(x), optimal_cost),
            points,
        }
    }
}

struct BasinObjective<'a>(&'a Trace);

impl CostFunction for BasinObjective<'_> {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(self.0.objective(x))
    }
}

impl Gradient for BasinObjective<'_> {
    type Gradient = Vec<f64>;

    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        let mut out = vec![0.0; N];
        self.0.gradient_into(x, &mut out);
        Ok(out)
    }

    fn gradient_into(
        &self,
        x: &Vec<f64>,
        out: &mut Vec<f64>,
    ) -> Result<(), Infallible> {
        out.resize(N, 0.0);
        self.0.gradient_into(x, out);
        Ok(())
    }
}

/// Count the linear residual and transpose products that the Basin adapter
/// performs inside each subproblem and at outer iterations.
struct CountedMatrix<'a> {
    matrix: DenseMatrix,
    trace: &'a Trace,
}

impl MatrixShape for CountedMatrix<'_> {
    fn matrix_rows(&self) -> usize {
        self.matrix.matrix_rows()
    }

    fn matrix_cols(&self) -> usize {
        self.matrix.matrix_cols()
    }
}

impl MatrixFinite for CountedMatrix<'_> {
    fn matrix_is_finite(&self) -> bool {
        self.matrix.matrix_is_finite()
    }
}

impl MatVecInto<Vec<f64>> for CountedMatrix<'_> {
    fn matvec_into(&self, x: &Vec<f64>, out: &mut [f64]) {
        let calls = &self.trace.equality_calls;
        calls.set(calls.get() + 1);
        self.matrix.matvec_into(x, out);
    }
}

impl MatTransposeVecInto<Vec<f64>> for CountedMatrix<'_> {
    fn mat_transpose_vec_into(&self, weights: &[f64], out: &mut Vec<f64>) {
        let calls = &self.trace.equality_derivative_calls;
        calls.set(calls.get() + 1);
        self.matrix.mat_transpose_vec_into(weights, out);
    }
}

#[derive(Serialize)]
struct TracePoint {
    call: usize,
    t_ns: u128,
    error: f64,
}

#[derive(Serialize)]
struct Measurement {
    library: &'static str,
    stop: String,
    objective_calls: usize,
    gradient_calls: u64,
    equality_calls: u64,
    equality_derivative_calls: u64,
    first_target_call: Option<usize>,
    returned: Option<Accuracy>,
    points: Vec<TracePoint>,
}

fn run_basin(budget: u32) -> Measurement {
    let trace = Trace::new();
    let a = CountedMatrix {
        matrix: DenseMatrix::from_row_slice(1, N, &[COEFFICIENT; N]),
        trace: &trace,
    };
    let constraints = ConstraintSet::new()
        .with_linear_equalities(LinearBlock::new(a, vec![RHS]));
    let inner = Lbfgs::new()
        .with_m_capacity(HISTORY)
        .with_absolute_gradient_infinity_tolerance(Some(1e-8));
    let solver = AugmentedLagrangianMethod::with_inner_solver(inner)
        .with_absolute_feasibility_tolerance(Some(FEASIBILITY_TOL));
    let result = Executor::from_start(
        Constrained::new(BasinObjective(&trace), constraints),
        solver,
        vec![0.0; N],
    )
    .max_iter(100)
    .max_evaluations(EvaluationKind::Cost, u64::from(budget))
    .run()
    .unwrap();
    assert_eq!(trace.trials.borrow().len() as u64, result.counts.cost_evals);
    assert_eq!(trace.gradient_calls.get(), result.counts.gradient_evals);
    trace.measurement(
        "Basin",
        format!("{:?}", result.report.code()),
        result.param(),
        budget,
    )
}

fn run_nlopt(budget: u32) -> Measurement {
    let trace = Trace::new();
    let mut x = [0.0; N];
    let stop = {
        let mut outer = Nlopt::new(
            Algorithm::Auglag,
            N,
            |x: &[f64], grad: Option<&mut [f64]>, trace: &mut &Trace| {
                if let Some(out) = grad {
                    trace.gradient_into(x, out);
                }
                trace.objective(x)
            },
            Target::Minimize,
            &trace,
        );
        outer
            .add_equality_constraint(
                |x: &[f64], grad: Option<&mut [f64]>, trace: &mut &Trace| {
                    trace.equality_calls.set(trace.equality_calls.get() + 1);
                    if let Some(out) = grad {
                        out.fill(COEFFICIENT);
                        let calls = &trace.equality_derivative_calls;
                        calls.set(calls.get() + 1);
                    }
                    equality(x)
                },
                &trace,
                FEASIBILITY_TOL,
            )
            .unwrap();
        let mut inner = outer.get_local_optimizer(Algorithm::Lbfgs);
        inner.set_vector_storage(Some(HISTORY)).unwrap();
        outer.set_local_optimizer(inner).unwrap();
        outer.set_maxeval(budget).unwrap();
        outer.set_ftol_abs(OBJECTIVE_TOL).unwrap();
        match outer.optimize(&mut x) {
            Ok((stop, _)) => format!("{stop:?}"),
            Err((stop, _)) => format!("{stop:?}"),
        }
    };
    trace.measurement("NLopt", stop, &x, budget)
}

fn benchmark(run: fn(u32) -> Measurement) -> Measurement {
    let mut result = run(BUDGET);
    let mut samples: Vec<_> = (0..result.points.len())
        .map(|_| Vec::with_capacity(REPETITIONS))
        .collect();
    for _ in 0..REPETITIONS {
        let repeat = run(BUDGET);
        assert_eq!(repeat.objective_calls, result.objective_calls);
        assert_eq!(repeat.points.len(), result.points.len());
        for ((point, sample), observed) in
            result.points.iter().zip(&mut samples).zip(repeat.points)
        {
            assert_eq!(
                (point.call, point.error),
                (observed.call, observed.error)
            );
            sample.push(observed.t_ns);
        }
    }
    for (point, mut sample) in result.points.iter_mut().zip(samples) {
        point.t_ns = *sample.select_nth_unstable(REPETITIONS / 2).1;
    }
    result
}

#[derive(Serialize)]
struct Benchmark {
    objective_budget: u32,
    timing_repetitions: usize,
    results: [Measurement; 2],
}

fn main() -> Result<(), serde_json::Error> {
    serde_json::to_writer_pretty(
        io::stdout().lock(),
        &Benchmark {
            objective_budget: BUDGET,
            timing_repetitions: REPETITIONS,
            results: [benchmark(run_basin), benchmark(run_nlopt)],
        },
    )?;
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_form_solution_satisfies_kkt_conditions() {
        let x = optimum();
        let cost = objective(&x);
        let accuracy = Accuracy::at(&x, cost, cost).unwrap();
        assert!(accuracy.feasibility < 1e-12);
        assert!(accuracy.stationarity < 1e-12);
        assert!(cost < objective(&[0.0; N]));
    }

    #[test]
    fn both_solvers_reach_the_target_and_count_nested_work() {
        for result in [run_basin(BUDGET), run_nlopt(BUDGET)] {
            let first = result.first_target_call.expect(result.library);
            assert!(first <= result.objective_calls.min(BUDGET as usize));
            assert!(result.returned.unwrap().error_ratio() <= 1.0);
            assert!(result.gradient_calls > 1);
            assert!(result.equality_calls >= result.objective_calls as u64);
            assert_eq!(result.equality_derivative_calls, result.gradient_calls);
            assert_eq!(result.points[0].call, 1);
            assert_eq!(
                result.points.last().unwrap().call,
                result.objective_calls.min(BUDGET as usize)
            );
            assert!(result.points.windows(2).all(|p| p[0].error >= p[1].error));
            assert!(result.points.windows(2).all(|p| p[0].t_ns <= p[1].t_ns));
        }
    }

    #[test]
    fn progress_respects_the_budget_and_retains_actual_work() {
        let budget = 2;
        for result in [run_basin(budget), run_nlopt(budget)] {
            assert_eq!(result.first_target_call, None);
            assert_eq!(result.points.last().unwrap().call, budget as usize);
            assert!(result.objective_calls > budget as usize);
        }
    }
}
