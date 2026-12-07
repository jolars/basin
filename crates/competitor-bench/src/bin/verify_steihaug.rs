//! Compare exact-Hessian trust-region Newton with Steihaug CG in Basin and argmin.

use std::{convert::Infallible, hint::black_box, time::Instant};

use argmin::core::{self as argmin_core, State as _};
use argmin::solver::trustregion::{
    Steihaug as ArgminSteihaug, TrustRegion as ArgminTrustRegion,
};
use basin::problems::{rosenbrock, rosenbrock_gradient};
use basin::{
    CostFunction, Executor, FirstOrderState, Gradient, Hessian,
    OptimizationResult, Solver, Steihaug, TerminationCode, TrustRegion,
};
use nalgebra::{DMatrix, DVector};

const TARGET: f64 = 1e-10;
const PARAMETER_TOLERANCE: f64 = 1e-4;
const FIXED_CG_TOLERANCE: f64 = 1e-9;
const MAX_ITER: u64 = 1_000;
const SAMPLES: usize = 25;
const SOLVES_PER_SAMPLE: usize = 128;

type Vector = DVector<f64>;
type Matrix = DMatrix<f64>;

struct Rosenbrock;

impl CostFunction for Rosenbrock {
    type Param = Vector;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &Vector) -> Result<f64, Infallible> {
        Ok(rosenbrock(x.as_slice()))
    }
}

impl Gradient for Rosenbrock {
    type Gradient = Vector;

    fn gradient(&self, x: &Vector) -> Result<Vector, Infallible> {
        let mut gradient = Vector::zeros(x.len());
        rosenbrock_gradient(x.as_slice(), gradient.as_mut_slice());
        Ok(gradient)
    }
}

impl Hessian for Rosenbrock {
    type Hessian = Matrix;

    fn hessian(&self, x: &Vector) -> Result<Matrix, Infallible> {
        let mut hessian = Matrix::zeros(x.len(), x.len());
        for (i, pair) in x.as_slice().windows(2).enumerate() {
            let (a, b) = (pair[0], pair[1]);
            hessian[(i, i)] += 1200.0 * a * a - 400.0 * b + 2.0;
            hessian[(i + 1, i + 1)] += 200.0;
            hessian[(i, i + 1)] = -400.0 * a;
            hessian[(i + 1, i)] = -400.0 * a;
        }
        Ok(hessian)
    }
}

impl argmin_core::CostFunction for Rosenbrock {
    type Param = Vector;
    type Output = f64;

    fn cost(&self, x: &Vector) -> Result<f64, argmin_core::Error> {
        Ok(CostFunction::cost(self, x).unwrap())
    }
}

impl argmin_core::Gradient for Rosenbrock {
    type Param = Vector;
    type Gradient = Vector;

    fn gradient(&self, x: &Vector) -> Result<Vector, argmin_core::Error> {
        Ok(Gradient::gradient(self, x).unwrap())
    }
}

impl argmin_core::Hessian for Rosenbrock {
    type Param = Vector;
    type Hessian = Matrix;

    fn hessian(&self, x: &Vector) -> Result<Matrix, argmin_core::Error> {
        Ok(Hessian::hessian(self, x).unwrap())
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
    for _ in 0..5 {
        black_box(basin());
        black_box(argmin());
    }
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
        format!("{median:.2} µs ({p25:.2}–{p75:.2} µs)")
    })
}

fn run_basin(
    start: &Vector,
    solver: impl Solver<Rosenbrock, FirstOrderState<Vector>, Error = Infallible>,
) -> OptimizationResult<FirstOrderState<Vector>> {
    Executor::new(
        Rosenbrock,
        solver,
        FirstOrderState::new(black_box(start).clone()),
    )
    .max_iter(MAX_ITER)
    .target_objective(TARGET)
    .run()
    .unwrap()
}

fn run_case(start: &Vector, verify_only: bool, matched_cg: bool) -> bool {
    let n = start.len();
    let basin = || {
        if matched_cg {
            let strategy = Steihaug::new()
                .with_forcing_parameters(FIXED_CG_TOLERANCE, 0.0);
            run_basin(
                start,
                TrustRegion::with_subproblem(strategy)
                    .with_absolute_gradient_infinity_tolerance(None),
            )
        } else {
            run_basin(
                start,
                TrustRegion::new()
                    .with_absolute_gradient_infinity_tolerance(None),
            )
        }
    };
    let argmin = || {
        let solver = ArgminTrustRegion::new(
            ArgminSteihaug::new()
                .with_epsilon(FIXED_CG_TOLERANCE)
                .unwrap()
                .with_max_iters(n as u64),
        );
        argmin_core::Executor::new(Rosenbrock, solver)
            .configure(|state| {
                state
                    .param(black_box(start).clone())
                    .max_iters(MAX_ITER)
                    .target_cost(TARGET)
            })
            .ctrlc(false)
            .run()
            .unwrap()
    };

    let b = basin();
    let a = argmin();
    let state = a.state();
    let basin_stop = b.report.code();
    let argmin_stop = state.get_termination_reason().unwrap();
    let results = [
        (
            if matched_cg {
                "Basin (fixed CG)"
            } else {
                "Basin"
            },
            b.param(),
            b.current_record().unwrap().cost.unwrap(),
            [
                b.counts.cost_evals,
                b.counts.gradient_evals,
                b.counts.hessian_evals,
            ],
            basin_stop == TerminationCode::TargetCost,
            format!("{basin_stop:?}"),
        ),
        (
            "argmin",
            state.get_param().unwrap(),
            state.get_cost(),
            ["cost_count", "gradient_count", "hessian_count"]
                .map(|key| a.problem.counts[key]),
            *argmin_stop == argmin_core::TerminationReason::TargetCostReached,
            format!("{argmin_stop:?}"),
        ),
    ];
    let mut verified = true;
    let rows =
        results.map(|(solver, point, reported, [f, g, h], target, stop)| {
            let cost = rosenbrock(point.as_slice());
            let error = point.map(|x| x - 1.0).amax();
            eprintln!(
                "{n} variables, {solver}: {stop}, parameter error {error:.3e}"
            );
            verified &= target
                && point.iter().all(|x| x.is_finite())
                && cost == reported
                && cost <= TARGET
                && error <= PARAMETER_TOLERANCE;
            format!("| {n} | {solver} | {f} | {g} | {h} | {cost:.2e} |")
        });
    if verified && !verify_only {
        for (row, time) in rows.iter().zip(measure(&basin, &argmin)) {
            println!("{row} {time} |");
        }
    } else {
        for row in rows {
            println!("{row} — |");
        }
    }
    verified
}

fn main() -> Result<(), &'static str> {
    let mut verify_only = false;
    let mut matched_cg = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--verify-only" => verify_only = true,
            "--matched-cg" => matched_cg = true,
            _ => {
                return Err(
                    "usage: verify_steihaug [--verify-only] [--matched-cg]",
                );
            }
        }
    }
    println!(
        "| Variables | Solver | Objective calls | Gradient calls | Hessian calls | Final objective | Median time (25th–75th percentile) |"
    );
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: |");
    let small = run_case(
        &Vector::from_column_slice(&[-1.2, 1.0]),
        verify_only,
        matched_cg,
    );
    let large = run_case(&Vector::zeros(32), verify_only, matched_cg);
    if small && large {
        Ok(())
    } else {
        Err("a run missed the shared accuracy target")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hessian_matches_gradient_derivative() {
        let x = Vector::from_column_slice(&[-0.8, 1.2, 0.4]);
        let hessian = Rosenbrock.hessian(&x).unwrap();
        let step = 1e-5;
        for i in 0..x.len() {
            let mut plus = x.clone();
            let mut minus = x.clone();
            plus[i] += step;
            minus[i] -= step;
            let difference = (Rosenbrock.gradient(&plus).unwrap()
                - Rosenbrock.gradient(&minus).unwrap())
                / (2.0 * step);
            assert!((hessian.column(i) - difference).amax() < 1e-6);
        }
    }
}
