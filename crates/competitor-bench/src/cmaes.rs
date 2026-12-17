//! Standalone active CMA-ES on an ill-conditioned quadratic and multimodal Ackley.
//!
//! The reference is `cmaes` 0.2.2 with explicit negative recombination weights.
//! Both drivers stop at the same best-objective target or evaluation budget.
//! Both refresh eigenpairs every three generations in the published workload.
//! Basin also evaluates each mean; the reference evaluates only the population.

use std::convert::Infallible;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use basin::{
    CmaEs, CostFunction, DenseBackend, Executor, PopulationProgress, Solver,
    StepOutcome, VectorLen,
};

pub mod refresh;

use crate::backend::{Backend, BenchVector};
use crate::convergence::{Run, Summary};
use crate::with_basin_backend;

#[cfg(not(feature = "basin-latest"))]
use nalgebra::{DMatrix as BasinMatrix, DVector as BasinVector};
#[cfg(feature = "basin-latest")]
use nalgebra_latest::{DMatrix as BasinMatrix, DVector as BasinVector};

pub const DIMENSION: usize = 40;
pub const POPULATION: usize = 16;
pub const SIGMA: f64 = 2.0;
pub const TARGET: f64 = 1e-8;
pub const MAX_EVALUATIONS: usize = 100_000;
pub const MAX_GENERATIONS: usize = 10_000;
pub const SEED: u64 = 0;

/// Investigation settings; published traces retain the defaults.
#[derive(Clone, Copy, Debug)]
pub struct Configuration {
    pub dimension: usize,
    pub eigen_update_period: u64,
    /// A fixed amount of work, with the objective target disabled.
    pub generations: Option<usize>,
}

impl Default for Configuration {
    fn default() -> Self {
        Self {
            dimension: DIMENSION,
            eigen_update_period: 3,
            generations: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Case {
    RotatedEllipsoid,
    Ackley,
}

impl Case {
    pub fn name(self) -> &'static str {
        match self {
            Self::RotatedEllipsoid => "rotated_ellipsoid",
            Self::Ackley => "ackley",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Library {
    Basin,
    Reference,
}

impl Library {
    pub fn name(self) -> &'static str {
        match self {
            Self::Basin => "basin",
            Self::Reference => "cmaes",
        }
    }
}

struct Workload {
    case: Case,
    rotation: Vec<Vec<f64>>,
    weights: Vec<f64>,
    calls: AtomicUsize,
}

impl Workload {
    fn new(case: Case, n: usize) -> Self {
        Self::conditioned(case, n, 1e6)
    }

    fn conditioned(case: Case, n: usize, condition: f64) -> Self {
        assert!(n >= 2);
        // An orthonormal DCT-II fixes the dense rotation independently of seeds
        // and library-specific random-number generators.
        let rotation = (0..n)
            .map(|i| {
                let scale = if i == 0 { 1.0 } else { 2.0 };
                (0..n)
                    .map(|j| {
                        (scale / n as f64).sqrt()
                            * (std::f64::consts::PI
                                * i as f64
                                * (j as f64 + 0.5)
                                / n as f64)
                                .cos()
                    })
                    .collect()
            })
            .collect();
        Self {
            case,
            rotation,
            weights: (0..n)
                .map(|i| {
                    10_f64.powf(condition.log10() * i as f64 / (n - 1) as f64)
                })
                .collect(),
            calls: AtomicUsize::new(0),
        }
    }

    fn cost(&self, x: &[f64]) -> f64 {
        match self.case {
            Case::Ackley => basin::problems::ackley(x),
            Case::RotatedEllipsoid => self
                .rotation
                .iter()
                .zip(&self.weights)
                .map(|(row, weight)| {
                    let y = row.iter().zip(x).map(|(q, x)| q * x).sum::<f64>();
                    weight * y * y
                })
                .sum(),
        }
    }

    fn evaluate(&self, x: &[f64]) -> f64 {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.cost(x)
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }
}

impl basin::Constraints for &Workload {
    type Set = basin::NoConstraints;
    fn constraints(&self) -> basin::NoConstraints {
        basin::NoConstraints::EMPTY
    }
}

struct BasinWorkload<'a, V>(&'a Workload, PhantomData<V>);

impl<V: BenchVector> CostFunction for BasinWorkload<'_, V> {
    type Param = V;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &Self::Param) -> Result<f64, Infallible> {
        Ok(self.0.evaluate(x.values()))
    }
}

struct Outcome {
    point: Vec<f64>,
    cost: f64,
    generations: usize,
    status: String,
}

fn basin_solve<V>(
    problem: &Workload,
    seed: u64,
    config: Configuration,
    record: &mut impl FnMut(f64),
) -> Outcome
where
    V: BenchVector + DenseBackend + VectorLen,
    for<'a> CmaEs<V, V::Matrix>:
        Solver<BasinWorkload<'a, V>, PopulationProgress<V>, Error = Infallible>,
{
    let solver = CmaEs::<V, V::Matrix>::new(seed, SIGMA)
        .with_lambda(POPULATION)
        .with_eigen_update_period(config.eigen_update_period)
        .with_absolute_distribution_size_tolerance(None);
    let state = PopulationProgress::from_point(V::from_values(vec![
        3.0;
        problem
            .weights
            .len()
    ]));
    let mut stepper =
        Executor::new(BasinWorkload(problem, PhantomData), solver, state)
            .max_iter(
                (config.generations.unwrap_or(MAX_GENERATIONS) - 1) as u64,
            )
            .into_stepper()
            .unwrap();
    let status = loop {
        let (_, cost) = stepper.state().best().unwrap();
        record(cost);
        if config.generations.is_none() && cost <= TARGET {
            break "TargetReached".into();
        }
        if problem.calls() >= MAX_EVALUATIONS {
            break "EvaluationBudget".into();
        }
        if let StepOutcome::Stopped(report) = stepper.step().unwrap() {
            record(stepper.state().best().unwrap().1);
            break format!("{:?}", report.code());
        }
    };
    assert_eq!(stepper.counts().cost_evals as usize, problem.calls());
    let (point, cost) = stepper.state().best().unwrap();
    Outcome {
        point: point.values().to_vec(),
        cost,
        // Initialization samples the first population before any iteration.
        generations: stepper.iter() as usize + 1,
        status,
    }
}

fn reference_options(n: usize, seed: u64) -> ::cmaes::CMAESOptions {
    ::cmaes::CMAESOptions::new(vec![3.0; n], SIGMA)
        .population_size(POPULATION)
        .weights(::cmaes::Weights::Negative)
        .parallel_update(false)
        .seed(seed)
        .max_function_evals(MAX_EVALUATIONS)
        .max_generations(MAX_GENERATIONS)
        .tol_fun(0.0)
        .tol_fun_rel(0.0)
        .tol_fun_hist(0.0)
        .tol_x(0.0)
        // Keep optional stagnation checks beyond the common safety cap.
        .tol_stagnation(MAX_GENERATIONS + 1)
}

/// The reference's actual refresh cadence for this dimension and population.
pub fn reference_eigen_update_period(n: usize) -> usize {
    reference_options(n, 0)
        .build(|_: &::cmaes::DVector<f64>| 0.0)
        .unwrap()
        .generations_per_eigen_update()
}

fn reference_solve(
    problem: &Workload,
    seed: u64,
    config: Configuration,
    record: &mut impl FnMut(f64),
) -> Outcome {
    let mut solver = reference_options(problem.weights.len(), seed)
        .max_generations(config.generations.unwrap_or(MAX_GENERATIONS))
        .build(|x: &::cmaes::DVector<f64>| problem.evaluate(x.as_slice()))
        .unwrap();
    let status = loop {
        let termination = solver.next();
        let cost = solver
            .overall_best_individual()
            .map_or(f64::NAN, |best| best.value);
        record(cost);
        if let Some(termination) = termination {
            break format!("{:?}", termination.reasons);
        }
        if config.generations.is_none() && cost <= TARGET {
            break "TargetReached".into();
        }
    };
    assert_eq!(solver.function_evals(), problem.calls());
    let best = solver.overall_best_individual();
    Outcome {
        point: best.map_or_else(
            || vec![f64::NAN; problem.weights.len()],
            |best| best.point.as_slice().to_vec(),
        ),
        cost: best.map_or(f64::NAN, |best| best.value),
        generations: solver.generation(),
        status,
    }
}

/// Time one fresh solve; fixture setup and independent verification are untimed.
pub fn run(library: Library, case: Case, seed: u64) -> Run {
    run_logged(library, case, seed, true)
}

pub fn run_logged(
    library: Library,
    case: Case,
    seed: u64,
    tracing: bool,
) -> Run {
    run_configured(library, case, seed, Configuration::default(), tracing)
}

pub fn run_basin(backend: Backend, case: Case, seed: u64) -> Run {
    run_basin_configured(backend, case, seed, Configuration::default(), true)
}

/// Run Basin with an explicit backend and investigation settings.
pub fn run_basin_configured(
    backend: Backend,
    case: Case,
    seed: u64,
    config: Configuration,
    tracing: bool,
) -> Run {
    run_with(Library::Basin, Some(backend), case, seed, config, tracing)
}

/// Run a target solve or a fixed number of generations without publishing data.
pub fn run_configured(
    library: Library,
    case: Case,
    seed: u64,
    config: Configuration,
    tracing: bool,
) -> Run {
    run_with(library, None, case, seed, config, tracing)
}

fn run_with(
    library: Library,
    backend: Option<Backend>,
    case: Case,
    seed: u64,
    config: Configuration,
    tracing: bool,
) -> Run {
    assert!(
        config
            .generations
            .is_none_or(|n| (1..=MAX_GENERATIONS).contains(&n))
    );
    let problem = Workload::new(case, config.dimension);
    let mut points = Vec::new();
    let start = Instant::now();
    let mut record = |cost: f64| {
        if tracing && cost.is_finite() {
            points.push((start.elapsed().as_nanos(), cost));
        }
    };
    let outcome = match (library, backend) {
        (Library::Basin, Some(backend)) => with_basin_backend!(backend, V =>
            basin_solve::<V>(&problem, seed, config, &mut record)),
        (Library::Basin, None) => {
            basin_solve::<BasinVector<f64>>(&problem, seed, config, &mut record)
        }
        (Library::Reference, _) => {
            reference_solve(&problem, seed, config, &mut record)
        }
    };
    let elapsed = start.elapsed().as_nanos();
    if outcome.cost.is_finite() {
        points.push((elapsed, outcome.cost));
    }
    let cost = problem.cost(&outcome.point);
    let verified = outcome.point.iter().all(|x| x.is_finite())
        && cost.is_finite()
        && (0.0..=TARGET).contains(&cost)
        && (cost - outcome.cost).abs() <= 1e-12 * cost.abs().max(1.0);
    Run {
        points,
        violations: Vec::new(),
        summary: Summary {
            point: outcome.point,
            cost,
            violation: 0.0,
            iterations: Some(outcome.generations as u64),
            projected_gradient: None,
            objective_calls: problem.calls(),
            residual_calls: 0,
            jacobian_calls: 0,
            gradient_calls: 0,
            constraint_calls: 0,
            status: outcome.status,
            verified,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotated_fixture_has_the_declared_spectrum_and_minimum() {
        let problem = Workload::new(Case::RotatedEllipsoid, 4);
        assert_eq!(problem.cost(&[0.0; 4]), 0.0);
        for (i, row) in problem.rotation.iter().enumerate() {
            for (j, other) in problem.rotation.iter().enumerate() {
                let dot =
                    row.iter().zip(other).map(|(a, b)| a * b).sum::<f64>();
                assert!((dot - f64::from(i == j)).abs() < 1e-14);
            }
            assert!(
                (problem.cost(row) / problem.weights[i] - 1.0).abs() < 1e-12
            );
        }
        assert_eq!(problem.weights[3] / problem.weights[0], 1e6);
        assert!(problem.cost(&[f64::NAN; 4]).is_nan());
    }

    #[test]
    fn reference_explicitly_uses_active_serial_updates() {
        let options = reference_options(DIMENSION, 42);
        assert!(matches!(options.weights, ::cmaes::Weights::Negative));
        assert!(!options.parallel_update);
        assert_eq!(options.seed, Some(42));
        assert_eq!(options.population_size, POPULATION);
        assert_eq!(options.initial_step_size, SIGMA);
        assert_eq!(
            reference_eigen_update_period(DIMENSION) as u64,
            Configuration::default().eigen_update_period
        );
    }

    #[test]
    fn fixed_work_keeps_the_mean_evaluation_and_generation_accounting() {
        for library in [Library::Basin, Library::Reference] {
            let run = run_configured(
                library,
                Case::Ackley,
                0,
                Configuration {
                    dimension: 8,
                    eigen_update_period: 3,
                    generations: Some(12),
                },
                false,
            );
            assert_eq!(run.summary.iterations, Some(12));
            let evaluations = match library {
                Library::Basin => 17,
                Library::Reference => 16,
            };
            assert_eq!(run.summary.objective_calls, 12 * evaluations);
            assert!(run.summary.point.iter().all(|x| x.is_finite()));
            assert!(run.summary.cost.is_finite());
            assert_ne!(run.summary.status, "TargetReached");
        }
    }

    #[test]
    fn both_drivers_reach_the_target_and_count_all_objective_calls() {
        for case in [Case::RotatedEllipsoid, Case::Ackley] {
            for library in [Library::Basin, Library::Reference] {
                let run = run_configured(
                    library,
                    case,
                    0,
                    Configuration {
                        dimension: 4,
                        // This smaller fixture needs more frequent refreshes
                        // than the published 40-dimensional workload.
                        eigen_update_period: 1,
                        ..Configuration::default()
                    },
                    true,
                );
                assert!(
                    run.summary.verified,
                    "{case:?}/{library:?}: {:?}",
                    run.summary
                );
                let generations = run.summary.iterations.unwrap() as usize;
                let calls_per_generation = match library {
                    Library::Basin => POPULATION + 1,
                    Library::Reference => POPULATION,
                };
                assert_eq!(
                    run.summary.objective_calls,
                    generations * calls_per_generation
                );
                assert!(
                    run.points
                        .windows(2)
                        .all(|p| p[0].0 <= p[1].0 && p[0].1 >= p[1].1)
                );
            }
        }
    }
}
