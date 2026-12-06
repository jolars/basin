//! Compare serial differential evolution at a common objective budget.

use std::convert::Infallible;
use std::process::Command;
use std::sync::Mutex;
use std::time::Instant;
use std::{fs, io};

use basin::problems::{rastrigin, rosenbrock};
use basin::{
    BoxBounds, ConstraintDescription, ConstraintSet, Constraints, CostFunction,
    De, DeCrossover, DeMutation, EvaluationKind, Executor, ObservationEvent,
    ObserverMode, PopulationProgress, State,
};
use optibo::de::{
    Config, Control, Initialization, Mutation, Strategy, minimize_with_callback,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::Serialize;

const POPULATION_SIZE: usize = 40;
const BUDGET: usize = 40_000;
const SEEDS: u64 = 32;
const REPETITIONS: usize = 5;
const PLOT_INTERVALS: u128 = 125;
const MUTATION: f64 = 0.8;
const CROSSOVER: f64 = 0.9;
const TARGET_GAP: f64 = 1e-2;

struct Case {
    name: &'static str,
    dimension: usize,
    bound: f64,
    cost: fn(&[f64]) -> f64,
}

const CASES: [Case; 2] = [
    Case {
        name: "Rastrigin",
        dimension: 5,
        bound: 5.12,
        cost: rastrigin,
    },
    Case {
        name: "Rosenbrock",
        dimension: 10,
        bound: 5.0,
        cost: rosenbrock,
    },
];

impl Case {
    fn initial_population(&self, seed: u64) -> Vec<Vec<f64>> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..POPULATION_SIZE)
            .map(|_| {
                (0..self.dimension)
                    .map(|_| rng.random_range(-self.bound..self.bound))
                    .collect()
            })
            .collect()
    }

    fn check_point(&self, point: &[f64]) {
        assert_eq!(point.len(), self.dimension);
        assert!(point.iter().all(|v| (-self.bound..=self.bound).contains(v)));
    }
}

struct BasinProblem<F> {
    lower: Vec<f64>,
    upper: Vec<f64>,
    cost: F,
}

impl<F: Fn(&[f64]) -> f64> CostFunction for BasinProblem<F> {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, point: &Vec<f64>) -> Result<f64, Infallible> {
        Ok((self.cost)(point))
    }
}

impl<F> Constraints for BasinProblem<F> {
    type Set = ConstraintSet<BoxBounds<Vec<f64>>>;

    fn constraints(
        &self,
    ) -> <Self::Set as ConstraintDescription>::Borrowed<'_> {
        ConstraintSet::new()
            .with_bounds(BoxBounds::new(Some(&self.lower), Some(&self.upper)))
    }
}

#[derive(Clone, Copy, Serialize)]
enum Library {
    Basin,
    #[serde(rename = "optibo")]
    Optibo,
}

#[derive(Debug, PartialEq)]
struct Outcome {
    point: Vec<f64>,
    cost: f64,
    calls: usize,
    stop: String,
}

impl Library {
    fn solve(
        self,
        case: &Case,
        population: &[Vec<f64>],
        seed: u64,
        cost: impl Fn(&[f64]) -> f64 + Sync,
        mut publish: impl FnMut(f64),
    ) -> Outcome {
        match self {
            Self::Basin => {
                let result = Executor::new(
                    BasinProblem {
                        lower: vec![-case.bound; case.dimension],
                        upper: vec![case.bound; case.dimension],
                        cost,
                    },
                    De::new(seed)
                        .with_pop_size(POPULATION_SIZE)
                        .with_mutation(DeMutation::Rand1)
                        .with_crossover(DeCrossover::Binomial)
                        .with_f(MUTATION)
                        .with_cr(CROSSOVER),
                    PopulationProgress::from_population(population.to_vec()),
                )
                .max_evaluations(EvaluationKind::Cost, BUDGET as u64)
                .into_scoped()
                .observe_solver(
                    |state, _, event| {
                        if matches!(
                            event,
                            ObservationEvent::Init | ObservationEvent::Iter
                        ) {
                            publish(
                                state.current_record().unwrap().cost.unwrap(),
                            );
                        }
                    },
                    ObserverMode::Always,
                )
                .run()
                .unwrap();
                let best = result.selected_record().expect("Basin incumbent");
                Outcome {
                    point: best.param.clone(),
                    cost: best.cost.unwrap(),
                    calls: result.cost_evals() as usize,
                    stop: format!("{:?}", result.report.termination.code()),
                }
            }
            Self::Optibo => {
                let result = minimize_with_callback(
                    &vec![(-case.bound, case.bound); case.dimension],
                    &Config {
                        strategy: Strategy::Rand1Bin,
                        population_size: POPULATION_SIZE,
                        max_generations: BUDGET / POPULATION_SIZE - 1,
                        max_evaluations: BUDGET,
                        mutation: Mutation::Fixed(MUTATION),
                        crossover: CROSSOVER,
                        tol: 0.0,
                        atol: 0.0,
                        seed,
                        init: Initialization::Population(population.to_vec()),
                        initial_guess: None,
                        parallel: false,
                    },
                    cost,
                    |progress| {
                        publish(progress.fun);
                        Control::Continue
                    },
                )
                .unwrap();
                Outcome {
                    point: result.x,
                    cost: result.fun,
                    calls: result.evaluations,
                    stop: format!("{:?}", result.termination),
                }
            }
        }
    }
}

#[derive(Serialize)]
struct Trial {
    seed: u64,
    calls: usize,
    stop: String,
    calls_to_target: Option<usize>,
    final_gap: f64,
}

fn traced_solve(
    library: Library,
    case: &Case,
    population: &[Vec<f64>],
    seed: u64,
) -> (Outcome, Vec<f64>) {
    let costs = Mutex::new(Vec::with_capacity(BUDGET));
    let outcome = library.solve(
        case,
        population,
        seed + SEEDS,
        |point| {
            case.check_point(point);
            let cost = (case.cost)(point);
            assert!(cost.is_finite());
            let mut costs = costs.lock().unwrap();
            if let Some(initial) = population.get(costs.len()) {
                assert_eq!(point, initial);
            }
            costs.push(cost);
            cost
        },
        |_| {},
    );
    let costs = costs.into_inner().unwrap();
    assert_eq!(outcome.calls, costs.len());
    assert!((POPULATION_SIZE..=BUDGET).contains(&outcome.calls));
    assert_eq!(outcome.calls % POPULATION_SIZE, 0);
    case.check_point(&outcome.point);
    assert_eq!(outcome.cost, (case.cost)(&outcome.point));
    assert_eq!(
        outcome.cost,
        costs.iter().copied().fold(f64::INFINITY, f64::min)
    );
    (outcome, costs)
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    values.sort_unstable_by(f64::total_cmp);
    let middle = values.len() / 2;
    let upper = *values.get(middle)?;
    Some(if values.len() % 2 == 0 {
        values[middle - 1].midpoint(upper)
    } else {
        upper
    })
}

#[derive(Serialize)]
struct Series {
    library: Library,
    points: Vec<(u128, f64)>,
    target_hits: usize,
    median_calls_to_target: Option<f64>,
    median_final_gap: f64,
    trials: Vec<Trial>,
}

#[derive(Serialize)]
struct Comparison {
    name: &'static str,
    dimension: usize,
    bound: f64,
    results: [Series; 2],
}

fn compare(case: &Case) -> Comparison {
    let libraries = [Library::Basin, Library::Optibo];
    let mut trials = [Vec::new(), Vec::new()];
    let mut runs = [Vec::new(), Vec::new()];
    for seed in 0..SEEDS {
        let population = case.initial_population(seed);
        let traced = libraries
            .map(|library| traced_solve(library, case, &population, seed));
        assert_eq!(
            traced[0].1[..POPULATION_SIZE],
            traced[1].1[..POPULATION_SIZE]
        );
        let expected = traced.each_ref().map(|(_, costs)| {
            costs
                .chunks_exact(POPULATION_SIZE)
                .scan(f64::INFINITY, |best, batch| {
                    *best = batch.iter().copied().fold(*best, f64::min);
                    Some(*best)
                })
                .collect::<Vec<_>>()
        });
        let mut timings = [Vec::new(), Vec::new()];
        for repetition in 0..REPETITIONS {
            let first = (seed as usize + repetition) % 2;
            for index in [first, 1 - first] {
                let mut points = Vec::with_capacity(expected[index].len());
                let start = Instant::now();
                let outcome = libraries[index].solve(
                    case,
                    &population,
                    seed + SEEDS,
                    case.cost,
                    |gap| points.push((start.elapsed().as_nanos(), gap)),
                );
                assert_eq!(outcome, traced[index].0);
                assert!(
                    points
                        .iter()
                        .map(|&(_, gap)| gap)
                        .eq(expected[index].iter().copied())
                );
                timings[index].push(points);
            }
        }
        for (index, (outcome, costs)) in traced.into_iter().enumerate() {
            trials[index].push(Trial {
                seed,
                calls: outcome.calls,
                stop: outcome.stop,
                calls_to_target: costs
                    .iter()
                    .position(|&cost| cost <= TARGET_GAP)
                    .map(|i| i + 1),
                final_gap: outcome.cost,
            });
            runs[index].push(
                expected[index]
                    .iter()
                    .enumerate()
                    .map(|(i, &gap)| {
                        let mut times =
                            std::array::from_fn::<_, REPETITIONS, _>(|r| {
                                timings[index][r][i].0
                            });
                        times.sort_unstable();
                        (times[REPETITIONS / 2], gap)
                    })
                    .collect::<Vec<_>>(),
            );
        }
    }
    // Sample both libraries only after every seed has an initialized incumbent.
    let all_runs = runs.iter().flatten();
    let start = all_runs.clone().map(|run| run[0].0).max().unwrap();
    let end = all_runs.map(|run| run.last().unwrap().0).max().unwrap();
    let results = std::array::from_fn(|index| {
        let trials = std::mem::take(&mut trials[index]);
        let hits: Vec<_> = trials
            .iter()
            .filter_map(|trial| trial.calls_to_target.map(|calls| calls as f64))
            .collect();
        let points = (0..=PLOT_INTERVALS)
            .map(|i| {
                let elapsed = start + (end - start) * i / PLOT_INTERVALS;
                let gap = median(
                    runs[index]
                        .iter()
                        .map(|run| {
                            let seen = run
                                .partition_point(|&(time, _)| time <= elapsed);
                            run[seen - 1].1
                        })
                        .collect(),
                )
                .unwrap();
                (elapsed, gap)
            })
            .collect();
        Series {
            library: libraries[index],
            points,
            target_hits: hits.len(),
            median_calls_to_target: median(hits),
            median_final_gap: median(
                trials.iter().map(|trial| trial.final_gap).collect(),
            )
            .unwrap(),
            trials,
        }
    });
    Comparison {
        name: case.name,
        dimension: case.dimension,
        bound: case.bound,
        results,
    }
}

fn environment() -> serde_json::Value {
    let command = |name, args: &[&str]| {
        let output = Command::new(name).args(args).output().ok()?;
        output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    let field = |path, key| {
        fs::read_to_string(path).ok()?.lines().find_map(|line| {
            let (field, value) = line.split_once(':')?;
            (field.trim() == key).then(|| value.trim().to_owned())
        })
    };
    serde_json::json!({
        "revision": command("git", &["rev-parse", "HEAD"]),
        "dirty": command("git", &["status", "--short"]).map(|status| !status.is_empty()),
        "compiler": command("rustc", &["--version"]),
        "cpu": field("/proc/cpuinfo", "model name"),
        "cpu_affinity": field("/proc/self/status", "Cpus_allowed_list"),
        "threads": 1,
    })
}

#[derive(Serialize)]
struct Benchmark {
    strategy: &'static str,
    optibo_version: &'static str,
    population_size: usize,
    budget: usize,
    mutation: f64,
    crossover: f64,
    target_gap: f64,
    repetitions: usize,
    environment: serde_json::Value,
    comparisons: [Comparison; CASES.len()],
}

fn main() -> Result<(), serde_json::Error> {
    let benchmark = Benchmark {
        strategy: "DE/rand/1/bin",
        optibo_version: "0.2.0",
        population_size: POPULATION_SIZE,
        budget: BUDGET,
        mutation: MUTATION,
        crossover: CROSSOVER,
        target_gap: TARGET_GAP,
        repetitions: REPETITIONS,
        environment: environment(),
        comparisons: CASES.each_ref().map(compare),
    };
    let mut stdout = io::stdout().lock();
    serde_json::to_writer_pretty(&mut stdout, &benchmark)?;
    println!();
    Ok(())
}
