//! Compare Basin and argmin particle swarm at a common evaluation budget.

use std::cell::RefCell;
use std::convert::Infallible;
use std::error::Error;
use std::process::Command;
use std::time::Instant;
use std::{fs, io};

use argmin::core::{Executor as ArgminExecutor, State as ArgminState};
use argmin::solver::particleswarm::{Particle, ParticleSwarm};
use basin::{
    BoxBounds, ConstraintDescription, ConstraintSet, Constraints, CostFunction,
    Executor, GlobalBestPso, PopulationProgress, PsoBoundaryHandling,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::Serialize;

const DIMENSION: usize = 10;
const LOWER: f64 = -5.0;
const UPPER: f64 = 5.0;
const SWARM_SIZE: usize = 32;
const BUDGET: usize = 20_000;
const GENERATIONS: u64 = (BUDGET / SWARM_SIZE - 1) as u64;
const SEEDS: u64 = 32;
const REPETITIONS: usize = 9;
const PLOT_INTERVALS: u128 = 125;

struct Case {
    name: &'static str,
    cost: fn(&[f64]) -> f64,
    target_gap: f64,
}

fn rotated_ellipsoid(x: &[f64]) -> f64 {
    const WEIGHTS: [f64; DIMENSION] = [
        1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1_000.0,
    ];
    // Apply Q = I - 2 v vᵀ / (vᵀ v), with v = (1, …, 10) and vᵀ v = 385.
    let projection = 2.0
        * x.iter()
            .enumerate()
            .map(|(i, x)| (i + 1) as f64 * x)
            .sum::<f64>()
        / 385.0;
    x.iter()
        .zip(WEIGHTS)
        .enumerate()
        .map(|(i, (x, weight))| {
            weight * (x - (i + 1) as f64 * projection).powi(2)
        })
        .sum()
}

const CASES: [Case; 2] = [
    Case {
        name: "Shifted Ackley",
        cost: |x| {
            basin::problems::ackley(&std::array::from_fn::<_, DIMENSION, _>(
                |i| x[i] - 0.37,
            ))
        },
        target_gap: 1e-2,
    },
    Case {
        name: "Rotated ellipsoid",
        cost: rotated_ellipsoid,
        target_gap: 1e-2,
    },
];

struct Trace {
    costs: Vec<f64>,
    batch_times_ns: Vec<u128>,
}

struct Objective<'a> {
    case: &'a Case,
    bounds: (Vec<f64>, Vec<f64>),
    trace: RefCell<Trace>,
    start: Instant,
}

impl Objective<'_> {
    fn evaluate(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), DIMENSION);
        assert!(x.iter().all(|v| (LOWER..=UPPER).contains(v)));
        let cost = (self.case.cost)(x);
        assert!(cost.is_finite());
        let mut trace = self.trace.borrow_mut();
        trace.costs.push(cost);
        if trace.costs.len() % SWARM_SIZE == 0 {
            trace.batch_times_ns.push(self.start.elapsed().as_nanos());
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
            Some(&self.bounds.0),
            Some(&self.bounds.1),
        ))
    }
}

impl argmin::core::CostFunction for &Objective<'_> {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, x: &Vec<f64>) -> Result<f64, argmin::core::Error> {
        Ok(self.evaluate(x))
    }
}

struct Swarm {
    positions: Vec<Vec<f64>>,
    velocities: Vec<Vec<f64>>,
}

impl Swarm {
    fn new(seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let positions: Vec<Vec<f64>> = (0..SWARM_SIZE)
            .map(|_| {
                (0..DIMENSION)
                    .map(|_| rng.random_range(LOWER..UPPER))
                    .collect()
            })
            .collect();
        let velocities = positions
            .iter()
            .map(|position| {
                position
                    .iter()
                    .map(|x| (rng.random_range(LOWER..UPPER) - x) / 2.0)
                    .collect()
            })
            .collect();
        Self {
            positions,
            velocities,
        }
    }
}

fn basin_solve(
    objective: &Objective<'_>,
    swarm: &Swarm,
    seed: u64,
) -> (Vec<f64>, f64) {
    let result = Executor::new(
        objective,
        GlobalBestPso::new(seed)
            .with_inertia(1.0 / (2.0 * 2.0_f64.ln()))
            .with_cognitive(0.5 + 2.0_f64.ln())
            .with_social(0.5 + 2.0_f64.ln())
            .with_boundary_handling(PsoBoundaryHandling::Preserve)
            .with_initial_velocities(Some(swarm.velocities.clone())),
        PopulationProgress::from_population(swarm.positions.clone()),
    )
    .max_iter(GENERATIONS)
    .run()
    .unwrap();
    assert_eq!(result.cost_evals() as usize, BUDGET);
    let best = result.selected_record().expect("Basin PSO incumbent");
    (best.param.clone(), best.cost.unwrap())
}

fn argmin_solve(
    objective: &Objective<'_>,
    swarm: &Swarm,
    seed: u64,
) -> (Vec<f64>, f64) {
    // Argmin expects evaluated particles on a warm start. Charge those calls
    // to the same trace as the calls made through its executor.
    let particles = swarm
        .positions
        .iter()
        .zip(&swarm.velocities)
        .map(|(position, velocity)| {
            Particle::new(
                position.clone(),
                objective.evaluate(position),
                velocity.clone(),
            )
        })
        .collect();
    let solver = ParticleSwarm::new(objective.bounds.clone(), SWARM_SIZE)
        .with_rng_generator(StdRng::seed_from_u64(seed))
        .with_inertia_factor(1.0 / (2.0 * 2.0_f64.ln()))
        .unwrap()
        .with_cognitive_factor(0.5 + 2.0_f64.ln())
        .unwrap()
        .with_social_factor(0.5 + 2.0_f64.ln())
        .unwrap();
    let result = ArgminExecutor::new(objective, solver)
        .configure(|state| state.population(particles).max_iters(GENERATIONS))
        .run()
        .unwrap();
    let best = result
        .state()
        .get_best_param()
        .expect("argmin PSO incumbent");
    (best.position.clone(), best.cost)
}

#[derive(Debug, PartialEq, Serialize)]
struct Trial {
    seed: u64,
    calls_to_target: Option<usize>,
    final_gap: f64,
}

struct Run {
    trial: Trial,
    points: Vec<(u128, f64)>,
}

type Solve = fn(&Objective<'_>, &Swarm, u64) -> (Vec<f64>, f64);

fn measure(case: &Case, swarm: &Swarm, seed: u64, solve: Solve) -> Run {
    let objective = Objective {
        case,
        bounds: (vec![LOWER; DIMENSION], vec![UPPER; DIMENSION]),
        trace: RefCell::new(Trace {
            costs: Vec::with_capacity(BUDGET),
            batch_times_ns: Vec::with_capacity(BUDGET / SWARM_SIZE),
        }),
        start: Instant::now(),
    };
    let (point, claimed_cost) = solve(&objective, swarm, seed + SEEDS);
    let elapsed_ns = objective.start.elapsed().as_nanos();
    let Trace {
        costs,
        batch_times_ns,
    } = objective.trace.into_inner();
    assert_eq!(costs.len(), BUDGET);
    assert_eq!(batch_times_ns.len(), BUDGET / SWARM_SIZE);
    assert!(point.iter().all(|v| (LOWER..=UPPER).contains(v)));
    let verified_cost = (case.cost)(&point);
    let mut best = f64::INFINITY;
    let mut points: Vec<_> = costs
        .chunks_exact(SWARM_SIZE)
        .zip(batch_times_ns)
        .map(|(batch, time_ns)| {
            best = batch.iter().copied().fold(best, f64::min);
            (time_ns, best)
        })
        .collect();
    points.push((elapsed_ns, best));
    let tolerance = 1e-12 * (1.0 + verified_cost.abs());
    assert!((verified_cost - claimed_cost).abs() <= tolerance);
    assert!((verified_cost - best).abs() <= tolerance);
    Run {
        trial: Trial {
            seed,
            calls_to_target: costs
                .iter()
                .position(|&cost| cost <= case.target_gap)
                .map(|index| index + 1),
            final_gap: best,
        },
        points,
    }
}

fn measure_pair(case: &Case, seed: u64) -> [Run; 2] {
    let swarm = Swarm::new(seed);
    let solvers: [Solve; 2] = [basin_solve, argmin_solve];
    let mut warmups = solvers.map(|solve| measure(case, &swarm, seed, solve));
    assert!((warmups[0].points[0].1 - warmups[1].points[0].1).abs() <= 1e-12);

    let mut repetitions = [Vec::new(), Vec::new()];
    for repetition in 0..REPETITIONS {
        let first = (seed as usize + repetition) % 2;
        for i in [first, 1 - first] {
            let run = measure(case, &swarm, seed, solvers[i]);
            assert_eq!(run.trial, warmups[i].trial);
            assert_eq!(run.points.len(), warmups[i].points.len());
            assert!(
                run.points
                    .iter()
                    .zip(&warmups[i].points)
                    .all(|(a, b)| a.1 == b.1)
            );
            repetitions[i].push(run.points);
        }
    }

    for (run, repetitions) in warmups.iter_mut().zip(repetitions) {
        for (index, point) in run.points.iter_mut().enumerate() {
            let mut times = std::array::from_fn::<_, REPETITIONS, _>(|i| {
                repetitions[i][index].0
            });
            times.sort_unstable();
            point.0 = times[REPETITIONS / 2];
        }
    }
    warmups
}

#[derive(Serialize)]
struct Series {
    library: &'static str,
    points: Vec<(u128, f64)>,
    trials: Vec<Trial>,
}

fn summarize(
    library: &'static str,
    runs: Vec<Run>,
    times_ns: &[u128],
) -> Series {
    let mut gaps = Vec::with_capacity(runs.len());
    let mut points = Vec::with_capacity(times_ns.len());
    for &time_ns in times_ns {
        gaps.clear();
        gaps.extend(runs.iter().map(|run| {
            let seen = run.points.partition_point(|point| point.0 <= time_ns);
            run.points[seen - 1].1
        }));
        gaps.sort_unstable_by(f64::total_cmp);
        let middle = gaps.len() / 2;
        let median = (gaps[middle - 1] + gaps[middle]) / 2.0;
        points.push((time_ns, median));
    }
    Series {
        library,
        points,
        trials: runs.into_iter().map(|run| run.trial).collect(),
    }
}

#[derive(Serialize)]
struct Comparison {
    name: &'static str,
    target_gap: f64,
    results: [Series; 2],
}

fn compare(case: &Case) -> Comparison {
    let (basin, argmin): (Vec<_>, Vec<_>) = (0..SEEDS)
        .map(|seed| {
            let [basin, argmin] = measure_pair(case, seed);
            (basin, argmin)
        })
        .unzip();
    let runs = basin.iter().chain(&argmin);
    // Sample at shared times once every run has evaluated its initial swarm.
    let start = runs.clone().map(|run| run.points[0].0).max().unwrap();
    let end = runs.map(|run| run.points.last().unwrap().0).max().unwrap();
    let times_ns: Vec<_> = (0..=PLOT_INTERVALS)
        .map(|i| start + (end - start) * i / PLOT_INTERVALS)
        .collect();
    Comparison {
        name: case.name,
        target_gap: case.target_gap,
        results: [
            summarize("Basin", basin, &times_ns),
            summarize("argmin", argmin, &times_ns),
        ],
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
    dimension: usize,
    swarm_size: usize,
    budget: usize,
    repetitions: usize,
    environment: serde_json::Value,
    comparisons: [Comparison; 2],
}

fn main() -> Result<(), Box<dyn Error>> {
    let benchmark = Benchmark {
        dimension: DIMENSION,
        swarm_size: SWARM_SIZE,
        budget: BUDGET,
        repetitions: REPETITIONS,
        environment: environment(),
        comparisons: CASES.each_ref().map(compare),
    };
    serde_json::to_writer_pretty(io::stdout().lock(), &benchmark)?;
    println!();
    Ok(())
}
