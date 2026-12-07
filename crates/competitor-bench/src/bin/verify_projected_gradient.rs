//! Compare the same fixed-step box projection in Basin and Optimization Engine.

use std::cell::{Cell, RefCell};
use std::convert::Infallible;
use std::hint::black_box;
use std::num::NonZeroUsize;
use std::time::Instant;

use basin::{
    BoxBounds, ConstraintDescription, ConstraintSet, Constraints, CostFunction,
    Executor, Gradient, ProjectedGradientDescent, TerminationCode,
};
use optimization_engine::{
    Problem,
    constraints::Rectangle,
    core::ExitStatus,
    fbs::{FBSCache, FBSOptimizer},
};

const N: usize = 1024;
const STEPS: usize = 640;
const STEP_SIZE: f64 = 1.0 / 32.0;
const ACCURACY: f64 = 1e-8;
const REPETITIONS: usize = 21;

struct Quadratic {
    lower: Vec<f64>,
    upper: Vec<f64>,
    center: Vec<f64>,
    weight: Vec<f64>,
}

impl Quadratic {
    fn new() -> Self {
        Self {
            lower: vec![-1.0; N],
            upper: vec![1.0; N],
            center: [-2.0, 0.25, 2.0].into_iter().cycle().take(N).collect(),
            weight: (1..=16).cycle().take(N).map(f64::from).collect(),
        }
    }

    fn cost(&self, x: &[f64]) -> f64 {
        x.iter()
            .zip(&self.center)
            .zip(&self.weight)
            .map(|((&x, &center), &weight)| 0.5 * weight * (x - center).powi(2))
            .sum()
    }

    fn gradient(&self, x: &[f64], out: &mut [f64]) {
        for (i, out) in out.iter_mut().enumerate() {
            *out = self.weight[i] * (x[i] - self.center[i]);
        }
    }

    fn project(&self, i: usize, x: f64) -> f64 {
        x.clamp(self.lower[i], self.upper[i])
    }
}

#[derive(Default)]
struct Callbacks {
    cost_calls: Cell<usize>,
    gradient_calls: Cell<usize>,
    gradient_inputs: Option<RefCell<Vec<Vec<f64>>>>,
}

struct Evaluations<'a> {
    problem: &'a Quadratic,
    callbacks: &'a Callbacks,
}

impl Evaluations<'_> {
    fn cost_at(&self, x: &[f64]) -> f64 {
        let calls = &self.callbacks.cost_calls;
        calls.set(calls.get() + 1);
        self.problem.cost(x)
    }

    fn write_gradient(&self, x: &[f64], out: &mut [f64]) {
        let calls = &self.callbacks.gradient_calls;
        calls.set(calls.get() + 1);
        if let Some(inputs) = &self.callbacks.gradient_inputs {
            inputs.borrow_mut().push(x.to_vec());
        }
        self.problem.gradient(x, out);
    }
}

impl Constraints for Evaluations<'_> {
    type Set = ConstraintSet<BoxBounds<Vec<f64>>>;

    fn constraints(
        &self,
    ) -> <Self::Set as ConstraintDescription>::Borrowed<'_> {
        ConstraintSet::new().with_bounds(BoxBounds::new(
            Some(&self.problem.lower),
            Some(&self.problem.upper),
        ))
    }
}

impl CostFunction for Evaluations<'_> {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(self.cost_at(x))
    }
}

impl Gradient for Evaluations<'_> {
    type Gradient = Vec<f64>;

    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        let mut out = vec![0.0; x.len()];
        self.gradient_into(x, &mut out)?;
        Ok(out)
    }

    fn gradient_into(
        &self,
        x: &Vec<f64>,
        out: &mut Vec<f64>,
    ) -> Result<(), Infallible> {
        out.resize(x.len(), 0.0);
        self.write_gradient(x, out);
        Ok(())
    }

    fn cost_and_gradient_into(
        &self,
        x: &Vec<f64>,
        out: &mut Vec<f64>,
    ) -> Result<f64, Infallible> {
        self.gradient_into(x, out)?;
        self.cost(x)
    }
}

fn basin(evals: Evaluations<'_>) -> Vec<f64> {
    let callbacks = evals.callbacks;
    let solver = ProjectedGradientDescent::new(STEP_SIZE)
        .with_absolute_projected_gradient_tolerance(None::<f64>);
    let result = Executor::from_start(evals, solver, vec![0.0; N])
        .max_iter(STEPS as u64)
        .run()
        .unwrap();
    assert_eq!(result.report.code(), TerminationCode::MaxIter);
    assert_eq!(result.iter(), STEPS as u64);
    assert_eq!(result.cost_evals(), callbacks.cost_calls.get() as u64);
    assert_eq!(
        result.counts.gradient_evals,
        callbacks.gradient_calls.get() as u64
    );
    result.param().clone()
}

fn optimization_engine(evals: Evaluations<'_>) -> Vec<f64> {
    let bounds =
        Rectangle::new(Some(&evals.problem.lower), Some(&evals.problem.upper));
    let problem = Problem::new(
        &bounds,
        |x: &[f64], out: &mut [f64]| {
            evals.write_gradient(x, out);
            Ok(())
        },
        |x: &[f64], out: &mut f64| {
            *out = evals.cost_at(x);
            Ok(())
        },
    );
    let mut cache =
        FBSCache::new(NonZeroUsize::new(N).unwrap(), STEP_SIZE, 0.0);
    let mut x = vec![0.0; N];
    // FBS takes one step before its iteration counter starts.
    let status = FBSOptimizer::new(problem, &mut cache)
        .with_max_iter(STEPS - 1)
        .solve(&mut x)
        .unwrap();
    assert_eq!(status.exit_status(), ExitStatus::NotConvergedIterations);
    assert_eq!(status.iterations() + 1, STEPS);
    assert!(status.norm_fpr() > 0.0);
    x
}

fn verify(problem: &Quadratic, x: &[f64]) -> (f64, f64) {
    let mut gradient = vec![0.0; N];
    problem.gradient(x, &mut gradient);
    let mut gap = 0.0;
    let mut stationarity: f64 = 0.0;
    for (i, (&x, &g)) in x.iter().zip(&gradient).enumerate() {
        assert!(x.is_finite() && x == problem.project(i, x));
        let center = problem.center[i];
        let optimum = problem.project(i, center);
        let delta = x - optimum;
        gap += problem.weight[i] * delta * (optimum - center + 0.5 * delta);
        stationarity = stationarity.max((x - problem.project(i, x - g)).abs());
    }
    assert!(gap.abs() <= ACCURACY && stationarity <= ACCURACY);
    (gap, stationarity)
}

struct Diagnostics {
    x: Vec<f64>,
    gap: f64,
    stationarity: f64,
    counts: (usize, usize),
    path: Vec<Vec<f64>>,
}

fn main() {
    let problem = Quadratic::new();
    let solvers: [fn(Evaluations<'_>) -> Vec<f64>; 2] =
        [basin, optimization_engine];
    let diagnostics = solvers.map(|solve| {
        let callbacks = Callbacks {
            gradient_inputs: Some(RefCell::default()),
            ..Callbacks::default()
        };
        let x = solve(Evaluations {
            problem: &problem,
            callbacks: &callbacks,
        });
        let (gap, stationarity) = verify(&problem, &x);
        Diagnostics {
            x,
            gap,
            stationarity,
            counts: (
                callbacks.cost_calls.get(),
                callbacks.gradient_calls.get(),
            ),
            path: callbacks.gradient_inputs.unwrap().into_inner(),
        }
    });
    let [basin, reference] = &diagnostics;
    assert_eq!(basin.counts, (STEPS + 1, STEPS + 1));
    assert_eq!(reference.counts, (1, STEPS));
    for (step, (x, y)) in basin.path.iter().zip(&reference.path).enumerate() {
        assert!(x == y, "gradient inputs differ at step {step}");
        assert!(x.iter().all(|&x| (-1.0..=1.0).contains(&x)));
    }
    assert!(basin.path.last() == Some(&basin.x) && basin.x == reference.x);

    let mut samples = [[0; REPETITIONS]; 2];
    // Repeat the diagnostic solves without trajectory recording, alternating order.
    for sample in 0..REPETITIONS {
        for offset in 0..solvers.len() {
            let i = (sample + offset) % solvers.len();
            let callbacks = Callbacks::default();
            let started = Instant::now();
            let x = black_box(solvers[i](Evaluations {
                problem: &problem,
                callbacks: &callbacks,
            }));
            samples[i][sample] = started.elapsed().as_nanos();
            assert!(x == diagnostics[i].x);
            assert_eq!(
                (callbacks.cost_calls.get(), callbacks.gradient_calls.get()),
                diagnostics[i].counts
            );
        }
    }

    println!(
        "solver,steps,cost_calls,gradient_calls,objective_gap,stationarity,min_ns,median_ns,max_ns"
    );
    for ((name, result), times) in ["Basin", "Optimization Engine"]
        .into_iter()
        .zip(diagnostics)
        .zip(&mut samples)
    {
        times.sort_unstable();
        let [min, .., max] = *times;
        let median = times[REPETITIONS / 2];
        let (cost_calls, gradient_calls) = result.counts;
        let Diagnostics {
            gap, stationarity, ..
        } = result;
        println!(
            "{name},{STEPS},{cost_calls},{gradient_calls},{gap:.8e},{stationarity:.8e},{min},{median},{max}"
        );
    }
}
