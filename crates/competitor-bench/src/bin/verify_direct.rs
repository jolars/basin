//! Compare objective progress for Basin and NLopt DIRECT at a fixed budget.

use std::cell::RefCell;
use std::convert::Infallible;
use std::error::Error;
use std::io;
use std::time::Instant;

use basin::problems::{ackley, styblinski_tang};
use basin::{
    BoxBounds, ConstraintDescription, ConstraintSet, Constraints, CostFunction,
    Direct, EvaluationKind, Executor, PointState,
};
use nlopt::{Algorithm, Nlopt, Target};
use serde::Serialize;

const LOWER: f64 = -5.0;
const UPPER: f64 = 5.0;
const EPSILON: f64 = 0.0;

struct Case {
    name: &'static str,
    dimension: usize,
    budget: u32,
    cost: fn(&[f64]) -> f64,
    optimum: f64,
    target_gap: f64,
}

fn cases() -> [Case; 3] {
    // The negative stationary root minimizes the separable quartic.
    let styblinski_minimum = styblinski_tang(&[-2.903_534_027_771_178]);
    [
        Case {
            name: "Styblinski–Tang (2D)",
            dimension: 2,
            budget: 2_000,
            cost: styblinski_tang,
            optimum: 2.0 * styblinski_minimum,
            target_gap: 1e-4,
        },
        Case {
            name: "Styblinski–Tang (6D)",
            dimension: 6,
            budget: 10_000,
            cost: styblinski_tang,
            optimum: 6.0 * styblinski_minimum,
            target_gap: 0.5,
        },
        Case {
            name: "Shifted Ackley (6D)",
            dimension: 6,
            budget: 10_000,
            cost: |x| ackley(&std::array::from_fn::<_, 6, _>(|i| x[i] - 0.37)),
            optimum: 0.0,
            target_gap: 0.01,
        },
    ]
}

#[derive(Default)]
struct Trace {
    samples: Vec<(u128, f64)>,
    started_at_midpoint: bool,
    invalid_trial: bool,
}

struct Objective<'a> {
    case: &'a Case,
    lower: Vec<f64>,
    upper: Vec<f64>,
    trace: RefCell<Trace>,
    started: Instant,
}

impl Objective<'_> {
    fn in_box(&self, x: &[f64]) -> bool {
        x.len() == self.case.dimension
            && x.iter().all(|v| (LOWER..=UPPER).contains(v))
    }

    fn evaluate(&self, x: &[f64]) -> f64 {
        let cost = (self.case.cost)(x);
        let elapsed_ns = self.started.elapsed().as_nanos();
        let mut trace = self.trace.borrow_mut();
        if trace.samples.is_empty() {
            trace.started_at_midpoint = x.iter().all(|&v| v == 0.0);
        }
        trace.invalid_trial |= !self.in_box(x) || !cost.is_finite();
        trace.samples.push((elapsed_ns, cost));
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
        ConstraintSet::new()
            .with_bounds(BoxBounds::new(Some(&self.lower), Some(&self.upper)))
    }
}

#[derive(Clone, Copy)]
enum Library {
    Basin,
    Nlopt,
}

#[derive(Serialize)]
struct Measurement {
    library: &'static str,
    objective_calls: usize,
    stop: String,
    returned_gap: f64,
    #[serde(flatten)]
    progress: Progress,
}

#[derive(Serialize)]
struct Progress {
    first_target_call: Option<usize>,
    // Strict improvements and the last sample within the evaluation budget.
    points: Vec<(u128, f64)>,
}

fn progress(
    samples: &[(u128, f64)],
    budget: usize,
    optimum: f64,
    target_gap: f64,
) -> Progress {
    let end = budget.min(samples.len());
    let mut best_gap = f64::INFINITY;
    let mut first_target_call = None;
    let mut points = Vec::new();
    for (index, &(elapsed_ns, cost)) in samples[..end].iter().enumerate() {
        let call = index + 1;
        let gap = cost - optimum;
        if gap < best_gap {
            best_gap = gap;
            if gap <= target_gap {
                first_target_call.get_or_insert(call);
            }
            points.push((elapsed_ns, gap));
        } else if call == end {
            points.push((elapsed_ns, best_gap));
        }
    }
    Progress {
        first_target_call,
        points,
    }
}

fn measure(case: &Case, library: Library) -> Measurement {
    let objective = Objective {
        case,
        lower: vec![LOWER; case.dimension],
        upper: vec![UPPER; case.dimension],
        trace: RefCell::default(),
        started: Instant::now(),
    };
    let mut start = vec![0.0; case.dimension];
    let (library, point, cost, stop) = match library {
        Library::Basin => {
            let result = Executor::new(
                &objective,
                Direct::new()
                    .with_epsilon(EPSILON)
                    .with_absolute_radius_tolerance(None),
                PointState::new(start),
            )
            .max_iter(u64::MAX)
            .max_evaluations(EvaluationKind::Cost, case.budget.into())
            .run()
            .unwrap();
            assert_eq!(
                result.cost_evals(),
                objective.trace.borrow().samples.len() as u64
            );
            let best =
                result.selected_record().expect("Basin DIRECT incumbent");
            (
                "Basin",
                best.param.clone(),
                best.cost.unwrap(),
                format!("{:?}", result.report.code()),
            )
        }
        Library::Nlopt => {
            // GN_DIRECT uses the normalized box and defaults to magic_eps = 0.
            let mut opt = Nlopt::new(
                Algorithm::Direct,
                case.dimension,
                |x: &[f64], _, objective: &mut &Objective<'_>| {
                    objective.evaluate(x)
                },
                Target::Minimize,
                &objective,
            );
            opt.set_lower_bounds(&objective.lower).unwrap();
            opt.set_upper_bounds(&objective.upper).unwrap();
            opt.set_maxeval(case.budget).unwrap();
            let (stop, cost) = match opt.optimize(&mut start) {
                Ok((stop, cost)) => (format!("{stop:?}"), cost),
                Err((stop, cost)) => (format!("{stop:?}"), cost),
            };
            ("NLopt", start, cost, stop)
        }
    };

    assert!(
        objective.in_box(&point),
        "{} | {library}: invalid incumbent",
        case.name
    );
    let verified_cost = (case.cost)(&point);
    let trace = objective.trace.into_inner();
    assert!(
        trace.started_at_midpoint && !trace.invalid_trial,
        "{} | {library}: invalid trace",
        case.name
    );
    let tolerance = 1e-12 * (1.0 + verified_cost.abs());
    let sampled_best = trace
        .samples
        .iter()
        .map(|&(_, cost)| cost)
        .fold(f64::INFINITY, f64::min);
    assert!(
        (cost - verified_cost).abs() <= tolerance,
        "{} | {library}: inconsistent incumbent",
        case.name
    );
    assert!(
        (sampled_best - verified_cost).abs() <= tolerance,
        "{} | {library}: incumbent differs from best sample",
        case.name
    );
    Measurement {
        library,
        objective_calls: trace.samples.len(),
        stop,
        returned_gap: verified_cost - case.optimum,
        progress: progress(
            &trace.samples,
            case.budget as usize,
            case.optimum,
            case.target_gap,
        ),
    }
}

#[derive(Serialize)]
struct Comparison {
    name: &'static str,
    budget: u32,
    target_gap: f64,
    results: [Measurement; 2],
}

fn main() -> Result<(), Box<dyn Error>> {
    let comparisons = cases().map(|case| Comparison {
        name: case.name,
        budget: case.budget,
        target_gap: case.target_gap,
        results: [Library::Basin, Library::Nlopt]
            .map(|library| measure(&case, library)),
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &comparisons)?;
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_uses_only_calls_within_the_budget() {
        let samples = [(100, 5.0), (150, 3.0), (250, 4.0), (400, 1.0)];
        let clipped = progress(&samples, 3, 0.0, 1.0);
        assert_eq!(clipped.points, [(100, 5.0), (150, 3.0), (250, 3.0)]);
        assert_eq!(clipped.first_target_call, None);

        let full = progress(&samples, 4, 0.0, 3.0);
        assert_eq!(full.first_target_call, Some(2));
    }
}
