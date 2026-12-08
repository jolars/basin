use std::cell::RefCell;
use std::convert::Infallible;
use std::time::Instant;

use basin::{
    BoxBounds, ConstraintSet, Constraints, DenseMatrix, EvaluationKind,
    Executor, Jacobian, OptimizationResult, PointState, Residual, Termination,
    TrustRegionReflective,
};
use competitor_bench::{
    bounded_fit::{
        ActiveBoundFit, TOL, mp_config, mp_error, mp_parameters, mp_success,
    },
    lm_defaults::{MAX_EVALUATIONS, MAX_ITERATIONS},
};
use rmpfit::{MPConfig, MPFitter, MPPar, MPResult, MPStatus};
use serde::Serialize;

const EXPONENTIAL_ROWS: usize = 80;
const PARAMETERS: usize = 3;

enum Model {
    Exponential(Vec<(f64, f64)>),
    ActiveBound,
}

pub(super) struct Case {
    pub name: &'static str,
    model: Model,
    start: [f64; PARAMETERS],
    lower: Vec<f64>,
    upper: Vec<f64>,
    solution: [f64; PARAMETERS],
    pub rss: f64,
}

impl Case {
    pub fn all() -> [Self; 2] {
        let solution: [f64; PARAMETERS] = [3.0, 0.65, 0.25];
        let observations = (0..EXPONENTIAL_ROWS)
            .map(|i| {
                let t = 4.0 * i as f64 / (EXPONENTIAL_ROWS - 1) as f64;
                let y = solution[0] * (-solution[1] * t).exp() + solution[2];
                (t, y)
            })
            .collect();
        [
            Self {
                name: "Bounded exponential fit",
                model: Model::Exponential(observations),
                start: [1.0, 1.3, 1.0],
                lower: vec![0.0, 0.0, -0.5],
                upper: vec![5.0, 2.0, 2.0],
                solution,
                rss: 0.0,
            },
            Self {
                name: "Active-bound fit",
                model: Model::ActiveBound,
                start: ActiveBoundFit::START,
                lower: ActiveBoundFit::LOWER.to_vec(),
                upper: ActiveBoundFit::UPPER.to_vec(),
                solution: ActiveBoundFit::SOLUTION,
                rss: ActiveBoundFit::RSS,
            },
        ]
    }

    fn len(&self) -> usize {
        match &self.model {
            Model::Exponential(observations) => observations.len(),
            Model::ActiveBound => PARAMETERS,
        }
    }

    fn residuals(&self, x: &[f64], out: &mut [f64]) {
        match &self.model {
            Model::Exponential(observations) => {
                for (value, &(t, y)) in out.iter_mut().zip(observations) {
                    *value = x[0] * (-x[1] * t).exp() + x[2] - y;
                }
            }
            Model::ActiveBound => {
                out.copy_from_slice(&ActiveBoundFit::residual_values(x))
            }
        }
    }

    fn jacobian_rows<'a>(
        &'a self,
        x: &'a [f64],
    ) -> impl Iterator<Item = [f64; PARAMETERS]> + 'a {
        (0..self.len()).map(|i| match &self.model {
            Model::Exponential(observations) => {
                let (t, _) = observations[i];
                let e = (-x[1] * t).exp();
                [e, -x[0] * t * e, 1.0]
            }
            Model::ActiveBound => ActiveBoundFit::jacobian_values(x)[i],
        })
    }

    fn quality(&self, x: &[f64]) -> Option<FitQuality> {
        let mut residual = vec![0.0; self.len()];
        self.residuals(x, &mut residual);
        let mut gradient = [0.0; PARAMETERS];
        for (row, &r) in self.jacobian_rows(x).zip(&residual) {
            for (g, derivative) in gradient.iter_mut().zip(row) {
                *g += derivative * r;
            }
        }
        let rss = residual.iter().map(|r| r * r).sum::<f64>();
        if !rss.is_finite() || x.iter().chain(&gradient).any(|v| !v.is_finite())
        {
            return None;
        }
        let mut quality = FitQuality {
            rss,
            rss_error: (rss - self.rss).abs(),
            parameter_error: 0.0,
            bound_violation: 0.0,
            projected_gradient: 0.0,
        };
        for i in 0..PARAMETERS {
            let lo = x[i] - self.lower[i];
            let hi = self.upper[i] - x[i];
            quality.parameter_error =
                quality.parameter_error.max((x[i] - self.solution[i]).abs());
            quality.bound_violation =
                quality.bound_violation.max((-lo).max(-hi));
            quality.projected_gradient = quality
                .projected_gradient
                .max(gradient[i].clamp(-hi, lo).abs());
        }
        Some(quality)
    }

    pub fn verify(&self) -> [Run; 2] {
        drop(BasinFit::solve(self, None));
        drop(MpFit::<false>::solve(self, None));

        let basin_trace = Trace::new();
        let basin = BasinFit::solve(self, Some(&basin_trace));
        let basin_rss_trace = basin_trace.finish(basin.counts.residual_evals);
        let mpfit_trace = Trace::new();
        let (point, mpfit, calls) =
            MpFit::<true>::solve(self, Some(&mpfit_trace));
        let mp_rss_trace = mpfit_trace.finish(calls.residual_calls);
        let basin_stop = match &basin.report.termination {
            Termination::Converged(reason) => reason
                .criteria()
                .iter()
                .map(|criterion| format!("{:?}", criterion.test))
                .collect::<Vec<_>>()
                .join(", "),
            reason => format!("{reason:?}"),
        };
        let (mp_stop, mp_quality) = match mpfit {
            Ok(status) => {
                // This counter includes the seed offset, unlike the actual callback count.
                assert_eq!(status.n_fev as u64, calls.residual_calls + 1);
                (mp_success(status.success).into(), self.quality(&point))
            }
            Err(error) => (format!("Error({})", mp_error(error)), None),
        };

        [
            Run {
                solver: "Basin TRF",
                stop: basin_stop,
                calls: Calls {
                    residual_calls: basin.counts.residual_evals,
                    jacobian_calls: basin.counts.jacobian_evals,
                },
                quality: basin
                    .state
                    .current()
                    .and_then(|(x, _)| self.quality(x)),
                rss_trace: basin_rss_trace,
            },
            Run {
                solver: "rmpfit",
                stop: mp_stop,
                calls,
                quality: mp_quality,
                rss_trace: mp_rss_trace,
            },
        ]
    }
}

pub(super) struct Trace {
    start: Instant,
    samples: RefCell<Vec<(u128, f64)>>,
}

impl Trace {
    fn new() -> Self {
        Self {
            start: Instant::now(),
            samples: RefCell::new(Vec::new()),
        }
    }

    fn record(&self, residual: &[f64]) {
        let time = self.start.elapsed().as_nanos();
        let rss = residual.iter().map(|r| r * r).sum();
        self.samples.borrow_mut().push((time, rss));
    }

    fn finish(self, calls: u64) -> Vec<(u128, f64)> {
        let time = self.start.elapsed().as_nanos();
        let mut samples = self.samples.into_inner();
        assert_eq!(samples.len() as u64, calls);
        let mut best = f64::INFINITY;
        samples.retain_mut(|(_, rss)| {
            if rss.is_finite() {
                best = best.min(*rss);
            }
            *rss = best;
            best.is_finite()
        });
        if best.is_finite() {
            samples.push((time, best));
        }
        samples
    }
}

#[derive(Serialize)]
pub(super) struct FitQuality {
    pub rss: f64,
    rss_error: f64,
    parameter_error: f64,
    bound_violation: f64,
    projected_gradient: f64,
}

impl FitQuality {
    fn meets_target(&self) -> bool {
        self.parameter_error <= 1e-6
            && self.rss_error <= 1e-8
            && self.bound_violation <= 1e-12
            && self.projected_gradient <= 1e-6
    }
}

#[derive(Default, Serialize)]
pub(super) struct Calls {
    pub residual_calls: u64,
    pub jacobian_calls: u64,
}

#[derive(Serialize)]
pub(super) struct Run {
    pub solver: &'static str,
    pub stop: String,
    pub calls: Calls,
    pub quality: Option<FitQuality>,
    rss_trace: Vec<(u128, f64)>,
}

impl Run {
    pub fn meets_target(&self) -> bool {
        self.quality.as_ref().is_some_and(FitQuality::meets_target)
    }
}

pub(super) struct BasinFit<'a> {
    case: &'a Case,
    trace: Option<&'a Trace>,
}

impl BasinFit<'_> {
    pub fn solve(
        case: &Case,
        trace: Option<&Trace>,
    ) -> OptimizationResult<PointState<Vec<f64>>> {
        let solver = TrustRegionReflective::new()
            .with_absolute_scaled_gradient_tolerance(TOL)
            .with_relative_cost_change_tolerance(TOL)
            .with_relative_iterate_change_tolerance(TOL);
        Executor::new(
            BasinFit { case, trace },
            solver,
            PointState::new(case.start.to_vec()),
        )
        .max_evaluations(EvaluationKind::Residual, MAX_EVALUATIONS)
        .max_iter(MAX_ITERATIONS)
        .run()
        .unwrap()
    }
}

impl Constraints for BasinFit<'_> {
    type Set = ConstraintSet<BoxBounds<Vec<f64>>>;

    fn constraints(
        &self,
    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
        ConstraintSet::new().with_bounds(BoxBounds::new(
            Some(&self.case.lower),
            Some(&self.case.upper),
        ))
    }
}

impl Residual for BasinFit<'_> {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Error = Infallible;

    fn residual(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        let mut out = Vec::new();
        self.residual_into(x, &mut out)?;
        Ok(out)
    }

    fn residual_into(
        &self,
        x: &Vec<f64>,
        out: &mut Vec<f64>,
    ) -> Result<(), Infallible> {
        out.resize(self.case.len(), 0.0);
        self.case.residuals(x, out);
        if let Some(trace) = self.trace {
            trace.record(out);
        }
        Ok(())
    }
}

impl Jacobian for BasinFit<'_> {
    type Jacobian = DenseMatrix;

    fn jacobian(&self, x: &Vec<f64>) -> Result<DenseMatrix, Infallible> {
        let mut rows = [[0.0; PARAMETERS]; EXPONENTIAL_ROWS];
        let rows = &mut rows[..self.case.len()];
        for (out, row) in rows.iter_mut().zip(self.case.jacobian_rows(x)) {
            *out = row;
        }
        Ok(DenseMatrix::from_row_slice(
            rows.len(),
            PARAMETERS,
            rows.as_flattened(),
        ))
    }
}

pub(super) struct MpFit<'a, const COUNT: bool> {
    case: &'a Case,
    config: MPConfig,
    parameters: Vec<MPPar>,
    calls: Calls,
    trace: Option<&'a Trace>,
}

impl<const COUNT: bool> MpFit<'_, COUNT> {
    pub fn solve(
        case: &Case,
        trace: Option<&Trace>,
    ) -> (Vec<f64>, MPResult<MPStatus>, Calls) {
        let mut fit = MpFit::<COUNT> {
            case,
            config: mp_config(MAX_ITERATIONS),
            parameters: mp_parameters(&case.lower, &case.upper),
            calls: Calls::default(),
            trace,
        };
        let mut point = case.start.to_vec();
        let result = fit.mpfit(&mut point);
        (point, result, fit.calls)
    }
}

impl<const COUNT: bool> MPFitter for MpFit<'_, COUNT> {
    fn eval(&mut self, x: &[f64], residual: &mut [f64]) -> MPResult<()> {
        if COUNT {
            self.calls.residual_calls += 1;
        }
        self.case.residuals(x, residual);
        if COUNT && let Some(trace) = self.trace {
            trace.record(residual);
        }
        Ok(())
    }

    fn number_of_points(&self) -> usize {
        self.case.len()
    }

    fn config(&self) -> &MPConfig {
        &self.config
    }

    fn parameters(&self) -> &[MPPar] {
        &self.parameters
    }

    fn jacobian(
        &mut self,
        x: &[f64],
        residual: &mut [f64],
        columns: &mut [Option<Vec<f64>>],
    ) -> MPResult<()> {
        if COUNT {
            self.calls.jacobian_calls += 1;
        }
        self.eval(x, residual)?;
        for (i, row) in self.case.jacobian_rows(x).enumerate() {
            for (column, entry) in columns.iter_mut().zip(row) {
                if let Some(column) = column {
                    column[i] = entry;
                }
            }
        }
        Ok(())
    }
}
