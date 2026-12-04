//! Shared configuration and reference fit for the bounded least-squares comparisons.

use rmpfit::{MPConfig, MPError, MPMaxFev, MPPar, MPSide, MPSuccess};

use crate::lm_defaults::{MAX_EVALUATIONS, Model};

pub const TOL: f64 = 1e-10;
pub const STEP_FACTOR: f64 = 100.0;

pub fn mp_config(iterations: u64) -> MPConfig {
    MPConfig {
        ftol: TOL,
        xtol: TOL,
        gtol: TOL,
        step_factor: STEP_FACTOR,
        // MPFIT counts the seed as iteration one and starts n_fev at one.
        max_iter: iterations as usize + 1,
        max_fev: MPMaxFev::Limited(MAX_EVALUATIONS as usize + 1),
        ..MPConfig::default()
    }
}

pub fn mp_parameters(lower: &[f64], upper: &[f64]) -> Vec<MPPar> {
    lower
        .iter()
        .zip(upper)
        .map(|(&lo, &hi)| MPPar {
            fixed: lo == hi,
            limited_low: lo.is_finite(),
            limited_up: hi.is_finite(),
            limit_low: lo,
            limit_up: hi,
            side: MPSide::User,
            ..MPPar::default()
        })
        .collect()
}

pub fn mp_success(status: MPSuccess) -> &'static str {
    match status {
        MPSuccess::Chi => "Chi",
        MPSuccess::Par => "Par",
        MPSuccess::Both => "Both",
        MPSuccess::Dir => "Dir",
        MPSuccess::MaxIter => "MaxIter",
        MPSuccess::Ftol => "Ftol",
        MPSuccess::Xtol => "Xtol",
        MPSuccess::Gtol => "Gtol",
        MPSuccess::NotDone => "NotDone",
    }
}

pub fn mp_error(error: MPError) -> &'static str {
    match error {
        MPError::Input => "Input",
        MPError::Nan => "Nan",
        MPError::Empty => "Empty",
        MPError::NoFree => "NoFree",
        MPError::InitBounds => "InitBounds",
        MPError::Bounds => "Bounds",
        MPError::DoF => "DoF",
        MPError::Eval => "Eval",
    }
}

pub struct ActiveBoundFit;

impl ActiveBoundFit {
    pub const START: [f64; 3] = [0.8, 0.3, 2.0];
    pub const LOWER: [f64; 3] = [0.25, f64::NEG_INFINITY, f64::NEG_INFINITY];
    pub const UPPER: [f64; 3] = [1.0, f64::INFINITY, f64::INFINITY];
    pub const SOLUTION: [f64; 3] = [1.0, 1.0, 3.0];
    pub const RSS: f64 = 9.0;

    pub fn residual_values(x: &[f64]) -> [f64; 3] {
        [x[0] * x[0] - 4.0, x[1] - x[0], x[2] - 3.0]
    }

    pub fn jacobian_values(x: &[f64]) -> [[f64; 3]; 3] {
        [[2.0 * x[0], 0.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    }
}

impl Model<f64> for ActiveBoundFit {
    fn residuals(&self, x: &[f64]) -> Result<Vec<f64>, String> {
        Ok(Self::residual_values(x).to_vec())
    }

    fn jacobian_rows(&self, x: &[f64]) -> Result<Vec<Vec<f64>>, String> {
        Ok(Self::jacobian_values(x).map(|row| row.to_vec()).into())
    }
}
