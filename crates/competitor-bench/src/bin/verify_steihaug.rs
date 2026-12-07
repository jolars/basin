//! Compare exact-Hessian trust-region Newton with Steihaug CG in Basin and argmin.

use argmin::solver::trustregion::{
    Steihaug as ArgminSteihaug, TrustRegion as ArgminTrustRegion,
};
use basin::{Steihaug, TrustRegion};

#[path = "support/trust_region.rs"]
mod trust_region;

const FIXED_CG_TOLERANCE: f64 = 1e-9;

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
    trust_region::run_cases(
        verify_only,
        if matched_cg {
            "Basin (fixed CG)"
        } else {
            "Basin"
        },
        |start| {
            if matched_cg {
                let strategy = Steihaug::new()
                    .with_forcing_parameters(FIXED_CG_TOLERANCE, 0.0);
                trust_region::run_basin(
                    start,
                    TrustRegion::with_subproblem(strategy)
                        .with_absolute_gradient_infinity_tolerance(None),
                )
            } else {
                trust_region::run_basin(
                    start,
                    TrustRegion::new()
                        .with_absolute_gradient_infinity_tolerance(None),
                )
            }
        },
        |n| {
            ArgminTrustRegion::new(
                ArgminSteihaug::new()
                    .with_epsilon(FIXED_CG_TOLERANCE)
                    .unwrap()
                    .with_max_iters(n as u64),
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::trust_region::Rosenbrock;
    use basin::{Gradient, Hessian};
    use nalgebra::DVector;

    #[test]
    fn hessian_matches_gradient_derivative() {
        let x = DVector::from_column_slice(&[-0.8, 1.2, 0.4]);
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
