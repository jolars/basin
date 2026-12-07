//! Compare exact-Hessian trust-region dogleg in Basin and argmin.

use argmin::solver::trustregion::{
    Dogleg as ArgminDogleg, TrustRegion as ArgminTrustRegion,
};
use basin::{Dogleg, TrustRegion};

#[path = "support/trust_region.rs"]
mod trust_region;

fn main() -> Result<(), &'static str> {
    let mut args = std::env::args().skip(1);
    let verify_only = match args.next().as_deref() {
        None => false,
        Some("--verify-only") if args.next().is_none() => true,
        _ => return Err("usage: verify_dogleg_argmin [--verify-only]"),
    };

    trust_region::run_cases(
        verify_only,
        "Basin",
        |start| {
            trust_region::run_basin(
                start,
                TrustRegion::with_subproblem(Dogleg)
                    .with_absolute_gradient_infinity_tolerance(None),
            )
        },
        |_| ArgminTrustRegion::new(ArgminDogleg::new()),
    )
}
