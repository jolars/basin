//! Scalar root-finding algorithms.
//!
//! Root finding is deliberately separate from Basin's optimization
//! [`Solver`](crate::Solver)/[`Executor`](crate::Executor) loop. Optimization
//! states rank points by a scalar cost, whereas a bracketed root finder must
//! retain the signed function value and a sign-changing interval. The direct
//! APIs in this module solve scalar equations and retain signed values.
//!
//! Bracketed solvers require a finite, sign-changing interval (or an exact
//! endpoint root). Use [`crate::RootBracketer`] to discover one first. [`BisectionRoot`],
//! [`BrentRoot`], [`SecantRoot`], and [`Toms748Root`] need only function values.
//! [`NewtonRoot`] uses a first derivative, and [`HalleyRoot`] also uses a
//! second derivative; both accept separate or combined callbacks. Derivative
//! steps retain the bracket and fall back to bisection when necessary.
//!
//! [`UnbracketedNewtonRoot`] starts from one guess and [`UnbracketedSecantRoot`]
//! starts from two. They can solve equations with even-multiplicity roots and
//! check the evaluated absolute residual for convergence.
//!
//! Both [`RootResult`] and [`UnbracketedRootResult`] report signed values,
//! termination reasons, and evaluation counts. [`RootResult`] also reports
//! the final bracket. Invalid inputs and application errors return
//! [`RootError`]. Each solve counts its own work.
//!
//! [`cubic_roots`] computes all roots of a polynomial of degree at most three
//! from its real coefficients, including complex conjugate roots.

/// Bisection for a bracketed scalar root.
pub mod bisection;
/// Brent's bracketed scalar root finder.
pub mod brent;

mod common;
/// Errors shared by all scalar root solvers.
pub mod error;
/// Safeguarded Halley iteration.
pub mod halley;
/// Safeguarded Newton iteration.
pub mod newton;
/// Polynomial roots from real coefficients.
pub mod polynomial;
/// Safeguarded secant iteration.
pub mod secant;
/// TOMS Algorithm 748 (`k = 2`).
pub mod toms748;
/// Newton and secant iteration with residual-based convergence.
pub mod unbracketed;

pub use bisection::BisectionRoot;
pub use brent::{BrentRoot, RootResult, RootTerminationReason};
pub use error::RootError;
pub use halley::HalleyRoot;
pub use newton::NewtonRoot;
pub use polynomial::{PolynomialRootError, cubic_roots};
pub use secant::SecantRoot;
pub use toms748::Toms748Root;
pub use unbracketed::{
    UnbracketedNewtonRoot, UnbracketedRootResult,
    UnbracketedRootTerminationReason, UnbracketedSecantRoot,
};
