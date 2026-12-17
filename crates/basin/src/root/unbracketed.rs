use crate::core::math::Scalar;

use super::RootError;
use super::common::{
    Combined, Counts, Evaluator, Point, Separate, ValueOnly, num, secant,
};

/// Why an unbracketed root-finding run stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnbracketedRootTerminationReason {
    /// The absolute residual at the returned point met the tolerance.
    Converged,
    /// The configured limit on trial steps was reached.
    MaxIter,
    /// Newton's derivative was zero before the residual met the tolerance.
    ZeroDerivative,
    /// The two secant samples had equal function values.
    ZeroSecantSlope,
    /// The proposed point rounded to a point already used in the update.
    Stagnated,
    /// The proposed point was non-finite.
    NonFiniteStep,
}

use UnbracketedRootTerminationReason as Reason;

/// Result of an unbracketed root-finding run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnbracketedRootResult<F: Scalar = f64> {
    root: F,
    value: F,
    iterations: u64,
    function_evals: u64,
    derivative_evals: u64,
    callback_evals: u64,
    reason: Reason,
}

impl<F: Scalar> UnbracketedRootResult<F> {
    fn new(
        point: Point<F>,
        iterations: u64,
        counts: Counts,
        reason: Reason,
    ) -> Self {
        Self {
            root: point.x,
            value: point.value,
            iterations,
            function_evals: counts.function,
            derivative_evals: counts.derivative,
            callback_evals: counts.callback,
            reason,
        }
    }

    /// Most recently evaluated point.
    pub fn root(&self) -> F {
        self.root
    }

    /// Signed function value at [`root`](Self::root).
    pub fn value(&self) -> F {
        self.value
    }

    /// Number of evaluated trial steps, excluding the starting guesses.
    pub fn iterations(&self) -> u64 {
        self.iterations
    }

    /// Number of function evaluations, including the starting guesses.
    pub fn function_evals(&self) -> u64 {
        self.function_evals
    }

    /// Number of derivatives returned by callbacks, including combined calls.
    pub fn derivative_evals(&self) -> u64 {
        self.derivative_evals
    }

    /// Total user callback invocations. A combined evaluation counts once.
    pub fn callback_evals(&self) -> u64 {
        self.callback_evals
    }

    /// Why the run stopped.
    pub fn reason(&self) -> UnbracketedRootTerminationReason {
        self.reason
    }

    /// Whether the evaluated absolute residual met the tolerance.
    pub fn converged(&self) -> bool {
        self.reason == Reason::Converged
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Settings<F> {
    residual_tolerance: F,
    max_iter: u64,
}

impl<F: Scalar> Default for Settings<F> {
    fn default() -> Self {
        Self {
            residual_tolerance: num(1e-12),
            max_iter: 100,
        }
    }
}

impl<F: Scalar> Settings<F> {
    fn converged(&self, point: Point<F>) -> bool {
        point.value.abs() <= self.residual_tolerance
    }

    fn stop_reason(&self, point: Point<F>, iterations: u64) -> Option<Reason> {
        if self.converged(point) {
            Some(Reason::Converged)
        } else if iterations == self.max_iter {
            Some(Reason::MaxIter)
        } else {
            None
        }
    }
}

fn validate_guess<F: Scalar, E>(x: F) -> Result<(), RootError<E, F>> {
    if x.is_finite() {
        Ok(())
    } else {
        Err(RootError::InvalidInitialGuess { x })
    }
}

macro_rules! builders {
    () => {
        /// Set the absolute residual tolerance in units of the function value.
        /// Zero requires an exact zero.
        ///
        /// # Panics
        /// Panics if the value is non-finite or negative.
        pub fn with_absolute_residual_tolerance(mut self, value: F) -> Self {
            assert!(
                value.is_finite() && value >= F::zero(),
                "absolute residual tolerance must be finite and nonnegative"
            );
            self.settings.residual_tolerance = value;
            self
        }

        /// Set the trial step limit. Zero checks only the starting guesses.
        pub fn with_max_iter(mut self, value: u64) -> Self {
            self.settings.max_iter = value;
            self
        }
    };
}

/// Newton iteration from one initial guess for a scalar equation `f(x) = 0`.
///
/// Each step proposes `x - f(x)/f'(x)`. A run converges when an evaluated
/// point satisfies `abs(f(x)) <= absolute_residual_tolerance`. This tolerance is
/// in units of the function value. A zero derivative, an unchanged or
/// non-finite proposal, or a step limit returns the last evaluated point
/// with a nonconverged [`UnbracketedRootResult`].
///
/// Callbacks should be deterministic, and the derivative should describe
/// the same function. Non-finite function values, non-finite derivatives needed
/// for a step, invalid guesses, and typed callback failures return [`RootError`].
///
/// # Backends
/// Scalar `f64` and `f32` without optional features.
///
/// # Example
///
/// ```
/// use basin::UnbracketedNewtonRoot;
/// use std::convert::Infallible;
///
/// let result = UnbracketedNewtonRoot::new(3.0_f64)
///     .solve_combined(|x| Ok::<_, Infallible>(((x - 1.0).powi(2), 2.0 * (x - 1.0))))
///     .unwrap();
/// assert!(result.converged());
/// assert!((result.root() - 1.0).abs() <= 1e-6);
/// ```
///
/// # References
/// [SciPy 1.16.3, `scipy.optimize.newton`](https://github.com/scipy/scipy/blob/v1.16.3/scipy/optimize/_zeros_py.py#L109)
/// describes the Newton update and its local convergence. Basin checks the
/// evaluated residual for convergence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnbracketedNewtonRoot<F: Scalar = f64> {
    guess: F,
    settings: Settings<F>,
}

impl<F: Scalar> UnbracketedNewtonRoot<F> {
    /// Start from one finite guess with an absolute residual tolerance of
    /// `1e-12` and a limit of 100 trial steps.
    pub fn new(guess: F) -> Self {
        Self {
            guess,
            settings: Settings::default(),
        }
    }

    builders!();

    /// Solve with separate fallible callbacks. The derivative is evaluated
    /// only when preparing a trial step.
    pub fn solve<C, D, E>(
        &self,
        function: C,
        derivative: D,
    ) -> Result<UnbracketedRootResult<F>, RootError<E, F>>
    where
        C: FnMut(F) -> Result<F, E>,
        D: FnMut(F) -> Result<F, E>,
    {
        self.run(Separate {
            function,
            derivative,
            second: None::<fn(F) -> Result<F, E>>,
        })
    }

    /// Solve with a fallible callback returning `(f(x), f'(x))` together at
    /// each evaluated point.
    pub fn solve_combined<C, E>(
        &self,
        mut function: C,
    ) -> Result<UnbracketedRootResult<F>, RootError<E, F>>
    where
        C: FnMut(F) -> Result<(F, F), E>,
    {
        self.run(Combined(|x| function(x).map(|(v, d)| (v, d, None))))
    }

    fn run<V: Evaluator<F>>(
        &self,
        mut eval: V,
    ) -> Result<UnbracketedRootResult<F>, RootError<V::Error, F>> {
        validate_guess(self.guess)?;
        let mut counts = Counts::default();
        let mut point = eval.evaluate(self.guess, &mut counts)?;
        let mut iterations = 0;
        let reason = loop {
            if let Some(reason) = self.settings.stop_reason(point, iterations) {
                break reason;
            }
            eval.derivatives(&mut point, &mut counts)?;
            let (derivative, _) = point
                .derivatives
                .expect("Newton evaluator supplies a derivative");
            if !derivative.is_finite() {
                return Err(RootError::NonFiniteDerivative {
                    x: point.x,
                    value: derivative,
                });
            }
            if derivative == F::zero() {
                break Reason::ZeroDerivative;
            }
            let candidate = point.x - point.value / derivative;
            if !candidate.is_finite() {
                break Reason::NonFiniteStep;
            }
            if candidate == point.x {
                break Reason::Stagnated;
            }
            point = eval.evaluate(candidate, &mut counts)?;
            iterations += 1;
        };
        Ok(UnbracketedRootResult::new(
            point, iterations, counts, reason,
        ))
    }
}

/// Secant iteration from two distinct initial guesses for `f(x) = 0`.
///
/// Each step proposes the zero of the line through the two most recent
/// samples. The guesses can be in either order and their values can have the
/// same sign. A run converges when an evaluated point satisfies
/// `abs(f(x)) <= absolute_residual_tolerance`. Equal values, a repeated or
/// non-finite proposal, or a step limit returns the last evaluated point with
/// a nonconverged [`UnbracketedRootResult`].
///
/// The function should be deterministic. Invalid guesses, non-finite
/// function values, and typed callback failures return [`RootError`].
///
/// # Backends
/// Scalar `f64` and `f32` without optional features.
///
/// # Example
///
/// ```
/// use basin::UnbracketedSecantRoot;
/// use std::convert::Infallible;
///
/// let result = UnbracketedSecantRoot::new(3.0_f64, 2.0)
///     .solve(|x| Ok::<_, Infallible>((x - 1.0).powi(2)))
///     .unwrap();
/// assert!(result.converged());
/// assert!((result.root() - 1.0).abs() <= 1e-6);
/// ```
///
/// # References
/// [SciPy 1.16.3, `scipy.optimize.newton`](https://github.com/scipy/scipy/blob/v1.16.3/scipy/optimize/_zeros_py.py#L109)
/// describes the secant update and its local convergence. Basin checks the
/// evaluated residual for convergence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnbracketedSecantRoot<F: Scalar = f64> {
    first: F,
    second: F,
    settings: Settings<F>,
}

impl<F: Scalar> UnbracketedSecantRoot<F> {
    /// Start from two distinct finite guesses with an absolute residual
    /// tolerance of `1e-12` and a limit of 100 trial steps.
    pub fn new(first: F, second: F) -> Self {
        Self {
            first,
            second,
            settings: Settings::default(),
        }
    }

    builders!();

    /// Solve with a fallible function callback. The first guess is evaluated
    /// first. If it meets the residual tolerance, the second is skipped.
    pub fn solve<C, E>(
        &self,
        function: C,
    ) -> Result<UnbracketedRootResult<F>, RootError<E, F>>
    where
        C: FnMut(F) -> Result<F, E>,
    {
        validate_guess(self.first)?;
        validate_guess(self.second)?;
        if self.first == self.second {
            return Err(RootError::IdenticalInitialGuesses { x: self.first });
        }

        let mut eval = ValueOnly(function);
        let mut counts = Counts::default();
        let mut previous = eval.evaluate(self.first, &mut counts)?;
        if self.settings.converged(previous) {
            return Ok(UnbracketedRootResult::new(
                previous,
                0,
                counts,
                Reason::Converged,
            ));
        }
        let mut point = eval.evaluate(self.second, &mut counts)?;
        let mut iterations = 0;
        let reason = loop {
            if let Some(reason) = self.settings.stop_reason(point, iterations) {
                break reason;
            }
            if previous.value == point.value {
                break Reason::ZeroSecantSlope;
            }
            let candidate = secant(previous, point);
            if !candidate.is_finite() {
                break Reason::NonFiniteStep;
            }
            if candidate == point.x || candidate == previous.x {
                break Reason::Stagnated;
            }
            previous = point;
            point = eval.evaluate(candidate, &mut counts)?;
            iterations += 1;
        };
        Ok(UnbracketedRootResult::new(
            point, iterations, counts, reason,
        ))
    }
}
