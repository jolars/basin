//! [`LineSearch`] strategies search along a caller-supplied descent direction.
//! [`ProjectedArmijo`] searches a box-projected path in projected gradient
//! descent and projected L-BFGS. Both geometries can return the actual trial
//! point with its evaluated objective and gradient.
//!
//! # Configuration
//!
//! Built-in straight-ray searches have non-exhaustive configurations. Construct them
//! with `new()` or `Default`, then use their builders or assign public fields:
//!
//! ```
//! use basin::{Backtracking, HagerZhang, MoreThuente, Wolfe};
//!
//! let mut backtracking = Backtracking::<f64>::new().max_iter(100);
//! backtracking.rho = 0.25;
//! let mut wolfe = Wolfe::<f64>::default().max_iter(50);
//! wolfe.c2 = 0.8;
//! let mut more_thuente = MoreThuente::<f32>::new().maxfev(50);
//! more_thuente.stpmax = 100.0;
//! let mut hager_zhang = HagerZhang::<f32>::default().maxfev(50);
//! hager_zhang.rho = 2.0;
//!
//! let Wolfe { c2, .. } = wolfe;
//! assert_eq!(c2, 0.8);
//! ```

/// Backtracking line search (Armijo-only).
pub mod backtracking;
/// Hager–Zhang line search with approximate-Wolfe safeguards.
pub mod hager_zhang;
/// Moré–Thuente line search (MINPACK-2 `dcsrch` + `dcstep`).
pub mod more_thuente;
/// Armijo search on a box-projected path, returning the actual accepted point.
pub mod projected_armijo;
/// Strong-Wolfe line search (Nocedal & Wright algorithms 3.5/3.6).
pub mod wolfe;

pub use backtracking::Backtracking;
pub use hager_zhang::HagerZhang;
pub use more_thuente::MoreThuente;
pub use projected_armijo::ProjectedArmijo;
pub use wolfe::{FusedWolfe, Wolfe};

use crate::core::math::{Dot, Scalar, ScaledAdd};
use crate::core::problem::{CostFunction, EvalCounts, Gradient, Problem};

/// Selection from a line search, or a soft failure.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum LineSearchResult<V, F: Scalar = f64> {
    /// Select a step for the caller to evaluate.
    ///
    /// Use this variant for a deliberate unevaluated proposal, such as a
    /// fixed step. A zero step carries no convergence information.
    Step(F),
    /// A selected trial with its actual parameter and objective value.
    ///
    /// All retained values must describe the same trial. For a straight-ray
    /// search, the parameter is the trial at `step` along the supplied ray.
    Accepted {
        /// Step used to construct the trial.
        step: F,
        /// Parameter passed to the objective callback.
        param: V,
        /// Objective value at the trial.
        cost: F,
        /// Gradient at the trial, if evaluated and retained.
        gradient: Option<V>,
    },
    /// The search could not produce a usable step.
    Failed,
}

impl<V, F: Scalar> LineSearchResult<V, F> {
    /// Return the selected step, if any.
    #[inline]
    pub fn step(&self) -> Option<F> {
        match self {
            Self::Step(step) | Self::Accepted { step, .. } => Some(*step),
            Self::Failed => None,
        }
    }

    /// Select an evaluated trial whose gradient is unavailable.
    #[inline]
    pub fn with_cost(step: F, param: V, cost: F) -> Self {
        Self::Accepted {
            step,
            param,
            cost,
            gradient: None,
        }
    }

    /// Select a trial with its objective and gradient.
    #[inline]
    pub fn with_evaluation(step: F, param: V, cost: F, gradient: V) -> Self {
        Self::Accepted {
            step,
            param,
            cost,
            gradient: Some(gradient),
        }
    }
}

struct EvaluatedTrial<V, F> {
    step: F,
    param: V,
    cost: F,
    gradient: V,
}

impl<V, F: Scalar> EvaluatedTrial<V, F> {
    fn accept(self) -> LineSearchResult<V, F> {
        LineSearchResult::with_evaluation(
            self.step,
            self.param,
            self.cost,
            self.gradient,
        )
    }
}

// Only equal-cost fallbacks need a separate check for rounded-away movement.
fn trial_can_move<V: ScaledAdd<F> + Clone, F: Scalar>(
    param: &V,
    step: F,
    direction: &V,
) -> bool {
    use crate::core::math::ScaledAddOutcome::{Changed, Unknown};

    matches!(
        param.clone().scaled_add_trial(step, direction),
        Changed | Unknown
    )
}

// Keep one evaluated fallback and recycle the remaining storage for probes.
struct TrialWorkspace<V, F> {
    param: Option<V>,
    gradient: Option<V>,
    fallback: Option<EvaluatedTrial<V, F>>,
}

impl<V, F: Scalar> TrialWorkspace<V, F> {
    fn new() -> Self {
        Self {
            param: None,
            gradient: None,
            fallback: None,
        }
    }

    fn trial_param(&mut self, param: &V, step: F, direction: &V) -> V
    where
        V: ScaledAdd<F> + Clone,
    {
        match self.param.take() {
            Some(mut trial) => {
                trial.assign_scaled_add(param, step, direction);
                trial
            }
            None => {
                let mut trial = param.clone();
                trial.scaled_add(step, direction);
                trial
            }
        }
    }

    fn record(&mut self, trial: EvaluatedTrial<V, F>, retain: bool) {
        let reusable = if retain {
            self.fallback.replace(trial)
        } else {
            Some(trial)
        };
        if let Some(trial) = reusable {
            self.param = Some(trial.param);
            self.gradient = Some(trial.gradient);
        }
    }

    fn accept_fallback(self) -> LineSearchResult<V, F> {
        self.fallback
            .map_or(LineSearchResult::Failed, EvaluatedTrial::accept)
    }
}

/// Per-call initial step and inclusive upper limit for a line search.
///
/// Every trial and selected step must lie in `[0, max]`. A search may impose
/// a tighter configured limit and clamp `initial` to that limit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LineSearchBounds<F: Scalar = f64> {
    initial: F,
    max: F,
}

impl<F: Scalar> LineSearchBounds<F> {
    /// Construct bounds for one search.
    ///
    /// # Panics
    ///
    /// Panics unless both values are finite and `0 < initial <= max`.
    pub fn new(initial: F, max: F) -> Self {
        assert!(
            initial.is_finite()
                && max.is_finite()
                && F::zero() < initial
                && initial <= max,
            "step bounds must satisfy 0 < initial <= max and be finite"
        );
        Self { initial, max }
    }

    /// Caller-selected initial trial step.
    pub fn initial(&self) -> F {
        self.initial
    }

    /// Inclusive step limit along the supplied direction.
    pub fn max(&self) -> F {
        self.max
    }
}

/// Input and counted trial evaluator for a straight-ray line search.
///
/// The ray is `param + step * direction`. A bounded solver supplies an
/// initial step and upper limit and checks trial feasibility before any
/// callback. A rejected trial performs no evaluations. Construct the context
/// once per search and pass it to [`LineSearch::search`].
pub struct LineSearchContext<'a, P, V, F: Scalar = f64> {
    problem: &'a mut Problem<P>,
    param: &'a V,
    cost: F,
    gradient: &'a V,
    direction: &'a V,
    initial_slope: Option<F>,
    bounds: Option<LineSearchBounds<F>>,
    feasible: Option<fn(&P, &V) -> bool>,
}

impl<'a, P, V, F: Scalar> LineSearchContext<'a, P, V, F> {
    /// Start a search with the origin and its cost and gradient.
    #[inline]
    pub fn new(
        problem: &'a mut Problem<P>,
        param: &'a V,
        cost: F,
        gradient: &'a V,
        direction: &'a V,
    ) -> Self {
        Self {
            problem,
            param,
            cost,
            gradient,
            direction,
            initial_slope: None,
            bounds: None,
            feasible: None,
        }
    }

    /// Reuse the directional derivative already checked by the solver.
    pub(crate) fn with_initial_slope(mut self, slope: F) -> Self {
        self.initial_slope = Some(slope);
        self
    }

    fn initial_slope(&self) -> F
    where
        V: Dot<F>,
    {
        self.initial_slope
            .unwrap_or_else(|| self.gradient.dot(self.direction))
    }

    /// Restrict trial steps to the given interval along the ray.
    ///
    /// The caller supplies a limit that fits the domain. Basin's box
    /// solvers also verify the resulting coordinates before evaluation.
    #[inline]
    pub fn with_bounds(mut self, bounds: LineSearchBounds<F>) -> Self {
        self.bounds = Some(bounds);
        self
    }

    /// Run a callback with a temporary step interval on the same ray.
    ///
    /// The effective maximum is the smaller of the supplied maximum and any
    /// active maximum. The supplied initial step is clamped to that maximum.
    /// The callback shares the original feasibility check and evaluation
    /// counts. The parent context retains its bounds.
    ///
    /// For example, a wrapper can keep the caller's initial step when it fits
    /// under its own cap:
    ///
    /// ```
    /// use basin::{LineSearch, LineSearchBounds, LineSearchContext, LineSearchResult, Scalar};
    ///
    /// fn capped_search<P, V, F: Scalar, S: LineSearch<P, V, F>>(
    ///     search: &mut S,
    ///     context: &mut LineSearchContext<'_, P, V, F>,
    ///     cap: F,
    /// ) -> Result<LineSearchResult<V, F>, S::Error> {
    ///     let initial = context.bounds().map_or(F::one(), |bounds| bounds.initial());
    ///     let bounds = LineSearchBounds::new(initial.min(cap), cap);
    ///     context.with_restricted_bounds(bounds, |context| search.search(context))
    /// }
    /// ```
    pub fn with_restricted_bounds<R>(
        &mut self,
        bounds: LineSearchBounds<F>,
        run: impl FnOnce(&mut LineSearchContext<'_, P, V, F>) -> R,
    ) -> R {
        let max = self
            .bounds
            .map_or(bounds.max, |active| active.max.min(bounds.max));
        run(&mut LineSearchContext {
            problem: &mut *self.problem,
            bounds: Some(LineSearchBounds::new(bounds.initial.min(max), max)),
            ..*self
        })
    }

    #[inline]
    pub(crate) fn with_feasible_trials(
        mut self,
        bounds: LineSearchBounds<F>,
        feasible: fn(&P, &V) -> bool,
    ) -> Self {
        self.bounds = Some(bounds);
        self.feasible = Some(feasible);
        self
    }

    /// Parameter at the start of the ray.
    pub fn param(&self) -> &'a V {
        self.param
    }

    /// Objective value at the start of the ray.
    pub fn cost(&self) -> F {
        self.cost
    }

    /// Gradient at the start of the ray.
    pub fn gradient(&self) -> &'a V {
        self.gradient
    }

    /// Direction of the ray.
    pub fn direction(&self) -> &'a V {
        self.direction
    }

    /// Active initial step and limit, when present.
    pub fn bounds(&self) -> Option<LineSearchBounds<F>> {
        self.bounds
    }

    /// Authoritative evaluation counts, including all probes so far.
    pub fn counts(&self) -> &EvalCounts {
        self.problem.counts()
    }

    /// Construct a trial at a finite, nonnegative step.
    ///
    /// Returns `None` when the step exceeds the supplied limit or the
    /// resulting point fails the solver's feasibility check.
    pub fn trial(&mut self, step: F) -> Option<LineSearchTrial<'_, P, V, F>>
    where
        V: ScaledAdd<F> + Clone,
    {
        self.trial_reusing(step, &mut None)
    }

    /// Construct a checked trial using a reusable parameter buffer.
    ///
    /// With existing storage, this writes the point using
    /// [`ScaledAdd::assign_scaled_add`]. A valid trial takes ownership of
    /// the buffer. Return a rejected trial's storage with
    /// [`LineSearchTrial::into_param`] before constructing the next trial.
    /// When this method returns `None`, any existing storage stays in
    /// `buffer`, though its contents may have changed.
    pub fn trial_reusing(
        &mut self,
        step: F,
        buffer: &mut Option<V>,
    ) -> Option<LineSearchTrial<'_, P, V, F>>
    where
        V: ScaledAdd<F> + Clone,
    {
        if !(step.is_finite() && step >= F::zero() && self.step_in_bounds(step))
        {
            return None;
        }

        let param = match buffer.take() {
            Some(mut param) => {
                param.assign_scaled_add(self.param, step, self.direction);
                param
            }
            None => {
                let mut param = self.param.clone();
                param.scaled_add(step, self.direction);
                param
            }
        };
        if !self.point_is_feasible(&param) {
            *buffer = Some(param);
            return None;
        }
        Some(LineSearchTrial {
            problem: self.problem,
            step,
            param,
        })
    }

    #[inline]
    fn step_in_bounds(&self, step: F) -> bool {
        self.bounds
            .is_none_or(|bounds| F::zero() <= step && step <= bounds.max)
    }

    #[inline]
    fn point_is_feasible(&self, param: &V) -> bool {
        self.feasible
            .is_none_or(|check| check(self.problem.inner(), param))
    }

    // Built-in strategies construct their trials in reusable backend buffers.
    #[inline]
    fn allows_trial(&self, step: F, param: &V) -> bool {
        self.step_in_bounds(step) && self.point_is_feasible(param)
    }
}

/// A trial on a [`LineSearchContext`]'s ray, ready for counted callbacks.
pub struct LineSearchTrial<'a, P, V, F: Scalar = f64> {
    problem: &'a mut Problem<P>,
    step: F,
    param: V,
}

impl<P, V, F: Scalar> LineSearchTrial<'_, P, V, F> {
    /// Step used to construct this trial.
    pub fn step(&self) -> F {
        self.step
    }

    /// Trial parameter supplied to callbacks.
    pub fn param(&self) -> &V {
        &self.param
    }

    /// Recover the trial's parameter buffer for reuse.
    pub fn into_param(self) -> V {
        self.param
    }

    /// Select the trial together with its objective value.
    ///
    /// Supply the gradient here if it was also evaluated at this trial.
    pub fn accept(
        self,
        cost: F,
        gradient: Option<V>,
    ) -> LineSearchResult<V, F> {
        LineSearchResult::Accepted {
            step: self.step,
            param: self.param,
            cost,
            gradient,
        }
    }
}
impl<P, V, F> LineSearchTrial<'_, P, V, F>
where
    F: Scalar,
    P: CostFunction<Param = V, Output = F>,
{
    /// Evaluate the objective with the usual problem accounting.
    pub fn cost(&mut self) -> Result<F, P::Error> {
        self.problem.cost(&self.param)
    }
}
impl<P, V, F> LineSearchTrial<'_, P, V, F>
where
    F: Scalar,
    P: CostFunction<Param = V, Output = F> + Gradient<Gradient = V>,
{
    /// Evaluate the gradient with the usual problem accounting.
    pub fn gradient(&mut self) -> Result<V, P::Error> {
        self.problem.gradient(&self.param)
    }

    /// Evaluate cost and gradient together, charging both categories.
    pub fn cost_and_gradient(&mut self) -> Result<(F, V), P::Error> {
        self.problem.cost_and_gradient(&self.param)
    }

    /// Evaluate the gradient using an existing buffer.
    pub fn gradient_into(&mut self, out: &mut V) -> Result<(), P::Error> {
        self.problem.gradient_into(&self.param, out)
    }

    /// Evaluate both values, reusing the gradient buffer.
    pub fn cost_and_gradient_into(
        &mut self,
        out: &mut V,
    ) -> Result<F, P::Error> {
        self.problem.cost_and_gradient_into(&self.param, out)
    }
}

/// Search along a ray in a supplied descent direction `d`.
///
/// The caller supplies the origin and direction. Implementations use
/// [`LineSearchContext::trial`] to evaluate candidates. On a bounded ray,
/// start from [`LineSearchBounds::initial`] within any tighter configured
/// limits. A strategy can accept sufficient decrease at the upper limit
/// when curvature cannot be satisfied there.
///
/// Evaluation requests are counted on [`Problem`], including failed
/// callbacks. Pass the original callback error through as `Err`. On
/// exhaustion, return a usable evaluated trial or [`LineSearchResult::Failed`].
pub trait LineSearch<P, V, F: Scalar = f64> {
    /// Hard-abort error type, normally the problem's error.
    type Error;

    /// Reset evolving history for a fresh solve while preserving settings.
    ///
    /// Stateful strategies restore their configured starting state. Exact
    /// continuation preserves strategy history and skips this hook.
    fn reset(&mut self) {}

    /// Select a step or report a soft failure.
    fn search(
        &mut self,
        context: &mut LineSearchContext<'_, P, V, F>,
    ) -> Result<LineSearchResult<V, F>, Self::Error>;
}

/// Constant step size, useful when the caller knows a suitable fixed step.
/// A bounded search caps the configured step at the supplied maximum.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Constant<F = f64>(pub F);

impl<F: Scalar> Constant<F> {
    /// Constant step of size `alpha`.
    pub fn new(alpha: F) -> Self {
        Self(alpha)
    }
}

impl<P, V, F> LineSearch<P, V, F> for Constant<F>
where
    P: CostFunction,
    F: Scalar,
{
    type Error = P::Error;

    #[inline]
    fn search(
        &mut self,
        context: &mut LineSearchContext<'_, P, V, F>,
    ) -> Result<LineSearchResult<V, F>, Self::Error> {
        Ok(match context.bounds {
            Some(bounds) if self.0.is_finite() && self.0 > F::zero() => {
                LineSearchResult::Step(self.0.min(bounds.max))
            }
            Some(_) => LineSearchResult::Failed,
            None => LineSearchResult::Step(self.0),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    struct Cancelled;

    struct StrictDomain;

    impl CostFunction for StrictDomain {
        type Param = [f64; 1];
        type Output = f64;
        type Error = Cancelled;

        fn cost(&self, param: &[f64; 1]) -> Result<f64, Cancelled> {
            assert_eq!(*param, [0.5]);
            Err(Cancelled)
        }
    }

    #[test]
    fn ray_trials_check_the_point_before_charging_the_callback() {
        let mut problem = Problem::new(StrictDomain);
        let mut context =
            LineSearchContext::new(&mut problem, &[0.0], 1.0, &[-1.0], &[1.0])
                .with_feasible_trials(
                    LineSearchBounds::new(1.0, 1.0),
                    |_, param| (0.0..=0.5).contains(&param[0]),
                );

        // The step fits the interval, but the point lies outside the domain.
        assert!(context.trial(0.75).is_none());
        assert_eq!(context.counts().cost_evals, 0);
        assert_eq!(context.trial(0.5).unwrap().cost(), Err(Cancelled));
        assert_eq!(context.counts().cost_evals, 1);

        // Built-in retries apply the same gate when reusing their own buffer.
        assert_eq!(Backtracking::new().search(&mut context), Err(Cancelled));
        assert_eq!(context.counts().cost_evals, 2);
    }

    #[test]
    fn scoped_bounds_can_be_installed_and_nested() {
        let mut problem = Problem::new(StrictDomain);
        let mut context =
            LineSearchContext::new(&mut problem, &[0.0], 1.0, &[-1.0], &[1.0]);
        let outer = LineSearchBounds::new(0.25, 0.5);
        context.with_restricted_bounds(outer, |context| {
            assert_eq!(context.bounds(), Some(outer));
            context.with_restricted_bounds(
                LineSearchBounds::new(0.75, 1.0),
                |context| {
                    assert_eq!(
                        context.bounds(),
                        Some(LineSearchBounds::new(0.5, 0.5))
                    );
                    assert!(context.trial(0.75).is_none());
                },
            );
            assert_eq!(context.bounds(), Some(outer));
        });
        assert_eq!(context.bounds(), None);
        assert_eq!(context.counts().cost_evals, 0);
    }

    #[test]
    fn scoped_bounds_keep_feasibility_and_attempted_counts() {
        let mut problem = Problem::new(StrictDomain);
        let original = LineSearchBounds::new(1.0, 2.0);
        let restricted = LineSearchBounds::new(1.0, 1.0);
        let mut context =
            LineSearchContext::new(&mut problem, &[0.0], 1.0, &[-1.0], &[1.0])
                .with_feasible_trials(original, |_, param| param[0] <= 0.5);

        let failed = context.with_restricted_bounds(restricted, |context| {
            assert_eq!(context.bounds(), Some(restricted));
            assert!(context.trial(0.75).is_none());
            assert_eq!(*context.counts(), EvalCounts::default());
            LineSearchResult::<[f64; 1]>::Failed
        });
        assert_eq!(failed, LineSearchResult::Failed);
        assert_eq!(context.bounds(), Some(original));

        let result = context.with_restricted_bounds(restricted, |context| {
            Backtracking::new().search(context)
        });
        assert_eq!(result, Err(Cancelled));
        assert_eq!(context.bounds(), Some(original));
        assert_eq!(context.counts().cost_evals, 1);
        assert_eq!(context.trial(0.5).unwrap().cost(), Err(Cancelled));
        assert_eq!(context.counts().cost_evals, 2);
    }

    #[test]
    fn reusable_trials_keep_storage_across_rejections() {
        struct Quadratic;

        impl CostFunction for Quadratic {
            type Param = Vec<f64>;
            type Output = f64;
            type Error = std::convert::Infallible;

            fn cost(&self, param: &Vec<f64>) -> Result<f64, Self::Error> {
                Ok(param[0].powi(2))
            }
        }

        let mut problem = Problem::new(Quadratic);
        let x = vec![1.0];
        let direction = vec![-1.0];
        let gradient = vec![2.0];
        let mut context = LineSearchContext::new(
            &mut problem,
            &x,
            1.0,
            &gradient,
            &direction,
        )
        .with_feasible_trials(LineSearchBounds::new(1.0, 2.0), |_, param| {
            param[0] >= 0.0
        });
        let mut buffer = Some(vec![0.0]);
        let storage = buffer.as_ref().unwrap().as_ptr();

        assert!(context.trial_reusing(3.0, &mut buffer).is_none());
        assert!(context.trial_reusing(1.5, &mut buffer).is_none());
        assert_eq!(context.counts().cost_evals, 0);
        for denominator in 2..=41 {
            let mut trial = context
                .trial_reusing(1.0 / f64::from(denominator), &mut buffer)
                .unwrap();
            assert_eq!(trial.param().as_ptr(), storage);
            assert_eq!(trial.cost().unwrap(), (1.0 - trial.step()).powi(2));
            buffer = Some(trial.into_param());
        }
        let mut trial = context.trial_reusing(1.0, &mut buffer).unwrap();
        let cost = trial.cost().unwrap();
        assert!(
            matches!(trial.accept(cost, None), LineSearchResult::Accepted { param, cost: 0.0, .. } if param.as_ptr() == storage && param == [0.0])
        );
        assert_eq!(context.counts().cost_evals, 41);
    }
}
