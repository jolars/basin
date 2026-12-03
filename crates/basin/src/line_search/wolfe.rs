use crate::core::math::{Dot, Scalar, ScaledAdd};
use crate::core::problem::{CostFunction, Gradient};
use crate::line_search::{
    EvaluatedTrial, LineSearch, LineSearchContext, LineSearchResult,
    TrialWorkspace, trial_can_move,
};

/// Strong Wolfe with fused cost-and-gradient evaluation at every trial.
///
/// Construct by configuring [`Wolfe`] and calling
/// [`Wolfe::with_fused_evaluations`]. This uses the same Nocedal & Wright
/// Algorithms 3.5/3.6 (bracketing and bisection zoom) and accepted-point reuse.
/// Unlike ordinary [`Wolfe`], Armijo-rejected trials also request gradients.
/// Choose this strategy when a fused callback shares expensive intermediate
/// work; separate inexpensive costs and expensive gradients can favor `Wolfe`.
/// Hard evaluation errors propagate without retrying a separate callback.
///
/// # Backends
///
/// Supports the same `ScaledAdd<F> + Dot<F> + Clone` parameter types as
/// [`Wolfe`]: `Vec<F>`, nalgebra `DVector<F>`, ndarray `Array1<F>`, and faer
/// `Col<F>`, with both `f32` and `f64`.
///
/// # Examples
///
/// ```
/// use basin::{Tnc, Wolfe};
/// let search = Wolfe::<f64>::new().max_iter(60).with_fused_evaluations();
/// let solver = Tnc::<_, Vec<f64>>::with_line_search(search);
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FusedWolfe<F: Scalar = f64> {
    search: Wolfe<F>,
}

impl<F: Scalar> Default for FusedWolfe<F> {
    fn default() -> Self {
        Wolfe::new().with_fused_evaluations()
    }
}

impl<P, V, F> LineSearch<P, V, F> for FusedWolfe<F>
where
    F: Scalar,
    P: CostFunction<Param = V, Output = F> + Gradient<Gradient = V>,
    V: ScaledAdd<F> + Dot<F> + Clone,
{
    type Error = P::Error;

    fn search(
        &mut self,
        context: &mut LineSearchContext<'_, P, V, F>,
    ) -> Result<LineSearchResult<V, F>, Self::Error> {
        self.search.run(context, true)
    }
}

/// Strong Wolfe line search via bracketing + bisection-based zoom.
///
/// Searches for an `α > 0` along the caller-supplied descent direction `d`
/// satisfying both
///
/// * Armijo (sufficient decrease): `f(x + α d) ≤ f(x) + c1 · α · ∇f(x)ᵀd`
/// * Strong curvature: `|∇f(x + α d)ᵀd| ≤ c2 · |∇f(x)ᵀd|`
///
/// Defaults are the quasi-Newton conventions from Nocedal & Wright §3.5
/// (`c1 = 1e-4`, `c2 = 0.9`) and `α_init = 1.0` so BFGS gets the unit step
/// it expects asymptotically.
///
/// Algorithms 3.5 (bracketing) and 3.6 (zoom) from Nocedal & Wright. The
/// zoom phase uses bisection (always-progress, no interpolation pitfalls);
/// cubic-interpolation in zoom is a possible future perf improvement.
///
/// Accepted trials carry the objective and gradient for reuse. By default,
/// trials that fail Armijo request only the objective.
/// [`Self::with_fused_evaluations`] evaluates cost and gradient together at
/// every trial. If bracketing or zoom exhausts its iterations, the search may
/// accept an evaluated trial with sufficient decrease even if curvature is
/// unsatisfied. It reports [`LineSearchResult::Failed`] when it has no usable
/// trial.
///
/// # Configuration
///
/// Construct with [`Self::new`] or [`Self::default`], then use the builders or
/// assign public fields. Destructuring requires `..`. Future controls must
/// default to behavior compatible with existing constructors.
///
/// Struct literals, including update syntax, are unavailable outside Basin:
///
/// ```compile_fail,E0639
/// use basin::Wolfe;
///
/// let search = Wolfe::<f64> {
///     max_iter: 50,
///     ..Wolfe::new()
/// };
/// ```
///
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Wolfe<F = f64> {
    /// Armijo slope coefficient in `(0, 1)`. Default `1e-4` (N&W §3.5).
    pub c1: F,
    /// Strong-curvature coefficient in `(c1, 1)`. Default `0.9`.
    pub c2: F,
    /// Initial trial step. Default `1.0` so quasi-Newton solvers get the
    /// unit step they expect asymptotically.
    pub alpha_init: F,
    /// Upper bound on the bracketing trial step. Default `10.0`.
    pub alpha_max: F,
    /// Maximum bracketing or zoom iterations before bailing. Default `25`.
    pub max_iter: u32,
}

impl<F: Scalar> Default for Wolfe<F> {
    fn default() -> Self {
        Self {
            c1: F::from_f64(1e-4).unwrap(),
            c2: F::from_f64(0.9).unwrap(),
            alpha_init: F::one(),
            alpha_max: F::from_f64(10.0).unwrap(),
            max_iter: 25,
        }
    }
}

impl<F: Scalar> Wolfe<F> {
    /// Strong-Wolfe line search with the Nocedal & Wright defaults
    /// (`c1 = 1e-4`, `c2 = 0.9`, `α_init = 1.0`, `α_max = 10.0`,
    /// `max_iter = 25`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Configure the sufficient decrease coefficient.
    /// Uses the same mathematical condition and validation as the original setting.
    pub fn with_sufficient_decrease_coefficient(mut self, c1: F) -> Self {
        assert!(F::zero() < c1 && c1 < F::one(), "c1 must be in (0, 1)");
        self.c1 = c1;
        self
    }

    /// Configure the curvature coefficient.
    /// Uses the same mathematical condition and validation as the original setting.
    pub fn with_curvature_coefficient(mut self, c2: F) -> Self {
        assert!(F::zero() < c2 && c2 < F::one(), "c2 must be in (0, 1)");
        self.c2 = c2;
        self
    }

    /// Override the initial trial step. Panics if not strictly positive.
    pub fn alpha_init(mut self, alpha_init: F) -> Self {
        assert!(alpha_init > F::zero(), "alpha_init must be > 0");
        self.alpha_init = alpha_init;
        self
    }

    /// Override the maximum trial step. Panics if not strictly positive.
    pub fn alpha_max(mut self, alpha_max: F) -> Self {
        assert!(alpha_max > F::zero(), "alpha_max must be > 0");
        self.alpha_max = alpha_max;
        self
    }

    /// Override the bracketing or zoom iteration cap.
    pub fn max_iter(mut self, max_iter: u32) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Evaluate cost and gradient together at every trial, including rejected
    /// trials. Configure the search before selecting this strategy.
    ///
    /// Returns a separate strategy so the original Wolfe configuration and
    /// serialized checkpoint layout remain unchanged.
    pub fn with_fused_evaluations(self) -> FusedWolfe<F> {
        FusedWolfe { search: self }
    }
}

impl<P, V, F> LineSearch<P, V, F> for Wolfe<F>
where
    F: Scalar,
    P: CostFunction<Param = V, Output = F> + Gradient<Gradient = V>,
    V: ScaledAdd<F> + Dot<F> + Clone,
{
    type Error = P::Error;

    fn search(
        &mut self,
        context: &mut LineSearchContext<'_, P, V, F>,
    ) -> Result<LineSearchResult<V, F>, Self::Error> {
        self.run(context, false)
    }
}

impl<F: Scalar> Wolfe<F> {
    fn run<P, V>(
        &self,
        context: &mut LineSearchContext<'_, P, V, F>,
        fused: bool,
    ) -> Result<LineSearchResult<V, F>, P::Error>
    where
        P: CostFunction<Param = V, Output = F> + Gradient<Gradient = V>,
        V: ScaledAdd<F> + Dot<F> + Clone,
    {
        if let Some(bounds) = context.bounds {
            let max = self.alpha_max.min(bounds.max);
            if !(max.is_finite() && max > F::zero()) {
                return Ok(LineSearchResult::Failed);
            }
            let search = Self {
                alpha_init: bounds.initial.min(max),
                alpha_max: max,
                ..*self
            };
            search.search_ray(context, fused)
        } else {
            self.search_ray(context, fused)
        }
    }

    fn search_ray<P, V>(
        &self,
        context: &mut LineSearchContext<'_, P, V, F>,
        fused: bool,
    ) -> Result<LineSearchResult<V, F>, P::Error>
    where
        P: CostFunction<Param = V, Output = F> + Gradient<Gradient = V>,
        V: ScaledAdd<F> + Dot<F> + Clone,
    {
        if self.max_iter == 0 {
            return Ok(LineSearchResult::Failed);
        }
        let param = context.param;
        let cost = context.cost;
        let gradient = context.gradient;
        let direction = context.direction;
        let phi0 = cost;
        let phi0_prime = gradient.dot(direction);

        // If `direction` is not a descent direction (or `phi0_prime` is
        // NaN), bail with α = 0 rather than looping forever. Written
        // positively so NaN routes here too: `NaN < 0.0` is false.
        if phi0_prime >= F::zero() || phi0_prime.is_nan() {
            return Ok(LineSearchResult::Step(F::zero()));
        }

        let two = F::from_f64(2.0).unwrap();
        let mut alpha_prev = F::zero();
        let mut phi_prev = phi0;
        let mut alpha = self.alpha_init.min(self.alpha_max);

        let mut work = TrialWorkspace::new();
        for i in 0..self.max_iter {
            let trial = work.trial_param(param, alpha, direction);
            if !context.allows_trial(alpha, &trial) {
                return Ok(LineSearchResult::Failed);
            }
            let (phi, fused_gradient) = if fused {
                let (phi, g) = context
                    .problem
                    .cost_and_gradient_reusing(&trial, work.gradient.take())?;
                (phi, Some(g))
            } else {
                (context.problem.cost(&trial)?, None)
            };

            // Armijo failed OR φ stopped decreasing → minimum is in
            // (alpha_prev, alpha). Hand to zoom.
            if !(phi.is_finite() && phi <= phi0 + self.c1 * alpha * phi0_prime)
                || (i > 0 && phi >= phi_prev)
            {
                work.param = Some(trial);
                if fused_gradient.is_some() {
                    work.gradient = fused_gradient;
                }
                return self.zoom(
                    context,
                    phi0_prime,
                    (alpha_prev, phi_prev),
                    alpha,
                    work,
                    fused,
                );
            }

            let g_trial = if let Some(g) = fused_gradient {
                g
            } else {
                context
                    .problem
                    .gradient_reusing(&trial, work.gradient.take())?
            };
            let phi_prime = g_trial.dot(direction);

            // Strong curvature satisfied → accept.
            if phi_prime.abs() <= -self.c2 * phi0_prime {
                return Ok(LineSearchResult::with_evaluation(
                    alpha, trial, phi, g_trial,
                ));
            }

            let usable = alpha.is_finite()
                && alpha > F::zero()
                && phi_prime.is_finite()
                && (phi < phi0
                    || (phi == phi0
                        && trial_can_move(param, alpha, direction)));
            work.record(
                EvaluatedTrial {
                    step: alpha,
                    param: trial,
                    cost: phi,
                    gradient: g_trial,
                },
                usable,
            );

            // Slope flipped sign → minimum is in (alpha, alpha_prev). Note
            // the swapped argument order so `alpha_lo < alpha_hi` is *not*
            // assumed inside zoom (matches N&W).
            if phi_prime >= F::zero() {
                return self.zoom(
                    context,
                    phi0_prime,
                    (alpha, phi),
                    alpha_prev,
                    work,
                    fused,
                );
            }

            alpha_prev = alpha;
            phi_prev = phi;
            // Expansion: double, capped at alpha_max.
            let next_alpha = (alpha * two).min(self.alpha_max);
            if next_alpha == alpha {
                break;
            }
            alpha = next_alpha;
        }

        Ok(work.accept_fallback())
    }

    /// Zoom on bracket `(alpha_lo, alpha_hi)` with `φ(alpha_lo) = phi_lo`.
    /// `alpha_hi` may be either side of `alpha_lo`; the algorithm only
    /// requires that the bracket contains a Wolfe-satisfying step.
    fn zoom<P, V>(
        &self,
        context: &mut LineSearchContext<'_, P, V, F>,
        phi0_prime: F,
        (mut alpha_lo, mut phi_lo): (F, F),
        mut alpha_hi: F,
        mut work: TrialWorkspace<V, F>,
        fused: bool,
    ) -> Result<LineSearchResult<V, F>, P::Error>
    where
        P: CostFunction<Param = V, Output = F> + Gradient<Gradient = V>,
        V: ScaledAdd<F> + Dot<F> + Clone,
    {
        let param = context.param;
        let direction = context.direction;
        let phi0 = context.cost;
        let half = F::from_f64(0.5).unwrap();
        for _ in 0..self.max_iter {
            // Bisection. Cubic-safeguarded interpolation would converge
            // faster but is brittle; bisection always halves the bracket.
            let alpha_j = half * (alpha_lo + alpha_hi);

            let trial = work.trial_param(param, alpha_j, direction);
            if !context.allows_trial(alpha_j, &trial) {
                return Ok(LineSearchResult::Failed);
            }
            let (phi_j, fused_gradient) = if fused {
                let (phi, g) = context
                    .problem
                    .cost_and_gradient_reusing(&trial, work.gradient.take())?;
                (phi, Some(g))
            } else {
                (context.problem.cost(&trial)?, None)
            };

            if !(phi_j.is_finite()
                && phi_j <= phi0 + self.c1 * alpha_j * phi0_prime)
                || phi_j >= phi_lo
            {
                alpha_hi = alpha_j;
                work.param = Some(trial);
                if fused_gradient.is_some() {
                    work.gradient = fused_gradient;
                }
            } else {
                let g_j = if let Some(g) = fused_gradient {
                    g
                } else {
                    context
                        .problem
                        .gradient_reusing(&trial, work.gradient.take())?
                };
                let phi_j_prime = g_j.dot(direction);

                if phi_j_prime.abs() <= -self.c2 * phi0_prime {
                    return Ok(LineSearchResult::with_evaluation(
                        alpha_j, trial, phi_j, g_j,
                    ));
                }
                let usable = alpha_j.is_finite()
                    && alpha_j > F::zero()
                    && phi_j_prime.is_finite()
                    && (phi_j < phi0
                        || trial_can_move(param, alpha_j, direction));
                work.record(
                    EvaluatedTrial {
                        step: alpha_j,
                        param: trial,
                        cost: phi_j,
                        gradient: g_j,
                    },
                    usable,
                );

                if phi_j_prime * (alpha_hi - alpha_lo) >= F::zero() {
                    alpha_hi = alpha_lo;
                }
                alpha_lo = alpha_j;
                phi_lo = phi_j;
            }

            // Bracket collapsed: return the best α we have.
            if (alpha_hi - alpha_lo).abs()
                <= F::epsilon() * alpha_hi.abs().max(F::one())
            {
                break;
            }
        }

        Ok(work.accept_fallback())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Problem;

    /// Simple 1D quadratic via Vec<f64>: f(x) = (x[0] - 3)^2.
    /// Minimum at x = 3, ∇f = 2(x - 3).
    struct Quadratic;

    impl crate::Constraints for Quadratic {
        type Set = crate::NoConstraints;
        fn constraints(
            &self,
        ) -> <Self::Set as crate::ConstraintDescription>::Borrowed<'_> {
            crate::ConstraintSet::new()
        }
    }
    impl CostFunction for Quadratic {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = std::convert::Infallible;
        fn cost(&self, x: &Vec<f64>) -> Result<f64, std::convert::Infallible> {
            Ok((x[0] - 3.0).powi(2))
        }
    }

    impl Gradient for Quadratic {
        type Gradient = Vec<f64>;
        fn gradient(
            &self,
            x: &Vec<f64>,
        ) -> Result<Vec<f64>, std::convert::Infallible> {
            Ok(vec![2.0 * (x[0] - 3.0)])
        }
    }

    #[test]
    fn satisfies_strong_wolfe_on_quadratic() {
        let mut p = Problem::new(Quadratic);
        let x = vec![0.0];
        let f0 = p.cost(&x).unwrap();
        let g = p.gradient(&x).unwrap();
        let d = vec![-g[0]]; // = +6, descent direction since g[0] = -6
        let mut ls = Wolfe::new();
        let alpha = ls
            .search(&mut LineSearchContext::new(&mut p, &x, f0, &g, &d))
            .unwrap()
            .step()
            .unwrap();

        assert!(alpha > 0.0);

        // Verify Armijo and strong curvature at the returned α.
        let c1 = 1e-4;
        let c2 = 0.9;
        let mut x_new = x.clone();
        x_new[0] += alpha * d[0];
        let f_new = p.cost(&x_new).unwrap();
        let g_new = p.gradient(&x_new).unwrap();
        let g0_dot_d = g[0] * d[0];
        let gnew_dot_d = g_new[0] * d[0];

        assert!(
            f_new <= f0 + c1 * alpha * g0_dot_d + 1e-12,
            "Armijo failed: f_new={f_new}, threshold={}",
            f0 + c1 * alpha * g0_dot_d,
        );
        assert!(
            gnew_dot_d.abs() <= -c2 * g0_dot_d + 1e-12,
            "Strong curvature failed: |g_new·d|={}, threshold={}",
            gnew_dot_d.abs(),
            -c2 * g0_dot_d,
        );
    }

    #[test]
    fn unit_step_accepted_when_quadratic_minimum_inside_bracket() {
        // For a 1D quadratic with minimum at x_min=3, starting at x=0 with
        // d = -g = 6, the exact line minimum is α* = 0.5. Wolfe should land
        // close to it with strong curvature.
        let mut p = Problem::new(Quadratic);
        let x = vec![0.0];
        let f0 = p.cost(&x).unwrap();
        let g = p.gradient(&x).unwrap();
        let d = vec![6.0];
        let mut ls = Wolfe::new();
        let alpha = ls
            .search(&mut LineSearchContext::new(&mut p, &x, f0, &g, &d))
            .unwrap()
            .step()
            .unwrap();

        // Strong curvature with c2=0.9 admits a wide range; just check we
        // ended up reasonably close to the line minimum.
        assert!(
            (alpha - 0.5).abs() < 0.5,
            "expected α near 0.5, got {alpha}",
        );
    }
}
