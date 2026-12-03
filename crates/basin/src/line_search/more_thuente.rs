/// Native search exit predicates and bracket observations.
pub mod diagnostics;
use diagnostics::{Bracket, SearchExit, SearchTrial, Trace, TracedMoreThuente};

use crate::core::math::{Dot, Scalar, ScaledAdd, ScaledAddOutcome};
use crate::core::problem::{CostFunction, Gradient};
use crate::line_search::{
    EvaluatedTrial, LineSearch, LineSearchContext, LineSearchResult,
    TrialWorkspace, trial_can_move,
};

/// Moré–Thuente line search: port of MINPACK-2's `dcsrch` + `dcstep`.
///
/// Finds an `α > 0` along the caller-supplied descent direction `d`
/// satisfying both the strong-Wolfe conditions:
///
/// * Armijo (sufficient decrease): `f(x + α d) ≤ f(x) + ftol · α · ∇f(x)ᵀd`
/// * Strong curvature: `|∇f(x + α d)ᵀd| ≤ gtol · |∇f(x)ᵀd|`
///
/// Same exit criteria as the strong-Wolfe `Wolfe` line search, but the
/// stepping strategy is different: rather than bisection, this uses
/// the safeguarded cubic and quadratic interpolation of Moré & Thuente
/// 1994 (ACM TOMS 20(3)). The algorithm maintains a bracketing
/// interval `[stx, sty]` containing a Wolfe-satisfying step, computes
/// a cubic-interpolation trial step from the function and derivative
/// values at the bracket endpoints, and safeguards against bad
/// extrapolations.
///
/// **Why this exists alongside `Wolfe`.** L-BFGS-B v3.0's iteration
/// trajectory is locked to this specific line search. Strong-Wolfe via
/// bisection (basin's `Wolfe`) selects different valid Wolfe steps, so
/// iterates diverge from the Fortran reference after the first line
/// search. `MoreThuente` is what unlocks bit-for-bit comparison with
/// `references/lbfgsb-v3.0/`.
///
/// **Conventions.** Parameter names (`ftol`, `gtol`, `xtol`) match the
/// Moré–Thuente paper and the Fortran source. The strong-Wolfe `c1`
/// and `c2` correspond to `ftol` and `gtol` respectively.
///
/// **Defaults match L-BFGS-B's `lnsrlb` caller** (`ftol = 1e-3`,
/// `gtol = 0.9`, `xtol = 0.1`, `stpmin = 0`, `stpmax = 1e10`) rather
/// than the looser MINPACK-2 standalone defaults. This is the
/// load-bearing choice for L-BFGS-B parity.
///
/// At the evaluation cap, the search accepts a usable evaluated step that
/// gives sufficient decrease. It reports [`LineSearchResult::Failed`] if no
/// such step is available. Native warnings can still select a positive
/// evaluated step under the original warning rules.
///
/// **Reference.** `references/lbfgsb-v3.0/lbfgsb.f` lines 3347–3948
/// (`dcsrch` and `dcstep`). MINPACK-1 1983, MINPACK-2 1993; J. J. Moré
/// and D. J. Thuente, *Line search algorithms with guaranteed
/// sufficient decrease*, ACM TOMS 20(3), 1994.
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
/// use basin::MoreThuente;
///
/// let search = MoreThuente::<f64> {
///     maxfev: 50,
///     ..MoreThuente::new()
/// };
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct MoreThuente<F = f64> {
    /// Sufficient-decrease (Armijo) coefficient. Default `1e-3`
    /// (Fortran `lnsrlb` constant). Strong-Wolfe `c1` analog.
    pub ftol: F,
    /// Curvature coefficient. Default `0.9` (Fortran `lnsrlb`
    /// constant). Strong-Wolfe `c2` analog.
    pub gtol: F,
    /// Relative tolerance on the bracket width: exits with
    /// `xtol`-warning if the bracket has collapsed to relative size
    /// `≤ xtol`. Default `0.1` (Fortran `lnsrlb` constant).
    pub xtol: F,
    /// Initial trial step. The search grows it within the step bounds if
    /// the backend detects that the update leaves the parameter unchanged.
    /// Default `1.0` (the quasi-Newton unit step).
    pub alpha_init: F,
    /// Hard lower bound on the step. Default `0.0`.
    pub stpmin: F,
    /// Hard upper bound on the step. Default `1e10` (Fortran `big`).
    /// A bounded search intersects this with the caller's
    /// feasible step limit for each invocation.
    pub stpmax: F,
    /// Safety cap on function evaluations. Default `20`. The Moré–
    /// Thuente warning conditions normally terminate well before
    /// this; the cap exists to bound pathological inputs.
    pub maxfev: u32,
}

impl<F: Scalar> Default for MoreThuente<F> {
    fn default() -> Self {
        Self {
            ftol: F::from_f64(1.0e-3).unwrap(),
            gtol: F::from_f64(0.9).unwrap(),
            xtol: F::from_f64(0.1).unwrap(),
            alpha_init: F::one(),
            stpmin: F::zero(),
            stpmax: F::from_f64(1.0e10).unwrap(),
            maxfev: 20,
        }
    }
}

impl<F: Scalar> MoreThuente<F> {
    /// Wrap this unchanged configuration in opt-in native diagnostic storage.
    /// Recording adds no callbacks and preserves the original configuration's
    /// settings and serde representation.
    pub fn with_trial_diagnostics(self, enabled: bool) -> TracedMoreThuente<F> {
        TracedMoreThuente::new(self).with_trial_diagnostics(enabled)
    }

    /// Moré–Thuente with L-BFGS-B's `lnsrlb` defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Configure the sufficient decrease coefficient.
    /// Uses the same mathematical condition and validation as the original setting.
    pub fn with_sufficient_decrease_coefficient(mut self, ftol: F) -> Self {
        assert!(
            F::zero() < ftol && ftol < F::one(),
            "ftol must be in (0, 1)"
        );
        self.ftol = ftol;
        self
    }

    /// Configure the curvature coefficient.
    /// Uses the same mathematical condition and validation as the original setting.
    pub fn with_curvature_coefficient(mut self, gtol: F) -> Self {
        assert!(
            F::zero() < gtol && gtol < F::one(),
            "gtol must be in (0, 1)"
        );
        self.gtol = gtol;
        self
    }

    /// Configure the relative bracket tolerance.
    /// Uses the same mathematical condition and validation as the original setting.
    pub fn with_relative_bracket_tolerance(mut self, xtol: F) -> Self {
        assert!(xtol >= F::zero(), "xtol must be ≥ 0");
        self.xtol = xtol;
        self
    }

    /// Override the initial trial step. Panics if not strictly positive.
    pub fn alpha_init(mut self, alpha_init: F) -> Self {
        assert!(alpha_init > F::zero(), "alpha_init must be > 0");
        self.alpha_init = alpha_init;
        self
    }

    /// Override the step lower bound. Panics if `< 0`.
    pub fn stpmin(mut self, stpmin: F) -> Self {
        assert!(stpmin >= F::zero(), "stpmin must be ≥ 0");
        self.stpmin = stpmin;
        self
    }

    /// Override the step upper bound. Panics if `< stpmin`.
    pub fn stpmax(mut self, stpmax: F) -> Self {
        assert!(stpmax > F::zero(), "stpmax must be > 0");
        self.stpmax = stpmax;
        self
    }

    /// Override the function-evaluation cap.
    pub fn maxfev(mut self, maxfev: u32) -> Self {
        self.maxfev = maxfev;
        self
    }
}

impl<F: Scalar> MoreThuente<F> {
    fn run<P, V>(
        &self,
        context: &mut LineSearchContext<'_, P, V, F>,
        trace: &mut Trace<F>,
    ) -> Result<LineSearchResult<V, F>, P::Error>
    where
        P: CostFunction<Param = V, Output = F> + Gradient<Gradient = V>,
        V: ScaledAdd<F> + Dot<F> + Clone,
    {
        if let Some(bounds) = context.bounds {
            let max = self.stpmax.min(bounds.max);
            if !(max.is_finite() && max > F::zero() && self.stpmin <= max) {
                trace.reset();
                trace.record_exit(SearchExit::InvalidBounds, None);
                return Ok(LineSearchResult::Failed);
            }
            let search = Self {
                alpha_init: bounds.initial.max(self.stpmin).min(max),
                stpmax: max,
                ..*self
            };
            search.search_ray(context, trace)
        } else {
            self.search_ray(context, trace)
        }
    }

    fn search_ray<P, V>(
        &self,
        context: &mut LineSearchContext<'_, P, V, F>,
        trace: &mut Trace<F>,
    ) -> Result<LineSearchResult<V, F>, P::Error>
    where
        P: CostFunction<Param = V, Output = F> + Gradient<Gradient = V>,
        V: ScaledAdd<F> + Dot<F> + Clone,
    {
        let param = context.param;
        let cost = context.cost;
        let gradient = context.gradient;
        let direction = context.direction;
        trace.reset();
        if self.maxfev == 0 {
            trace.record_exit(SearchExit::Exhausted, None);
            return Ok(LineSearchResult::Failed);
        }
        let zero = F::zero();
        let p5 = F::from_f64(0.5).unwrap();
        let p66 = F::from_f64(0.66).unwrap();
        let xtrapl = F::from_f64(1.1).unwrap();
        let xtrapu = F::from_f64(4.0).unwrap();

        let finit = cost;
        let ginit = gradient.dot(direction);

        // Initial-derivative checks (Fortran START block, lines 3497–3512).
        // Defensive: catch ascent direction or non-finite slope. The
        // `!is_finite()` guard routes NaN here too.
        if !ginit.is_finite() || ginit >= zero {
            trace.record_exit(SearchExit::InvalidInitial, Some(zero));
            return Ok(LineSearchResult::Step(zero));
        }
        if !(self.alpha_init >= self.stpmin && self.alpha_init <= self.stpmax) {
            trace.record_exit(SearchExit::InvalidInitial, Some(zero));
            return Ok(LineSearchResult::Step(zero));
        }

        // Expand rounded-away trials. If expansion overflows, bisect
        // between the last unchanged step and the non-finite trial.
        let mut stp = self.alpha_init;
        let mut trial = param.clone();
        let expansion_limit = self.stpmax.min(F::max_value());
        let mut unchanged = zero;
        let mut non_finite = None;
        loop {
            let next = match trial.scaled_add_trial(stp, direction) {
                ScaledAddOutcome::Unchanged => {
                    unchanged = stp;
                    match non_finite {
                        Some(upper) => stp + p5 * (upper - stp),
                        None => (stp + stp).min(expansion_limit),
                    }
                }
                ScaledAddOutcome::NonFinite { .. } => {
                    non_finite = Some(stp);
                    (unchanged + p5 * (stp - unchanged)).max(self.stpmin)
                }
                ScaledAddOutcome::Changed | ScaledAddOutcome::Unknown => break,
            };
            if next <= unchanged || non_finite == Some(next) {
                trace.record_exit(SearchExit::Warning, None);
                return Ok(LineSearchResult::Failed);
            }
            stp = next;
            trial.clone_from(param);
        }

        // Initialization (Fortran lines 3514–3541).
        let mut brackt = false;
        let mut stage: u8 = 1;
        let gtest = self.ftol * ginit;
        let mut width = self.stpmax - self.stpmin;
        let mut width1 = width / p5;

        let mut stx = zero;
        let mut fx = finit;
        let mut gx = ginit;
        let mut sty = zero;
        let mut fy = finit;
        let mut gy = ginit;
        let mut stmin = zero;
        let mut stmax = stp + xtrapu * stp;

        let mut work = TrialWorkspace::new();
        let mut first_trial = Some(trial);
        let mut endpoint_usable = false;
        let mut other_fallback = None;
        for _ in 0..self.maxfev {
            // Evaluate f(stp), g(stp): Fortran `task = 'FG'` callback.
            let trial = first_trial
                .take()
                .unwrap_or_else(|| work.trial_param(param, stp, direction));
            if !context.allows_trial(stp, &trial) {
                trace.record_exit(SearchExit::InvalidBounds, None);
                return Ok(LineSearchResult::Failed);
            }
            let counts_before = *context.counts();
            let result = context
                .problem
                .cost_and_gradient_reusing(&trial, work.gradient.take());
            let slope = result.as_ref().ok().map(|(_, g)| g.dot(direction));
            if trace.enabled {
                trace.trials.push(SearchTrial {
                    step: stp,
                    value: result
                        .as_ref()
                        .ok()
                        .map(|(f, _)| [*f, slope.unwrap()]),
                    sufficient_decrease_bound: finit + stp * gtest,
                    curvature_bound: self.gtol * (-ginit),
                    wolfe: None,
                    warnings: None,
                    before: Bracket {
                        best: [stx, fx, gx],
                        other: [sty, fy, gy],
                        interval: [stmin, stmax],
                        bracketed: brackt,
                        stage,
                    },
                    update: None,
                    interpolation_case: None,
                    modified_function: false,
                    counts_before,
                    counts_after: *context.counts(),
                });
            }
            let (f, g_full) = match result {
                Ok(value) => value,
                Err(error) => {
                    trace.record_exit(SearchExit::CallbackError, None);
                    return Err(error);
                }
            };
            let g = slope.unwrap();

            // Stage transition (Fortran lines 3572–3574).
            let ftest = finit + stp * gtest;
            if stage == 1 && f <= ftest && g >= zero {
                stage = 2;
            }

            // Warning and convergence tests (Fortran lines 3578–3594).
            //
            // Warning conditions and the convergence condition terminate the
            // search. Treating indistinguishable values at distinct steps as
            // a rounding warning avoids exhausting the evaluation budget when
            // the objective has reached its finite-precision floor.
            //
            // Warnings normally return the current `stp`; an indistinguishable
            // non-Armijo trial falls back to the bracket's best `stx`.
            // L-BFGS-B's `lnsrlb` routes `WARN`/`CONV` to its `NEW_X` path, so
            // a warning is not a failure.
            let warn_rounding = brackt && (stp <= stmin || stp >= stmax);
            let warn_no_resolution = stp != stx && f == fx && g == gx;
            let warn_xtol = brackt && stmax - stmin <= self.xtol * stmax;
            let warn_stpmax = stp == self.stpmax && f <= ftest && g <= gtest;
            let warn_stpmin = stp == self.stpmin && (f > ftest || g >= gtest);
            let converged = f <= ftest && g.abs() <= self.gtol * (-ginit);

            if trace.enabled {
                let record = trace.trials.last_mut().unwrap();
                record.wolfe =
                    Some([f <= ftest, g.abs() <= self.gtol * (-ginit)]);
                record.warnings = Some([
                    warn_rounding,
                    warn_no_resolution,
                    warn_xtol,
                    warn_stpmax,
                    warn_stpmin,
                ]);
            }
            if warn_no_resolution && f > ftest {
                let result = if stx.is_finite() && stx > zero {
                    work.accept_fallback()
                } else {
                    LineSearchResult::Failed
                };
                trace.record_exit(SearchExit::Warning, result.step());
                return Ok(result);
            }

            if warn_rounding
                || warn_no_resolution
                || warn_xtol
                || warn_stpmax
                || warn_stpmin
                || converged
            {
                let result = if stp.is_finite() && stp > zero {
                    LineSearchResult::with_evaluation(stp, trial, f, g_full)
                } else {
                    LineSearchResult::Failed
                };
                trace.record_exit(
                    if converged {
                        SearchExit::Wolfe
                    } else {
                        SearchExit::Warning
                    },
                    result.step(),
                );
                return Ok(result);
            }

            let evaluated = EvaluatedTrial {
                step: stp,
                param: trial,
                cost: f,
                gradient: g_full,
            };

            // Step update via `dcstep`, with optional modified-function
            // path in stage 1 (Fortran lines 3600–3630).
            if stage == 1 && f <= fx && f > ftest {
                let fm = f - stp * gtest;
                let mut fxm = fx - stx * gtest;
                let mut fym = fy - sty * gtest;
                let gm = g - gtest;
                let mut gxm = gx - gtest;
                let mut gym = gy - gtest;

                let case = dcstep::<F>(
                    &mut stx,
                    &mut fxm,
                    &mut gxm,
                    &mut sty,
                    &mut fym,
                    &mut gym,
                    &mut stp,
                    fm,
                    gm,
                    &mut brackt,
                    stmin,
                    stmax,
                );

                if trace.enabled {
                    let trial = trace.trials.last_mut().unwrap();
                    trial.interpolation_case = Some(case);
                    trial.modified_function = true;
                }
                fx = fxm + stx * gtest;
                fy = fym + sty * gtest;
                gx = gxm + gtest;
                gy = gym + gtest;
            } else {
                let case = dcstep::<F>(
                    &mut stx,
                    &mut fx,
                    &mut gx,
                    &mut sty,
                    &mut fy,
                    &mut gy,
                    &mut stp,
                    f,
                    g,
                    &mut brackt,
                    stmin,
                    stmax,
                );
                if trace.enabled {
                    trace.trials.last_mut().unwrap().interpolation_case =
                        Some(case);
                }
            }

            // Bisection if bracket width isn't shrinking (Fortran 3634–3638).
            if brackt {
                if (sty - stx).abs() >= p66 * width1 {
                    stp = stx + p5 * (sty - stx);
                }
                width1 = width;
                width = (sty - stx).abs();
            }

            // Recompute (stmin, stmax) bounds for the next trial step
            // (Fortran 3642–3648).
            if brackt {
                stmin = stx.min(sty);
                stmax = stx.max(sty);
            } else {
                stmin = stp + xtrapl * (stp - stx);
                stmax = stp + xtrapu * (stp - stx);
            }

            // Clamp stp to user-supplied (stpmin, stpmax) (Fortran 3652–3653).
            stp = stp.max(self.stpmin).min(self.stpmax);

            // If further progress impossible, fall back to stx
            // (Fortran 3658–3659). The Fortran is
            // `(brackt ∧ (A ∨ B)) ∨ (brackt ∧ C)` ≡
            // `brackt ∧ (A ∨ B ∨ C)`.
            if brackt
                && (stp <= stmin
                    || stp >= stmax
                    || stmax - stmin <= self.xtol * stmax)
            {
                stp = stx;
            }
            if trace.enabled {
                trace.trials.last_mut().unwrap().update = Some((
                    Bracket {
                        best: [stx, fx, gx],
                        other: [sty, fy, gy],
                        interval: [stmin, stmax],
                        bracketed: brackt,
                        stage,
                    },
                    stp,
                ));
            }
            let is_endpoint = evaluated.step == stx;
            let usable = (is_endpoint
                || (!endpoint_usable && other_fallback.is_none()))
                && evaluated.step.is_finite()
                && evaluated.step > zero
                && f.is_finite()
                && g.is_finite()
                && f <= ftest
                && f <= finit
                && (f < finit
                    || trial_can_move(param, evaluated.step, direction));
            if is_endpoint {
                // Native warnings select stx even if the latest update lost
                // sufficient decrease. Retain a separate fallback in that case.
                if usable {
                    other_fallback = None;
                } else if endpoint_usable {
                    other_fallback = work.fallback.take();
                }
                endpoint_usable = usable;
                work.record(evaluated, true);
            } else if usable {
                other_fallback = Some(evaluated);
            } else {
                work.record(evaluated, false);
            }
        }

        let result = if endpoint_usable {
            work.accept_fallback()
        } else {
            other_fallback
                .map_or(LineSearchResult::Failed, EvaluatedTrial::accept)
        };
        trace.record_exit(SearchExit::Exhausted, result.step());
        Ok(result)
    }
}

impl<P, V, F> LineSearch<P, V, F> for MoreThuente<F>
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
        self.run(context, &mut Trace::default())
    }
}

/// Safeguarded cubic and quadratic step interpolation.
///
/// Direct port of `dcstep.f` (Fortran lines 3694–3948). Updates
/// `(stx, fx, dx)` and `(sty, fy, dy)`, the bracketing interval
/// endpoints, and computes the next trial step `stp`. The
/// four-case structure of Moré & Thuente §3:
///
/// 1. `fp > fx`: minimum bracketed. Take cubic step or average of
///    cubic and quadratic, whichever is closer to stx.
/// 2. `sgn(dp) ≠ sgn(dx)`: minimum bracketed on the other side.
///    Take cubic or secant, whichever is farther from stp.
/// 3. `|dp| < |dx|`: same-sign derivative shrinking. Cubic with
///    safeguards.
/// 4. Otherwise: cubic if bracketed, else hit a step bound.
#[allow(clippy::too_many_arguments)]
fn dcstep<F: Scalar>(
    stx: &mut F,
    fx: &mut F,
    dx: &mut F,
    sty: &mut F,
    fy: &mut F,
    dy: &mut F,
    stp: &mut F,
    fp: F,
    dp: F,
    brackt: &mut bool,
    stpmin: F,
    stpmax: F,
) -> u8 {
    let zero = F::zero();
    let two = F::from_f64(2.0).unwrap();
    let three = F::from_f64(3.0).unwrap();
    let p66 = F::from_f64(0.66).unwrap();

    let sgnd = dp * (*dx / dx.abs());
    let stpf;
    let case;

    if fp > *fx {
        // Case 1.
        case = 1;
        let theta = three * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if *stp < *stx {
            gamma = -gamma;
        }
        let p = (gamma - *dx) + theta;
        let q = ((gamma - *dx) + gamma) + dp;
        let r = p / q;
        let stpc = *stx + r * (*stp - *stx);
        let stpq = *stx
            + ((*dx / ((*fx - fp) / (*stp - *stx) + *dx)) / two)
                * (*stp - *stx);
        stpf = if (stpc - *stx).abs() < (stpq - *stx).abs() {
            stpc
        } else {
            stpc + (stpq - stpc) / two
        };
        *brackt = true;
    } else if sgnd < zero {
        // Case 2.
        case = 2;
        let theta = three * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if *stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dx;
        let r = p / q;
        let stpc = *stp + r * (*stx - *stp);
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);
        stpf = if (stpc - *stp).abs() > (stpq - *stp).abs() {
            stpc
        } else {
            stpq
        };
        *brackt = true;
    } else if dp.abs() < dx.abs() {
        // Case 3.
        case = 3;
        let theta = three * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        // `gamma = 0` only arises if the cubic does not tend to infinity
        // in the direction of the step. The `max(0, ·)` guards a
        // negative argument to sqrt from rounding.
        let mut gamma =
            s * (zero.max((theta / s).powi(2) - (*dx / s) * (dp / s))).sqrt();
        if *stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = (gamma + (*dx - dp)) + gamma;
        let r = p / q;
        let stpc = if r < zero && gamma != zero {
            *stp + r * (*stx - *stp)
        } else if *stp > *stx {
            stpmax
        } else {
            stpmin
        };
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);

        stpf = if *brackt {
            let cand = if (stpc - *stp).abs() < (stpq - *stp).abs() {
                stpc
            } else {
                stpq
            };
            if *stp > *stx {
                (*stp + p66 * (*sty - *stp)).min(cand)
            } else {
                (*stp + p66 * (*sty - *stp)).max(cand)
            }
        } else {
            let cand = if (stpc - *stp).abs() > (stpq - *stp).abs() {
                stpc
            } else {
                stpq
            };
            cand.min(stpmax).max(stpmin)
        };
    } else {
        // Case 4.
        case = 4;
        stpf = if *brackt {
            let theta = three * (fp - *fy) / (*sty - *stp) + *dy + dp;
            let s = theta.abs().max(dy.abs()).max(dp.abs());
            let mut gamma =
                s * ((theta / s).powi(2) - (*dy / s) * (dp / s)).sqrt();
            if *stp > *sty {
                gamma = -gamma;
            }
            let p = (gamma - dp) + theta;
            let q = ((gamma - dp) + gamma) + *dy;
            let r = p / q;
            *stp + r * (*sty - *stp)
        } else if *stp > *stx {
            stpmax
        } else {
            stpmin
        };
    }

    // Update the bracket (Fortran 3928–3941).
    if fp > *fx {
        *sty = *stp;
        *fy = fp;
        *dy = dp;
    } else {
        if sgnd < zero {
            *sty = *stx;
            *fy = *fx;
            *dy = *dx;
        }
        *stx = *stp;
        *fx = fp;
        *dx = dp;
    }

    *stp = stpf;
    case
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Problem;

    /// 1D quadratic via Vec<f64>: f(x) = (x[0] - 3)^2. Min at x = 3.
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

    /// 1D cubic with non-trivial bracketing: f(x) = (x-2)^3 - 3(x-2),
    /// has a local min at x = 3 (f = -2) and a local max at x = 1
    /// (f = 2). Starting at x = 0 with d = +1, the initial slope is
    /// f'(0) = 3·(0-2)^2 - 3 = 9, NOT a descent direction. Going the
    /// other way: d = -1 at x = 5, f'(5) = 3·9 - 3 = 24, f'·d = -24 < 0,
    /// descends toward x = 3.
    struct Cubic;

    impl crate::Constraints for Cubic {
        type Set = crate::NoConstraints;
        fn constraints(
            &self,
        ) -> <Self::Set as crate::ConstraintDescription>::Borrowed<'_> {
            crate::ConstraintSet::new()
        }
    }
    impl CostFunction for Cubic {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = std::convert::Infallible;
        fn cost(&self, x: &Vec<f64>) -> Result<f64, std::convert::Infallible> {
            let t = x[0] - 2.0;
            Ok(t.powi(3) - 3.0 * t)
        }
    }

    impl Gradient for Cubic {
        type Gradient = Vec<f64>;
        fn gradient(
            &self,
            x: &Vec<f64>,
        ) -> Result<Vec<f64>, std::convert::Infallible> {
            let t = x[0] - 2.0;
            Ok(vec![3.0 * t.powi(2) - 3.0])
        }
    }

    /// A flat, finite-precision region where distinct trial steps produce the
    /// same objective and directional derivative.
    struct QuantizedPlateau;

    impl crate::Constraints for QuantizedPlateau {
        type Set = crate::NoConstraints;
        fn constraints(
            &self,
        ) -> <Self::Set as crate::ConstraintDescription>::Borrowed<'_> {
            crate::ConstraintSet::new()
        }
    }
    impl CostFunction for QuantizedPlateau {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = std::convert::Infallible;

        fn cost(&self, x: &Vec<f64>) -> Result<f64, Self::Error> {
            Ok(if x[0] == 0.0 {
                10.0
            } else if x[0] >= 0.9 {
                11.0
            } else {
                9.0
            })
        }
    }

    impl Gradient for QuantizedPlateau {
        type Gradient = Vec<f64>;

        fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
            Ok(vec![if x[0] >= 0.9 { 1.0 } else { -1.0 }])
        }
    }

    #[test]
    fn satisfies_strong_wolfe_on_quadratic() {
        let mut p = Problem::new(Quadratic);
        let x = vec![0.0];
        let f0 = p.cost(&x).unwrap();
        let g = p.gradient(&x).unwrap();
        let d = vec![-g[0]]; // = +6
        let mut ls = MoreThuente::new();
        let alpha = ls
            .search(&mut LineSearchContext::new(&mut p, &x, f0, &g, &d))
            .unwrap()
            .step()
            .unwrap();

        assert!(alpha > 0.0);

        let mut x_new = x.clone();
        x_new[0] += alpha * d[0];
        let f_new = p.cost(&x_new).unwrap();
        let g_new = p.gradient(&x_new).unwrap();
        let g0_dot_d = g[0] * d[0];
        let gnew_dot_d = g_new[0] * d[0];

        assert!(
            f_new <= f0 + ls.ftol * alpha * g0_dot_d + 1e-12,
            "Armijo failed",
        );
        assert!(
            gnew_dot_d.abs() <= -ls.gtol * g0_dot_d + 1e-12,
            "Strong curvature failed",
        );
    }

    #[test]
    fn unit_step_accepted_when_quadratic_minimum_within_initial_step() {
        let mut p = Problem::new(Quadratic);
        let x = vec![0.0];
        let f0 = p.cost(&x).unwrap();
        let g = p.gradient(&x).unwrap();
        let d = vec![6.0];
        let mut ls = MoreThuente::new();
        let alpha = ls
            .search(&mut LineSearchContext::new(&mut p, &x, f0, &g, &d))
            .unwrap()
            .step()
            .unwrap();

        assert!(
            (alpha - 0.5).abs() < 0.5,
            "expected α near 0.5, got {alpha}",
        );
        let mut x_new = x.clone();
        x_new[0] += alpha * d[0];
        let f_new = p.cost(&x_new).unwrap();
        assert!(f_new <= f0 + ls.ftol * alpha * (g[0] * d[0]) + 1e-12);
    }

    #[test]
    fn ascent_direction_returns_zero_step() {
        let mut p = Problem::new(Quadratic);
        let x = vec![0.0];
        let f0 = p.cost(&x).unwrap();
        let g = p.gradient(&x).unwrap(); // g = -6 at x=0
        let baseline = *p.counts();
        let d = vec![g[0]]; // d = -6 → gᵀd = +36 > 0 (ascent)
        let mut ls = MoreThuente::new();
        let alpha = ls
            .search(&mut LineSearchContext::new(&mut p, &x, f0, &g, &d))
            .unwrap()
            .step()
            .unwrap();

        assert_eq!(alpha, 0.0);
        // Early-bail path makes no probes.
        assert_eq!(p.counts().cost_evals, baseline.cost_evals);
        assert_eq!(p.counts().gradient_evals, baseline.gradient_evals);
    }

    #[test]
    fn cubic_satisfies_wolfe_on_nontrivial_function() {
        let mut p = Problem::new(Cubic);
        let x = vec![5.0];
        let f0 = p.cost(&x).unwrap();
        let g = p.gradient(&x).unwrap();
        let d = vec![-1.0];
        let mut ls = MoreThuente::new().alpha_init(3.0);
        let alpha = ls
            .search(&mut LineSearchContext::new(&mut p, &x, f0, &g, &d))
            .unwrap()
            .step()
            .unwrap();

        assert!(alpha > 0.0);
        let mut x_new = x.clone();
        x_new[0] += alpha * d[0];
        let f_new = p.cost(&x_new).unwrap();
        let g_new = p.gradient(&x_new).unwrap();
        let g0_dot_d = g[0] * d[0];
        let gnew_dot_d = g_new[0] * d[0];

        assert!(
            f_new <= f0 + ls.ftol * alpha * g0_dot_d + 1e-12,
            "Armijo failed at α={alpha}: f_new={f_new}, threshold={}",
            f0 + ls.ftol * alpha * g0_dot_d,
        );
        assert!(
            gnew_dot_d.abs() <= -ls.gtol * g0_dot_d + 1e-12,
            "Strong curvature failed at α={alpha}: |g·d|={}, threshold={}",
            gnew_dot_d.abs(),
            -ls.gtol * g0_dot_d,
        );
    }

    #[test]
    fn respects_stpmax_when_minimum_is_beyond() {
        let mut p = Problem::new(Quadratic);
        let x = vec![0.0];
        let f0 = p.cost(&x).unwrap();
        let g = p.gradient(&x).unwrap();
        let d = vec![6.0];
        let mut ls = MoreThuente::new().stpmax(0.1).alpha_init(0.1);
        let alpha = ls
            .search(&mut LineSearchContext::new(&mut p, &x, f0, &g, &d))
            .unwrap()
            .step()
            .unwrap();

        assert!((alpha - 0.1).abs() < 1e-12, "expected α=0.1, got {alpha}",);
    }

    #[test]
    fn stops_when_rounding_makes_distinct_trials_indistinguishable() {
        let mut p = Problem::new(QuantizedPlateau);
        let x = vec![0.0];
        let f0 = p.cost(&x).unwrap();
        let g = p.gradient(&x).unwrap();
        let baseline = p.counts().cost_evals;
        let mut ls = MoreThuente::new()
            .with_relative_bracket_tolerance(0.0)
            .maxfev(20);
        let direction = vec![1.0];

        let alpha = ls
            .search(&mut LineSearchContext::new(&mut p, &x, f0, &g, &direction))
            .unwrap()
            .step()
            .unwrap();

        assert!(alpha > 0.0);
        assert!(p.counts().cost_evals - baseline < u64::from(ls.maxfev));
    }
}
