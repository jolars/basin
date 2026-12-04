//! Basin-hopping: a stochastic global optimizer that walks the
//! *transformed* landscape `Ẽ(x) = min{f(x)}` (the cost of the local
//! minimum reached from `x`) with a Metropolis Monte-Carlo loop.
//!
//! Each outer iteration perturbs the current iterate, runs an inner local
//! solver to convergence, and accepts or rejects the new local minimum via
//! a temperature-parameterized Metropolis test, with an adaptive step size
//! that drives the empirical acceptance rate toward a target (0.5 by
//! default). See [`BasinHopping`] for the full description and references.

use crate::core::inner::{InitialState, InnerExecutor, WarmStart};
use crate::core::math::{SampleUniformBox, Scalar, VectorLen};
use crate::core::problem::{CostFunction, Problem};
use crate::core::rng::{ChaCha8Rng, Rng, RngExt, SeedableRng};
use crate::core::run_control::{
    HookMode, LocalHooks, SendHooks, StopFactory, StoreStop,
};
use crate::core::solver::Solver;
use crate::core::state::{CountsMirror, PointState, State};
use crate::core::termination::Termination;
use core::ops::{Index, IndexMut};

/// Perturbation strategy for [`BasinHopping`]: given the current iterate,
/// propose a displaced point to start the next local minimization from.
///
/// The step taker is the single most performance-critical, problem-
/// dependent tunable in basin-hopping (steps too small return to the same
/// basin; too large degrade into a random walk), so it is the primary
/// customization point. The shipped default is [`RandomDisplacement`]; bring
/// your own by implementing this trait and passing it to
/// [`BasinHopping::with_step_taker`].
///
/// # Adaptive scaling
///
/// [`adjust_scale`](Self::adjust_scale) is the hook the outer loop calls
/// every `interval` hops to push the acceptance rate toward its target. It
/// defaults to a no-op so structured or discrete moves that have no scalar
/// magnitude opt out cleanly (they simply ignore adaptive control).
pub trait StepTaker<V, F = f64> {
    /// Restore configured starting behavior before a fresh solve. Stateful
    /// strategies must reset their adaptation and other evolving data here.
    /// Exact checkpoint continuation skips this hook.
    fn reset(&mut self) {}

    /// Propose a perturbed point starting from `x`, consuming randomness
    /// from `rng`. Returns a fresh value; `x` is not mutated.
    fn take_step<R: Rng + ?Sized>(&mut self, x: &V, rng: &mut R) -> V;

    /// Scale the step magnitude by `factor` (`> 1` grows the step, `< 1`
    /// shrinks it). Called by [`BasinHopping`] when adaptive step control
    /// is enabled. Default: no-op.
    fn adjust_scale(&mut self, _factor: F) {}
}

/// Accept/reject rule for [`BasinHopping`]: decide whether to move the
/// current iterate to a freshly minimized candidate.
///
/// The shipped default is [`Metropolis`]; supply a custom rule via
/// [`BasinHopping::with_acceptance_test`] (e.g. a greedy "accept only if
/// strictly lower" test, or a bounds-aware rejection).
pub trait AcceptanceTest<F = f64> {
    /// Restore configured starting behavior before a fresh solve. The default
    /// is sufficient for stateless rules. Exact continuation skips this hook.
    fn reset(&mut self) {}

    /// Return `true` to accept the candidate cost `f_new` over the current
    /// `f_old`. `rng` supplies any randomness the rule needs.
    fn accept<R: Rng + ?Sized>(&self, f_new: F, f_old: F, rng: &mut R) -> bool;
}

/// Uniform per-coordinate displacement: `xᵢ ← xᵢ + U(−stepsize, stepsize)`,
/// the default [`StepTaker`].
///
/// This is the perturbation of Wales & Doye (1997) ("all coordinates were
/// displaced by a random number in the range [−1,1] times the step size")
/// and of SciPy's `RandomDisplacement`. [`adjust_scale`](StepTaker::adjust_scale)
/// multiplies the step size, so adaptive control widens or narrows the cube.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RandomDisplacement<F: Scalar = f64> {
    initial_stepsize: F,
    stepsize: F,
}

impl<F: Scalar> RandomDisplacement<F> {
    /// Build a displacement step taker with the given half-width.
    ///
    /// # Panics
    ///
    /// Panics if `stepsize <= 0`.
    pub fn new(stepsize: F) -> Self {
        assert!(
            stepsize > F::zero(),
            "RandomDisplacement requires stepsize > 0, got {stepsize:?}"
        );
        Self {
            initial_stepsize: stepsize,
            stepsize,
        }
    }

    /// Current step half-width.
    pub fn stepsize(&self) -> F {
        self.stepsize
    }
}

impl<V, F> StepTaker<V, F> for RandomDisplacement<F>
where
    F: Scalar,
    V: VectorLen
        + Clone
        + Index<usize, Output = F>
        + IndexMut<usize, Output = F>
        + SampleUniformBox,
{
    fn reset(&mut self) {
        self.stepsize = self.initial_stepsize;
    }

    fn take_step<R: Rng + ?Sized>(&mut self, x: &V, rng: &mut R) -> V {
        // Build the cube [x − s, x + s] and reuse the tested uniform-box
        // sampler: U(xᵢ − s, xᵢ + s) ≡ xᵢ + U(−s, s).
        let mut lower = x.clone();
        let mut upper = x.clone();
        for i in 0..x.vec_len() {
            lower[i] = x[i] - self.stepsize;
            upper[i] = x[i] + self.stepsize;
        }
        V::sample_uniform_box(&lower, &upper, rng)
    }

    fn adjust_scale(&mut self, factor: F) {
        self.stepsize = self.stepsize * factor;
    }
}

/// Metropolis acceptance on minimized costs at temperature `T`: always
/// accept a downhill move, else accept with probability
/// `exp(−(f_new − f_old) / T)`. The default [`AcceptanceTest`].
///
/// Folding Boltzmann's constant into `T` matches Wales & Doye's `kT`
/// convention and SciPy's `Metropolis` (`w = exp(min(0, −(f_new − f_old)·β))`
/// with `β = 1/T`).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Metropolis<F: Scalar = f64> {
    beta: F,
}

impl<F: Scalar> Metropolis<F> {
    /// Build a Metropolis test at temperature `temperature` (`= T`).
    ///
    /// # Panics
    ///
    /// Panics if `temperature <= 0`.
    pub fn new(temperature: F) -> Self {
        assert!(
            temperature > F::zero(),
            "Metropolis requires temperature > 0, got {temperature:?}"
        );
        Self {
            beta: F::one() / temperature,
        }
    }
}

impl<F: Scalar> AcceptanceTest<F> for Metropolis<F> {
    fn accept<R: Rng + ?Sized>(&self, f_new: F, f_old: F, rng: &mut R) -> bool {
        if f_new <= f_old {
            return true;
        }
        // f_new > f_old, so the exponent is strictly negative and w ∈ (0, 1).
        let w = (-(f_new - f_old) * self.beta).exp();
        // One f64 draw in [0, 1) keeps reproducibility well-defined across
        // F = f32/f64 (matches the per-component draw convention in math/sample.rs).
        let r = F::from_f64(rng.random::<f64>()).unwrap();
        w >= r
    }
}

/// SciPy's success guard (`res_new.success or not res_old.success`): a candidate
/// from a failed local solve is admissible only when the incumbent also came
/// from a failed solve. ANDed with the Metropolis decision in `next_iter`.
fn accept_guard(new_success: bool, incumbent_success: bool) -> bool {
    new_success || !incumbent_success
}

/// Basin-hopping (Wales & Doye 1997): a global optimizer that explores the
/// transformed surface `Ẽ(x) = min{f(x)}`—the cost of the local minimum
/// reached from `x`, which preserves the global minimum and the relative
/// ordering of all local minima—with a Metropolis Monte-Carlo walk.
///
/// One outer iteration ([`next_iter`](Solver::next_iter)) is one *hop*:
///
/// 1. **Perturb** the current iterate with the [`StepTaker`]
///    (default [`RandomDisplacement`]: `xᵢ += U(−stepsize, stepsize)`).
/// 2. **Locally minimize** from the perturbed point by driving the inner
///    solver `I` to convergence (realizing the `Ẽ` transform).
/// 3. **Accept or reject** the new local minimum with the [`AcceptanceTest`]
///    (default [`Metropolis`] at temperature `T`). On acceptance the current
///    iterate moves to the new minimum; otherwise it stays.
/// 4. **Adapt** the step size every `interval` hops to push the empirical
///    acceptance rate toward `target_accept_rate` (Wales & Doye tuned the
///    step to a 0.5 acceptance ratio).
///
/// [`init`](Solver::init) performs one initial local minimization of the
/// starting point, so the first hop perturbs an already-relaxed iterate.
/// The global best is tracked by the framework ([`State::publish_selection`]); the
/// solver only maintains the Metropolis *current* iterate.
///
/// # Termination
///
/// Iteration count is framework-level (tenet 3): cap the number of hops with
/// [`Executor::max_iter`](crate::core::executor::Executor::max_iter) (SciPy's
/// `niter`) and stop on stalls with
/// [`no_objective_improvement`](crate::Executor::no_objective_improvement) (SciPy's
/// `niter_success`) or [`target_objective`](crate::Executor::target_objective).
/// Set the inner budget with [`with_inner_max_iter`](Self::with_inner_max_iter)
/// and configure convergence on the supplied inner solver. A loose simplex
/// tolerance can keep Nelder–Mead refinements inexpensive. Application stops
/// use [`inner_stop_when_factory`](Self::inner_stop_when_factory). Optional
/// cost- and step-change checks observe accepted hops; a rejected proposal
/// does not turn an unchanged point into convergence.
///
/// # Defaults
///
/// Matching SciPy's `basinhopping`: `T = 1.0`, `stepsize = 0.5`,
/// `interval = 50`, `target_accept_rate = 0.5`, `stepwise_factor = 0.9`,
/// adaptive step control on.
///
/// # Initialization and continuation
///
/// Progress uses [`PointState`]. Fresh initialization resets progress, the
/// seeded RNG, the adaptive counters, and both custom strategies, then runs
/// the initial local minimization. The default displacement restores its
/// configured starting step size. Custom evolving strategies must implement
/// [`StepTaker::reset`] and [`AcceptanceTest::reset`].
///
/// Exact solver-aware checkpoints retain the adapted scale, RNG, counters,
/// and inner solver and skip initialization. State-only snapshots start a
/// fresh run from the reported point. Use [`Executor::from_start`](crate::Executor::from_start)
/// or construct `PointState::new(x)` explicitly. Retain the solver with
/// [`Executor::run_with_solver`](crate::Executor::run_with_solver) and inspect
/// [`step_taker`](Self::step_taker) for its current perturbation scale.
///
/// With the `serde` feature, the inner solver, step taker, acceptance test,
/// adaptive counters, and live RNG can be captured in a solver-aware exact
/// checkpoint. The inner executor must use its iteration budget without boxed
/// termination criteria—arbitrary erased criteria cannot be reconstructed, so
/// checkpoint serialization rejects that configuration instead of silently
/// changing the resumed trajectory.
///
/// # Inner solver
///
/// Generic over any `I: WarmStart<V>`; the associated `I::State` determines
/// the inner state shape, so `BasinHopping::new(NelderMead::adaptive(), seed)`
/// needs no turbofish for the state type. Shipped `WarmStart` impls cover
/// [`NelderMead`](crate::solver::NelderMead),
/// [`LevenbergMarquardt`](crate::solver::LevenbergMarquardt), and
/// [`Lbfgsb`](crate::Lbfgsb); a gradient-based local solver (BFGS, L-BFGS)
/// generally finds the basin minimum in fewer hops than a derivative-free one.
/// If the initial local solve finishes without an objective and the run can
/// continue, Basin hopping evaluates the original starting point and treats
/// the relaxation as unsuccessful. Later hops without an objective count as
/// rejections and skip the acceptance test.
/// Cancellation and application stops from the initial local solve end
/// initialization immediately. If the inner result has an objective, Basin
/// hopping publishes the evaluated point and supports exact continuation.
/// Otherwise the original starting point remains available for a fresh run.
///
/// # Eval aggregation
///
/// Same-problem composition: the inner shares the outer's [`Problem`]
/// wrapper, so every inner cost evaluation bumps the same
/// [`EvalCounts`](crate::core::problem::EvalCounts) as the outer's, and
/// [`PointState`] preserves all raw categories, including the initial
/// local minimization. `cost_evals()` counts cost calls alone; derivative or
/// least-squares work remains separate in `state.counts()`. Use
/// `max_evaluations(EvaluationKind::TotalWork, n)` to budget all inner work.
/// No manual roll-up is needed for a shared problem wrapper.
///
/// # Backends
///
/// `BasinHopping` itself is backend-generic; the supported param types are
/// the intersection of what the chosen [`StepTaker`] and inner solver
/// support. The default [`RandomDisplacement`] works on every backend that
/// implements [`SampleUniformBox`]: `Vec<F>`, `nalgebra::DVector<F>`,
/// `ndarray::Array1<F>`, and `faer::Col<F>`, with `F = f64` (default) or `f32`.
/// It also requires `Clone`, [`VectorLen`], [`Index`], and [`IndexMut`].
/// Effective coverage is set by the inner solver. **wasm:** clean—the seeded
/// [`ChaCha8Rng`] needs no entropy source and there is no time dependency—
/// provided the inner solver is itself wasm-clean.
///
/// # References
///
/// - D. J. Wales and J. P. K. Doye, "Global Optimization by Basin-Hopping and
///   the Lowest Energy Structures of Lennard-Jones Clusters Containing up to
///   110 Atoms," *J. Phys. Chem. A* **1997**, 101, 5111–5116.
///   DOI: 10.1021/jp970984n.
/// - D. J. Wales and H. A. Scheraga, "Global Optimization of Clusters,
///   Crystals, and Biomolecules," *Science* **1999**, 285, 1368–1372.
///   DOI: 10.1126/science.285.5432.1368.
/// - Defaults and the adaptive-step/Metropolis formulation follow
///   `scipy.optimize.basinhopping` (BSD-3-Clause; behavior reproduced from
///   its documented algorithm, not ported).
///
/// # Examples
///
/// Enable the `problems` feature to run this example.
///
/// ```
/// # #[cfg(feature = "problems")]
/// # {
/// use basin::problems::Ackley;
/// use basin::{PointState, BasinHopping, Executor, NelderMead};
///
/// let inner = NelderMead::adaptive()
///     .with_absolute_simplex_size_tolerance(1e-8)
///     .with_absolute_simplex_cost_tolerance(1e-8);
/// let solver = BasinHopping::new(inner, 42).with_stepsize(1.0);
///
/// let result = Executor::new(
///     Ackley::<Vec<f64>>::new(),
///     solver,
///     PointState::new(vec![2.0, 2.0]),
/// )
/// .max_iter(200)
/// .run()
/// .unwrap();
///
/// let incumbent = result.selected_record().expect("expected an incumbent");
/// assert!(
///     incumbent.cost.unwrap() < 1e-6,
///     "Ackley best cost {}",
///     incumbent.cost.unwrap()
/// );
/// # }
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "I: serde::Serialize, F: serde::Serialize, S: serde::Serialize, A: serde::Serialize",
        deserialize = "I: serde::Deserialize<'de>, F: serde::Deserialize<'de>, S: serde::Deserialize<'de>, A: serde::Deserialize<'de>"
    ))
)]
pub struct BasinHopping<
    I,
    V,
    F = f64,
    S = RandomDisplacement<F>,
    A = Metropolis<F>,
    H: HookMode = SendHooks,
> where
    F: Scalar,
    I: WarmStart<V>,
{
    inner: InnerExecutor<<I as InitialState<V>>::State, I, H>,
    step: S,
    accept: A,
    seed: u64,
    rng: ChaCha8Rng,
    accepted_iterate: bool,
    adaptive: bool,
    interval: u64,
    target_accept_rate: F,
    stepwise_factor: F,
    // Adaptation uses the cumulative acceptance rate within this fresh run.
    // Exact continuation preserves these counts and the adjustment schedule.
    nstep: u64,
    naccept: u64,
    // Whether the current incumbent was reached by a successful inner solve.
    // Gates SciPy's `res_new.success or not res_old.success` acceptance guard:
    // a candidate from a failed local solve is accepted only when the incumbent
    // also came from a failed solve. Set by `init`, updated on every accept.
    incumbent_success: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    inner_diagnostics: Option<Vec<crate::core::inner::diagnostics::Record<F>>>,
}

impl<I, V, F> BasinHopping<I, V, F, RandomDisplacement<F>, Metropolis<F>>
where
    F: Scalar,
    I: WarmStart<V>,
    <I as InitialState<V>>::State: State + CountsMirror,
{
    /// Wrap `inner` as the local minimizer with the canonical defaults
    /// (`T = 1.0`, `stepsize = 0.5`, `interval = 50`,
    /// `target_accept_rate = 0.5`, `stepwise_factor = 0.9`, adaptive on),
    /// seeding the RNG from `seed`.
    ///
    /// The structural argument (`inner`) comes first and the RNG `seed`
    /// last, matching the rest of the stochastic family
    /// ([`RandomSearch::new`](crate::solver::RandomSearch::new),
    /// [`CmaInject::new`](crate::solver::CmaInject)).
    pub fn new(inner: I, seed: u64) -> Self {
        let half = F::from_f64(0.5).unwrap();
        Self {
            inner: InnerExecutor::new(inner),
            step: RandomDisplacement::new(half),
            accept: Metropolis::new(F::one()),
            seed,
            rng: ChaCha8Rng::seed_from_u64(seed),
            accepted_iterate: true,
            adaptive: true,
            interval: 50,
            target_accept_rate: half,
            stepwise_factor: F::from_f64(0.9).unwrap(),
            nstep: 0,
            naccept: 0,
            incumbent_success: true,
            inner_diagnostics: None,
        }
    }
}

impl<I, V, F, H: HookMode>
    BasinHopping<I, V, F, RandomDisplacement<F>, Metropolis<F>, H>
where
    F: Scalar,
    I: WarmStart<V>,
    <I as InitialState<V>>::State: State + CountsMirror,
{
    /// Set the default-displacement step half-width (SciPy `stepsize`,
    /// default `0.5`). Match it to the typical separation between local
    /// minima of your problem.
    ///
    /// # Panics
    ///
    /// Panics if `stepsize <= 0`.
    pub fn with_stepsize(mut self, stepsize: F) -> Self {
        self.step = RandomDisplacement::new(stepsize);
        self
    }

    /// Set the Metropolis temperature `T` (SciPy `T`, default `1.0`). Larger
    /// `T` accepts uphill hops more readily.
    ///
    /// # Panics
    ///
    /// Panics if `temperature <= 0`.
    pub fn with_temperature(mut self, temperature: F) -> Self {
        self.accept = Metropolis::new(temperature);
        self
    }
}

impl<I, V, F, S, A> BasinHopping<I, V, F, S, A>
where
    F: Scalar,
    I: WarmStart<V>,
    <I as InitialState<V>>::State: State + CountsMirror,
{
    /// Allow thread-local inner stop hooks while retaining the configured solver.
    pub fn into_local(self) -> BasinHopping<I, V, F, S, A, LocalHooks> {
        let Self {
            inner,
            step,
            accept,
            seed,
            rng,
            accepted_iterate,
            adaptive,
            interval,
            target_accept_rate,
            stepwise_factor,
            nstep,
            naccept,
            incumbent_success,
            inner_diagnostics,
        } = self;
        BasinHopping {
            inner: inner.into_local(),
            step,
            accept,
            seed,
            rng,
            accepted_iterate,
            adaptive,
            interval,
            target_accept_rate,
            stepwise_factor,
            nstep,
            naccept,
            incumbent_success,
            inner_diagnostics,
        }
    }
}

impl<I, V, F, S, A, H: HookMode> BasinHopping<I, V, F, S, A, H>
where
    F: Scalar,
    I: WarmStart<V>,
    <I as InitialState<V>>::State: State + CountsMirror,
{
    /// Inspect the perturbation strategy, including its current adapted scale.
    pub fn step_taker(&self) -> &S {
        &self.step
    }

    /// Replace the step taker (perturbation strategy). Changes the `S` type
    /// parameter; configure your custom step taker before passing it.
    pub fn with_step_taker<S2>(
        self,
        step: S2,
    ) -> BasinHopping<I, V, F, S2, A, H> {
        BasinHopping {
            inner: self.inner,
            step,
            accept: self.accept,
            seed: self.seed,
            rng: self.rng,
            accepted_iterate: self.accepted_iterate,
            adaptive: self.adaptive,
            interval: self.interval,
            target_accept_rate: self.target_accept_rate,
            stepwise_factor: self.stepwise_factor,
            nstep: self.nstep,
            naccept: self.naccept,
            incumbent_success: self.incumbent_success,
            inner_diagnostics: self.inner_diagnostics,
        }
    }

    /// Replace the acceptance test. Changes the `A` type parameter.
    pub fn with_acceptance_test<A2>(
        self,
        accept: A2,
    ) -> BasinHopping<I, V, F, S, A2, H> {
        BasinHopping {
            inner: self.inner,
            step: self.step,
            accept,
            seed: self.seed,
            rng: self.rng,
            accepted_iterate: self.accepted_iterate,
            adaptive: self.adaptive,
            interval: self.interval,
            target_accept_rate: self.target_accept_rate,
            stepwise_factor: self.stepwise_factor,
            nstep: self.nstep,
            naccept: self.naccept,
            incumbent_success: self.incumbent_success,
            inner_diagnostics: self.inner_diagnostics,
        }
    }

    /// Enable or disable adaptive step-size control (default enabled). When
    /// disabled, the step taker's magnitude is held fixed.
    pub fn with_adaptive(mut self, adaptive: bool) -> Self {
        self.adaptive = adaptive;
        self
    }

    /// Number of hops between adaptive step-size adjustments (SciPy
    /// `interval`, default `50`).
    ///
    /// # Panics
    ///
    /// Panics if `interval == 0`.
    pub fn with_adaptive_interval(mut self, interval: u64) -> Self {
        assert!(interval >= 1, "BasinHopping requires interval >= 1");
        self.interval = interval;
        self
    }

    /// Target acceptance rate the adaptive control aims for (SciPy
    /// `target_accept_rate`, default `0.5`).
    ///
    /// # Panics
    ///
    /// Panics unless `0 < rate < 1`.
    pub fn with_target_accept_rate(mut self, rate: F) -> Self {
        assert!(
            rate > F::zero() && rate < F::one(),
            "BasinHopping requires 0 < target_accept_rate < 1, got {rate:?}"
        );
        self.target_accept_rate = rate;
        self
    }

    /// Multiplicative factor applied to the step size at each adjustment
    /// (SciPy `stepwise_factor`, default `0.9`). Must lie in `(0, 1)`.
    ///
    /// # Panics
    ///
    /// Panics unless `0 < factor < 1`.
    pub fn with_stepwise_factor(mut self, factor: F) -> Self {
        assert!(
            factor > F::zero() && factor < F::one(),
            "BasinHopping requires 0 < stepwise_factor < 1, got {factor:?}"
        );
        self.stepwise_factor = factor;
        self
    }

    /// Inner local-solver iteration budget per hop (default
    /// [`InnerExecutor`]'s `1000`). Pair with
    /// convergence settings on the inner solver so it stops on
    /// convergence rather than always exhausting this cap.
    ///
    /// Note that an inner solve that stops on this cap terminates with
    /// [`max_iter`](crate::Executor::max_iter), which counts as a
    /// *successful* solve for the acceptance guard (unlike SciPy, whose
    /// `minimize` reports `success = False` on max-iter). Only a soft
    /// [`SolverFailed`](crate::TerminationCode::SolverFailed)
    /// marks a candidate unsuccessful.
    pub fn with_inner_max_iter(mut self, n: u64) -> Self {
        self.inner = self.inner.max_iter(n);
        self
    }

    /// Enable owned inner stopping reports and count snapshots. Disabled by default.
    /// Fresh initialization clears records; exact continuation retains them.
    pub fn with_inner_diagnostics(mut self, enabled: bool) -> Self {
        self.inner_diagnostics = enabled.then(Vec::new);
        self
    }

    /// Inner reports consumed during this outer run, in dispatch order.
    /// A callback error retains counts and has no returned report.
    pub fn inner_diagnostics(
        &self,
    ) -> &[crate::core::inner::diagnostics::Record<F>] {
        self.inner_diagnostics.as_deref().unwrap_or(&[])
    }

    /// Add a factory creating fresh application-stop history for each inner run.
    pub fn inner_stop_when_factory<Mk, CheckFn>(mut self, make: Mk) -> Self
    where
        Mk: FnMut() -> CheckFn + 'static,
        H: StoreStop<<I as InitialState<V>>::State, StopFactory<Mk, CheckFn>>,
        CheckFn: FnMut(
                &<I as InitialState<V>>::State,
            ) -> Option<crate::ApplicationStop>
            + 'static,
    {
        self.inner = self.inner.stop_when_factory(make);
        self
    }
}

impl<I, V: Clone, F: Scalar, S, A, H: HookMode> InitialState<V>
    for BasinHopping<I, V, F, S, A, H>
where
    I: WarmStart<V>,
{
    type State = PointState<V, F>;
    fn seed(&self, x: &V) -> Self::State {
        PointState::new(x.clone())
    }
}

impl<P, I, V, F, S, A, H: HookMode> Solver<P, PointState<V, F>>
    for BasinHopping<I, V, F, S, A, H>
where
    F: Scalar,
    P: CostFunction<Param = V, Output = F>,
    I: WarmStart<V>
        + Solver<P, <I as InitialState<V>>::State, Error = P::Error>,
    <I as InitialState<V>>::State: State<Param = V, Float = F> + CountsMirror,
    V: Clone,
    S: StepTaker<V, F>,
    A: AcceptanceTest<F>,
{
    type Error = P::Error;

    fn init(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut PointState<V, F>,
    ) -> Result<crate::SolverInit<F>, Self::Error> {
        state.reset();
        self.rng = ChaCha8Rng::seed_from_u64(self.seed);
        self.step.reset();
        self.accept.reset();
        self.nstep = 0;
        self.naccept = 0;
        self.accepted_iterate = true;
        if let Some(records) = &mut self.inner_diagnostics {
            records.clear();
        }
        // Relax the starting point once so the Metropolis walk begins from a
        // local minimum (the `Ẽ` value of x0). Same-problem composition, so
        // the inner's evals flow into the outer wrapper transparently.
        let seeded = self.inner.solver().seed(state.param());
        let result = crate::core::inner::diagnostics::run(
            &mut self.inner_diagnostics,
            problem,
            crate::core::inner::diagnostics::Context {
                outer_iteration: state.iter(),
                member: None,
                resumed: false,
                initial_scale: None,
            },
            |problem| self.inner.run(problem, seeded),
        )?;
        let termination = result.report.termination;
        let interrupted = matches!(
            termination,
            Termination::Cancelled | Termination::Application(_)
        );
        let current = result
            .state
            .current_record()
            .and_then(|record| Some((record.param, record.cost?)));
        self.incumbent_success =
            current.is_some() && !interrupted && !termination.is_failure();
        if let Some((point, cost)) = current {
            state.replace_from(point, cost);
        } else if !interrupted {
            let cost = problem.cost(state.param())?;
            state.set_current_cost(cost);
        }
        if interrupted {
            return Ok(crate::SolverInit::Stopped {
                termination,
                resumable: current.is_some(),
            });
        }
        Ok(crate::SolverInit::Ready)
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut PointState<V, F>,
    ) -> Result<crate::SolverStep<F>, Self::Error> {
        let f_old = state.current_record().unwrap().cost.unwrap();

        // 1. Perturb the current iterate.
        let x_trial = self.step.take_step(state.param(), &mut self.rng);

        // 2. Local minimization from the perturbed point (the `Ẽ` transform).
        // A hard `Err` bubbles via `?`; a soft `SolverFailed` reason does not
        // end the walk—it marks the candidate unsuccessful for the guard below,
        // matching SciPy (which keeps walking past a failed local solve). Clean
        // stops (converged, max-iter, tolerance) leave the candidate successful.
        let seeded = self.inner.solver().seed(&x_trial);
        let result = crate::core::inner::diagnostics::run(
            &mut self.inner_diagnostics,
            problem,
            crate::core::inner::diagnostics::Context {
                outer_iteration: state.iter(),
                member: None,
                resumed: false,
                initial_scale: None,
            },
            |problem| self.inner.run(problem, seeded),
        )?;
        if matches!(
            result.report.termination,
            Termination::Cancelled | Termination::Application(_)
        ) {
            return Ok(crate::SolverStep::stopped(result.report.termination));
        }
        let new_success = !result.report.termination.is_failure();

        // 3. Metropolis accept/reject, then SciPy's success guard
        // (`res_new.success or not res_old.success`): a failed candidate is
        // accepted only when the incumbent also came from a failed solve. The
        // Metropolis draw is evaluated first so the RNG draw (when it happens)
        // precedes the guard, mirroring SciPy's `and` short-circuit order.
        self.nstep += 1;
        let accepted = result
            .state
            .current_record()
            .and_then(|record| Some((record.param, record.cost?)))
            .filter(|&(_, cost)| {
                self.accept.accept(cost, f_old, &mut self.rng)
                    && accept_guard(new_success, self.incumbent_success)
            });
        self.accepted_iterate = accepted.is_some();
        if let Some((point, cost)) = accepted {
            state.replace_from(point, cost);
            self.incumbent_success = new_success;
            self.naccept += 1;
        }

        // 4. Adaptive step control. Every `interval` hops, nudge the step
        // size toward the target acceptance rate. SciPy's AdaptiveStepsize
        // uses the cumulative acceptance rate within the run and fires when
        // `nstep % interval == 0`.
        if self.adaptive && self.nstep % self.interval == 0 {
            let rate = F::from_u64(self.naccept).unwrap()
                / F::from_u64(self.nstep).unwrap();
            let factor = if rate > self.target_accept_rate {
                // Accepting too many → enlarge the step (factor < 1, so 1/factor > 1).
                F::one() / self.stepwise_factor
            } else {
                // Accepting too few → shrink the step.
                self.stepwise_factor
            };
            self.step.adjust_scale(factor);
        }

        Ok(crate::SolverStep::completed())
    }

    fn should_check_iterate_change(&self) -> bool {
        self.accepted_iterate
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::rng::ChaCha8Rng;

    #[test]
    fn random_displacement_stays_within_cube_and_advances_rng() {
        let mut step = RandomDisplacement::new(0.5_f64);
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let x = vec![1.0, -2.0, 3.0];
        let y = step.take_step(&x, &mut rng);
        assert_eq!(y.len(), x.len());
        for (yi, xi) in y.iter().zip(&x) {
            assert!(
                (yi - xi).abs() <= 0.5 + 1e-12,
                "component {yi} outside [{}, {}]",
                xi - 0.5,
                xi + 0.5
            );
        }
    }

    #[test]
    fn random_displacement_adjust_scale_grows_and_shrinks() {
        let mut step = RandomDisplacement::new(1.0_f64);
        // `adjust_scale` is a `StepTaker<V>` method whose signature doesn't
        // mention `V`, so a standalone call needs `V` pinned; inside the
        // solver the `S: StepTaker<V, F>` bound fixes it.
        StepTaker::<Vec<f64>>::adjust_scale(&mut step, 2.0);
        assert_eq!(step.stepsize(), 2.0);
        StepTaker::<Vec<f64>>::adjust_scale(&mut step, 0.25);
        assert_eq!(step.stepsize(), 0.5);
    }

    #[test]
    fn accept_guard_matches_scipy_success_rule() {
        // SciPy: `res_new.success or not res_old.success`. The guard is ANDed
        // with the Metropolis decision, so it only ever vetoes a candidate the
        // Metropolis test already accepted.
        // New solve succeeded → always admissible.
        assert!(accept_guard(true, true));
        assert!(accept_guard(true, false));
        // New solve failed → admissible only if the incumbent also failed.
        assert!(!accept_guard(false, true));
        assert!(accept_guard(false, false));
    }

    #[test]
    fn metropolis_always_accepts_downhill() {
        let test = Metropolis::new(1.0_f64);
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        // Strictly lower and equal costs accept unconditionally.
        assert!(test.accept(1.0, 2.0, &mut rng));
        assert!(test.accept(2.0, 2.0, &mut rng));
    }

    #[test]
    fn metropolis_uphill_acceptance_rate_matches_boltzmann() {
        // For ΔE = 1, T = 1, the acceptance probability is exp(-1) ≈ 0.3679.
        let test = Metropolis::new(1.0_f64);
        let mut rng = ChaCha8Rng::seed_from_u64(12345);
        let trials = 20_000;
        let accepts = (0..trials)
            .filter(|_| test.accept(2.0, 1.0, &mut rng))
            .count();
        let rate = accepts as f64 / trials as f64;
        let expected = (-1.0_f64).exp();
        assert!(
            (rate - expected).abs() < 0.02,
            "empirical uphill acceptance {rate} vs Boltzmann {expected}"
        );
    }

    #[test]
    fn lower_temperature_accepts_fewer_uphill_moves() {
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let hot = Metropolis::new(5.0_f64);
        let cold = Metropolis::new(0.1_f64);
        let trials = 10_000;
        let hot_accepts = (0..trials)
            .filter(|_| hot.accept(2.0, 1.0, &mut rng))
            .count();
        let cold_accepts = (0..trials)
            .filter(|_| cold.accept(2.0, 1.0, &mut rng))
            .count();
        assert!(
            hot_accepts > cold_accepts,
            "hot {hot_accepts} should accept more uphill than cold {cold_accepts}"
        );
    }
}
