use crate::core::math::{
    ComponentMulAssign, MatTransposeVec, MatVec, MatrixFromDiagonal,
    MatrixIdentity, NormSquared, RankOneUpdate, SampleStandardNormal, Scalar,
    ScaleInPlace, ScaledAdd, SymmetricEigen, VectorLen,
};
use crate::core::problem::{CostFunction, Problem};
use crate::core::rng::{ChaCha8Rng, SeedableRng};
use crate::core::solver::Solver;
use crate::core::state::PopulationProgress;
use crate::core::termination::Termination;
use crate::{SerialEvaluation, core::parallel::CostBatch};

pub mod diagnostics;

pub(crate) mod workspace;
use workspace::Distribution;

/// `(µ/µ_W, λ)`-CMA Evolution Strategy with negative weights (aCMA-ES)
/// from Hansen 2016 (*The CMA Evolution Strategy: A Tutorial*).
///
/// Stochastic, derivative-free, population-based: the standard
/// black-box optimizer for ill-conditioned, non-separable, non-convex
/// continuous problems. Uses a multivariate normal `N(m, σ²C)` to
/// sample candidates, then adapts `m`, `σ`, and the covariance `C` from
/// the selected best `µ` candidates plus their conjugate evolution
/// path. Hansen 2016 Figure 6 / eqs (38)–(47) is the algorithm-summary
/// fixture; section A is the parameter table.
///
/// # Algorithm
///
/// Supply the initial mean with [`PopulationProgress::from_point`] and the
/// step size with [`CmaEs::new(seed, sigma)`](Self::new). Optional
/// [`with_stds`](Self::with_stds) sets `C = diag(stds²)` instead of `C = I`.
/// Fresh initialization rebuilds the distribution and constants, resets the RNG
/// and progress, samples the first generation, and evaluates the mean.
///
/// Each [`next_iter`](Solver::next_iter) processes the previous
/// generation's evaluations and samples a fresh generation:
///
/// ```text
/// generation ← generation + 1
///
/// # use sorted x_{i:λ} from previous generation (state.candidates)
/// y_{i:λ} = (x_{i:λ} − m) / σ
/// ⟨y⟩_w = Σ_{i=1..µ} w_i y_{i:λ}                          # eq. 41
/// m ← m + c_m σ ⟨y⟩_w  (with c_m = 1)                     # eq. 42
///
/// # step-size: conjugate path + log-update
/// C^{−1/2} ⟨y⟩_w = B (D^{−1} ⊙ Bᵀ ⟨y⟩_w)
/// p_σ ← (1−c_σ) p_σ + √(c_σ(2−c_σ) µ_eff) · C^{−1/2} ⟨y⟩_w  # eq. 43
/// σ ← σ · exp((c_σ/d_σ) (‖p_σ‖ / E‖N(0,I)‖ − 1))           # eq. 44
///
/// # rank-1 + rank-µ update (with negative-weight rescaling)
/// h_σ = 1 iff ‖p_σ‖ / √(1−(1−c_σ)^(2(g+1))) < (1.4+2/(n+1))·E‖N(0,I)‖
/// p_c ← (1−c_c) p_c + h_σ √(c_c(2−c_c) µ_eff) ⟨y⟩_w        # eq. 45
/// w_i° = w_i if w_i ≥ 0 else w_i · n / ‖C^{−1/2} y_{i:λ}‖²  # eq. 46
/// δ_h = (1−h_σ) c_c (2−c_c)
/// C ← (1 + c_1 δ_h − c_1 − c_µ Σ w_j) C
///     + c_1 p_c p_cᵀ + c_µ Σ_i w_i° y_{i:λ} y_{i:λ}ᵀ        # eq. 47
///
/// # on an eigen refresh: decompose new C → (B, d²)
/// d_i ← max(d²_i, 0)^(1/2);  d_i^{−1} ← 1 / d_i
///
/// # sample new generation
/// for k = 1..λ:  z_k ~ N(0, I);  x_k = m + σ B (d ⊙ z_k)
/// ```
///
/// The eigendecomposition is refreshed every iteration by default.
/// [`with_eigen_update_period`](Self::with_eigen_update_period) can amortize
/// this cubic cost over several generations when objective evaluations are
/// cheap. The covariance still updates every generation; sampling and whitening
/// use the most recently refreshed eigenpairs. This changes seeded trajectories.
///
/// # Result: mean vs best sample
///
/// CMA-ES's recommended solution is the distribution mean (pycma's
/// `xfavorite`), which [`State::current_record`](crate::State::current_record)
/// exposes with its matching cost. The solver evaluates the mean once per
/// generation in addition to the population. The retained incumbent
/// (`xbest`) is available through
/// [`State::selected_record`](crate::State::selected_record).
///
/// # Default parameters
///
/// All defaults follow Hansen 2016 Table 1 (the 2016 negative-weights
/// setting); see the per-field doc comments below for the exact
/// formulas. The mean's length is `n`; λ defaults to `4 + ⌊3 ln n⌋`.
/// The caller supplies the initial mean, positive finite step size, and RNG seed.
///
/// # Ownership and continuation
///
/// The solver owns the mean, covariance, evolution paths, eigenpairs, step size,
/// derived constants, and RNG. Shared progress owns the sampled members and an
/// evaluated mean. [`mean`](Self::mean) and [`sigma`](Self::sigma) inspect the
/// live model. A fresh run reevaluates its current point with the configured
/// initial distribution and original seed, even when reusing a solver.
/// Exact continuation retains the solver, progress, and counts together and
/// skips initialization. With `serde`, all distribution and RNG fields serialize
/// when `V`, `M`, and `F` do.
/// The refresh period defaults to one when absent from map-based formats.
/// Binary checkpoints require the matching solver layout.
///
/// # Contract
///
/// - **Caller must:** implement [`CostFunction<Param = V, Output = F>`]
///   on the problem. CMA-ES is derivative-free; no [`Gradient`](crate::Gradient) /
///   [`Jacobian`](crate::Jacobian) required.
/// - **Caller must:** supply [`PopulationProgress::from_point(mean)`](PopulationProgress::from_point)
///   or use [`Executor::from_start`](crate::Executor::from_start). On a fresh
///   run, a populated state supplies its current representative as the mean;
///   old members are replaced by a newly sampled generation. Explicit members
///   without a representative seed the mean from their current member (the first
///   member if unevaluated). Empty progress cannot seed this solver.
/// - **Implementor (this solver) must:** maintain the
///   [`PopulationState`](crate::core::state::PopulationState)
///   sorted-by-cost invariant on `state.candidates`/`state.costs`
///   at the start and end of every iteration.
///
/// # Convergence
///
/// Configure [`with_absolute_distribution_size_tolerance`](Self::with_absolute_distribution_size_tolerance)
/// for the TolX test `σ · max d_i < tolerance` (Hansen 2016 Appendix B.3).
/// It is disabled by default and reports [`crate::TerminationCode::CmaEsTolerance`].
/// The recommended value is `1e-12 · initial_sigma`, scaled by the largest
/// initial axis standard deviation for anisotropic covariance. `None` disables
/// TolX. Positive thresholds use a strict inequality; zero tests exact collapse.
/// Use executor iteration/evaluation budgets alongside convergence.
/// Other CMA-ES heuristics (NoEffectAxis, NoEffectCoord, ConditionCov,
/// EqualFunValues, Stagnation, TolXUp, TolFun) are not implemented.
///
/// # Backends
///
/// Native arrays use `[F; N]` parameters and `[[F; N]; N]` covariance for
/// `f32` and `f64`. Eigendecomposition uses heap scratch.
///
/// `Vec<F>` with [`DenseMatrix`](crate::DenseMatrix), nalgebra `DVector<F>`
/// with `DMatrix<F>`, ndarray `Array1<F>` with `Array2<F>`, and faer `Col<F>`
/// with `Mat<F>`, for `F = f32` or `f64`. The matrix needs identity and diagonal
/// construction, matrix-vector and transposed products, scaling, rank-one
/// updates, and symmetric eigendecomposition. All dense implementations work
/// in pure Rust. Specify `M` on the solver; shared progress has no matrix type.
///
/// # Benchmarks
///
/// [Active CMA-ES benchmarks](https://basin.rs/guide/solvers/global-and-stochastic/cma-es/#benchmarks)
///
/// # Examples
///
/// ```
/// use basin::{CmaEs, CostFunction, DenseMatrix, Executor, PopulationProgress};
/// struct Sphere;
/// impl CostFunction for Sphere {
///     type Param = Vec<f64>;
///     type Output = f64;
///     type Error = std::convert::Infallible;
///     fn cost(&self, x: &Self::Param) -> Result<f64, Self::Error> {
///         Ok(x.iter().map(|x| x * x).sum())
///     }
/// }
/// let result = Executor::new(
///     Sphere,
///     CmaEs::<_, DenseMatrix>::new(42, 0.3),
///     PopulationProgress::from_point(vec![1.0, 2.0]),
/// ).max_iter(100).run()?;
/// let incumbent = result.selected_record().expect("expected an incumbent");
/// assert!(incumbent.cost.unwrap() < 1e-6);
/// # Ok::<(), std::convert::Infallible>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CmaEs<V, M, F: Scalar = f64, Evaluation = SerialEvaluation> {
    distribution_tolerance: Option<F>,
    distribution_tolerance_configured: bool,
    lambda_override: Option<usize>,
    /// Rebuilt from the fresh seed dimension and configured population size.
    constants: Option<CmaConstants<F>>,
    rng: ChaCha8Rng,
    initial_sigma: F,
    initial_stds: Option<V>,
    seed: u64,
    pub(crate) work: Option<Distribution<V, M, F>>,
    #[cfg_attr(
        feature = "serde",
        serde(default = "default_eigen_update_period")
    )]
    eigen_update_period: std::num::NonZeroU64,
    #[cfg_attr(feature = "serde", serde(skip))]
    evaluation: std::marker::PhantomData<fn() -> Evaluation>,
}

pub(super) fn default_eigen_update_period() -> std::num::NonZeroU64 {
    std::num::NonZeroU64::MIN
}

/// Derived CMA-ES constants (Hansen 2016 Table 1), rebuilt at fresh initialization.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct CmaConstants<F = f64> {
    pub(crate) n: usize,
    pub(crate) lambda: usize,
    pub(crate) mu: usize,
    /// All λ recombination weights (sum of positives = 1; negatives
    /// scaled per Hansen Table 1 rows (50)–(53)).
    pub(crate) weights: Vec<F>,
    /// `µ_eff = (Σ_{i=1..µ} w_i)² / Σ_{i=1..µ} w_i² = 1 / Σ w_i²`
    /// because the positive weights sum to 1.
    pub(crate) mu_eff: F,
    /// `Σ_{i=1..λ} w_i`. Negative when negative weights are in use
    /// (default setting); the C-update scalar `1 − c_µ · sum_w`
    /// inflates rather than decays C as a result. With Hansen's
    /// `α_µ_minus = 1 + c_1/c_µ` choice, `c_1 + c_µ · sum_w ≈ 0`,
    /// so the C scalar is approximately 1 (eq. 47).
    pub(crate) sum_w: F,
    pub(crate) c_sigma: F,
    pub(crate) d_sigma: F,
    pub(crate) c_c: F,
    pub(crate) c_1: F,
    pub(crate) c_mu: F,
    pub(crate) expected_norm: F,
    /// `(1.4 + 2/(n+1)) · E‖N(0,I)‖`, the RHS of the h_σ test (eq. 47
    /// callout footnote or Hansen 2016 p. 31).
    pub(crate) h_sigma_threshold: F,
}

impl<V, M, F: Scalar, Evaluation> CmaEs<V, M, F, Evaluation> {
    /// Stop when the largest distribution axis standard deviation is < the tolerance.
    ///
    /// Disabled by default. `None` disables the test and zero requests an
    /// exact-zero threshold. The tolerance must be finite and nonnegative.
    /// Checked at initialized iteration boundaries. This observation does not
    /// change the algorithm's radius or step-size update schedule.
    pub fn with_absolute_distribution_size_tolerance(
        mut self,
        value: impl Into<Option<F>>,
    ) -> Self {
        self.distribution_tolerance =
            crate::core::convergence::optional_tolerance(value);
        self.distribution_tolerance_configured = true;
        self
    }

    /// Refresh the covariance eigendecomposition every `generations` updates.
    ///
    /// The default is one. Larger periods reduce eigensolver work while the
    /// covariance continues to adapt every generation (Hansen 2016 Appendix
    /// B.2). Sampling, whitening, principal-axis diagnostics, and the TolX test
    /// use the last refreshed eigenpairs, which can lag the covariance. Larger
    /// periods change the numerical trajectory and can affect convergence.
    /// Fresh initialization restarts the schedule; exact continuation retains it.
    ///
    /// # Panics
    ///
    /// Panics if `generations` is zero.
    pub fn with_eigen_update_period(mut self, generations: u64) -> Self {
        self.eigen_update_period = std::num::NonZeroU64::new(generations)
            .expect("eigen update period must be at least one generation");
        self
    }

    /// Set initial per-coordinate standard deviations. `None` restores isotropy.
    /// Each entry must be finite and positive, and its dimension must match the
    /// initial mean. Validation runs at fresh initialization.
    pub fn with_stds(mut self, stds: impl Into<Option<V>>) -> Self {
        self.initial_stds = stds.into();
        self
    }

    /// The current distribution mean, available after initialization.
    pub fn mean(&self) -> Option<&V> {
        self.work.as_ref().map(|work| &work.m)
    }

    /// The current overall step size, available after initialization.
    pub fn sigma(&self) -> Option<F> {
        self.work.as_ref().map(|work| work.sigma)
    }

    /// Borrow the live axes, covariance, and evolution paths after initialization.
    ///
    /// Reading this view performs no evaluations and changes no model or sampling
    /// schedule. See [`diagnostics::DistributionRef`] for boundary and continuation
    /// semantics.
    pub fn distribution(
        &self,
    ) -> Option<diagnostics::DistributionRef<'_, V, M, F>> {
        self.work.as_ref().map(|work| diagnostics::DistributionRef {
            mean: &work.m,
            sigma: work.sigma,
            distribution_tolerance: self.distribution_tolerance,
            covariance: &work.c,
            principal_axis_stds: &work.d,
            covariance_path: &work.p_c,
            step_size_path: &work.p_sigma,
            generation: work.generation,
        })
    }

    /// Override the default population size. The default
    /// `4 + ⌊3 ln n⌋` is what Hansen's tutorial recommends and is
    /// honest for general black-box use; increasing `λ` improves
    /// global-search robustness at the cost of per-iter convergence
    /// rate (Hansen 2016 Section A *Default Parameters*).
    ///
    /// # Panics
    ///
    /// Panics if `lambda < 4`. Smaller populations are explicitly
    /// not recommended (Hansen 2016 footnote 30: "Decreasing λ is not
    /// recommended").
    pub fn with_lambda(mut self, lambda: usize) -> Self {
        assert!(
            lambda >= 4,
            "CmaEs requires lambda >= 4, got {} (Hansen 2016 footnote 30: \
             smaller populations have strong adverse effects on performance)",
            lambda
        );
        self.lambda_override = Some(lambda);
        self
    }

    /// Default population size for dimension `n`: `4 + ⌊3 ln n⌋`
    /// (Hansen 2016 eq. 48). Exposed so callers can match the solver's
    /// internal default without re-deriving the formula.
    pub fn default_lambda(n: usize) -> usize {
        4 + (3.0 * (n as f64).ln()).floor() as usize
    }
}

/// Asymptotic expansion of `E‖N(0, I_n)‖ = √2 Γ((n+1)/2) / Γ(n/2)`.
/// Accurate to ~10 digits for `n ≥ 1`; avoids needing `lgamma` (which
/// is not in stable `std`).
pub(crate) fn expected_norm_n01<F: Scalar>(n: usize) -> F {
    let n_f = F::from_usize(n).unwrap();
    let one = F::one();
    let four = F::from_f64(4.0).unwrap();
    let twenty_one = F::from_f64(21.0).unwrap();
    n_f.sqrt() * (one - one / (four * n_f) + one / (twenty_one * n_f * n_f))
}

/// Compute the recombination weights and derived constants per
/// Hansen 2016 Table 1 rows (49)–(53), plus `µ_eff` and `µ_eff_neg`.
/// Returns `(weights, mu_eff, sum_w)`.
pub(crate) fn compute_weights<F: Scalar>(
    n: usize,
    lambda: usize,
    c_1: F,
    c_mu: F,
) -> (Vec<F>, F, F) {
    let mu = lambda / 2;
    let one = F::one();
    let two = F::from_f64(2.0).unwrap();
    let zero = F::zero();
    let lambda_f = F::from_usize(lambda).unwrap();
    // Raw preliminary weights w_i' = ln((λ+1)/2) − ln i (eq. 49).
    let raw: Vec<F> = (1..=lambda)
        .map(|i| ((lambda_f + one) / two).ln() - F::from_usize(i).unwrap().ln())
        .collect();

    // Positive sum and negative sum (over raw values).
    let sum_pos: F = raw[..mu].iter().copied().sum();
    // µ_eff is defined on the *positive* weights only and is invariant
    // under positive-rescaling, so compute it from raw[..mu] (eq. 8 /
    // Table 1 caption).
    let raw_pos_norm_sq: F = raw[..mu].iter().map(|w| *w * *w).sum();
    let mu_eff = sum_pos * sum_pos / raw_pos_norm_sq;

    // µ_eff_neg from negative-portion raws (Table 1 caption).
    let sum_neg: F = raw[mu..].iter().copied().sum();
    let raw_neg_norm_sq: F = raw[mu..].iter().map(|w| *w * *w).sum();
    let mu_eff_neg = if raw_neg_norm_sq > zero {
        sum_neg * sum_neg / raw_neg_norm_sq
    } else {
        zero
    };

    // Three bounds on the negative-weight scale (eqs. 50–52).
    let alpha_mu_minus = one + c_1 / c_mu;
    let alpha_mu_eff_minus = one + two * mu_eff_neg / (mu_eff + two);
    let alpha_pos_def_minus =
        (one - c_1 - c_mu) / (F::from_usize(n).unwrap() * c_mu);
    let alpha_neg = alpha_mu_minus
        .min(alpha_mu_eff_minus)
        .min(alpha_pos_def_minus);

    // Final weights (eq. 53):
    // - positive: w_i = w_i' / Σ|w_j'|+ (positives sum to 1).
    // - negative: w_i = (alpha_neg / Σ|w_j'|−) · w_i'.
    let sum_abs_neg: F = raw[mu..].iter().map(|w| -*w).sum();
    let mut weights = Vec::with_capacity(lambda);
    for (i, &raw_i) in raw.iter().enumerate() {
        let w = if i < mu {
            raw_i / sum_pos
        } else if sum_abs_neg > zero {
            alpha_neg * raw_i / sum_abs_neg
        } else {
            zero
        };
        weights.push(w);
    }

    let sum_w: F = weights.iter().copied().sum();
    (weights, mu_eff, sum_w)
}

/// Compute the derived CMA-ES constants (Hansen 2016 Table 1) for
/// dimension `n` and population size `lambda`. Shared by [`CmaEs`] and
/// [`BoundedCmaEs`](crate::solver::BoundedCmaEs)'s init.
pub(crate) fn compute_constants<F: Scalar>(
    n: usize,
    lambda: usize,
) -> CmaConstants<F> {
    let mu = lambda / 2;
    let one = F::one();
    let two = F::from_f64(2.0).unwrap();
    let zero = F::zero();
    let n_f = F::from_usize(n).unwrap();
    let lambda_f = F::from_usize(lambda).unwrap();
    // Hansen Table 1 rows (55)–(58).
    let alpha_cov = two;
    // The c_1 / c_µ formulas need µ_eff, which depends on positive
    // weights only. Compute µ_eff once from the raw weights to feed
    // c_1 / c_µ, then re-derive the final negative weights against
    // those c_1 / c_µ via `compute_weights` (Hansen explains the
    // apparent circular dependency in Appendix A: µ_eff is invariant
    // under positive-weight rescaling, so a one-shot computation
    // suffices).
    let raw: Vec<F> = (1..=lambda)
        .map(|i| ((lambda_f + one) / two).ln() - F::from_usize(i).unwrap().ln())
        .collect();
    let sum_pos: F = raw[..mu].iter().copied().sum();
    let mu_eff_provisional =
        sum_pos * sum_pos / raw[..mu].iter().map(|w| *w * *w).sum::<F>();

    let c_1 = alpha_cov
        / ((n_f + F::from_f64(1.3).unwrap())
            * (n_f + F::from_f64(1.3).unwrap())
            + mu_eff_provisional);
    let c_mu_unbounded = alpha_cov
        * (mu_eff_provisional - two + one / mu_eff_provisional)
        / ((n_f + two) * (n_f + two) + alpha_cov * mu_eff_provisional / two);
    let c_mu = (one - c_1).min(c_mu_unbounded);

    let (weights, mu_eff, sum_w) = compute_weights::<F>(n, lambda, c_1, c_mu);

    let c_sigma = (mu_eff + two) / (n_f + mu_eff + F::from_f64(5.0).unwrap());
    // d_σ = 1 + 2 · max(0, √((µ_eff−1)/(n+1)) − 1) + c_σ
    // (Hansen 2016 Table 1 row 55).
    let d_sigma = {
        let inner = ((mu_eff - one) / (n_f + one)).sqrt() - one;
        one + two * inner.max(zero) + c_sigma
    };
    let c_c = (F::from_f64(4.0).unwrap() + mu_eff / n_f)
        / (n_f + F::from_f64(4.0).unwrap() + two * mu_eff / n_f);

    let expected_norm = expected_norm_n01::<F>(n);
    let h_sigma_threshold =
        (F::from_f64(1.4).unwrap() + two / (n_f + one)) * expected_norm;

    CmaConstants {
        n,
        lambda,
        mu,
        weights,
        mu_eff,
        sum_w,
        c_sigma,
        d_sigma,
        c_c,
        c_1,
        c_mu,
        expected_norm,
        h_sigma_threshold,
    }
}

/// Sample a fresh generation `x_k = m + σ B (D ⊙ z_k)` with
/// `z_k ~ N(0, I)` into `state.candidates` (cleared first). The
/// isotropic default (`B = I`, `D = 1`) reduces to `m + σ z_k`
/// bit-identically, so the single general path is used throughout.
/// Shared by [`CmaEs`] init and `next_iter`.
pub(crate) fn sample_generation<V, M, F>(
    state: &mut Distribution<V, M, F>,
    lambda: usize,
    rng: &mut ChaCha8Rng,
) where
    F: Scalar,
    V: VectorLen
        + Clone
        + ScaledAdd<F>
        + ComponentMulAssign
        + SampleStandardNormal,
    M: MatVec<V>,
{
    state.candidates.clear();
    for _ in 0..lambda {
        let z_k = V::sample_standard_normal(&state.m, rng);
        let mut bd_z = z_k;
        bd_z.component_mul_assign(&state.d);
        let bd_z = state.b.matvec(&bd_z);
        let mut x_k = state.m.clone();
        x_k.scaled_add(state.sigma, &bd_z);
        state.candidates.push(x_k);
    }
}

/// Sort `candidates` and `costs` jointly by ascending cost. NaN costs
/// sort last, so index 0 holds the best finite candidate whenever one
/// exists.
pub(crate) fn sort_population_ascending<V, F: PartialOrd>(
    candidates: &mut [V],
    costs: &mut [F],
) {
    let n = candidates.len();
    debug_assert_eq!(n, costs.len());
    let mut on_stack = [0; 64];
    let mut on_heap;
    let order = if n <= on_stack.len() {
        &mut on_stack[..n]
    } else {
        on_heap = vec![0; n];
        &mut on_heap
    };
    for (i, index) in order.iter_mut().enumerate() {
        *index = i;
    }
    order.sort_by(|&i, &j| nan_last_cmp(&costs[i], &costs[j]));
    // Walk each permutation cycle once, marking positions as they are placed.
    for start in 0..n {
        let mut current = start;
        loop {
            let next = std::mem::replace(&mut order[current], current);
            if next == start {
                break;
            }
            candidates.swap(current, next);
            costs.swap(current, next);
            current = next;
        }
    }
}

/// Ascending `PartialOrd` comparison that orders NaN after every
/// non-NaN value (incomparable-with-itself is the generic NaN test),
/// so population sorts keep the "index 0 is the incumbent best"
/// invariant even when the cost function returns NaN on part of the
/// domain.
pub(crate) fn nan_last_cmp<F: PartialOrd>(a: &F, b: &F) -> std::cmp::Ordering {
    a.partial_cmp(b).unwrap_or_else(|| {
        let a_nan = a.partial_cmp(a).is_none();
        let b_nan = b.partial_cmp(b).is_none();
        match (a_nan, b_nan) {
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            _ => std::cmp::Ordering::Equal,
        }
    })
}

pub(crate) fn apply_permutation<T>(slice: &mut [T], idx: &[usize]) {
    let mut visited = vec![false; slice.len()];
    for start in 0..slice.len() {
        if visited[start] || idx[start] == start {
            visited[start] = true;
            continue;
        }
        let mut current = start;
        loop {
            let next = idx[current];
            visited[current] = true;
            if next == start {
                break;
            }
            slice.swap(current, next);
            current = next;
        }
    }
}

impl<P, V, M, F, Evaluation> Solver<P, PopulationProgress<V, F>>
    for CmaEs<V, M, F, Evaluation>
where
    F: Scalar,
    P: CostFunction<Param = V, Output = F>,
    Evaluation: CostBatch<P>,
    V: VectorLen
        + Clone
        + ScaledAdd<F>
        + ScaleInPlace<F>
        + ComponentMulAssign
        + NormSquared<F>
        + SampleStandardNormal
        + std::ops::Index<usize, Output = F>
        + std::ops::IndexMut<usize, Output = F>,
    M: MatrixIdentity
        + MatrixFromDiagonal<V>
        + MatVec<V>
        + MatTransposeVec<V>
        + ScaleInPlace<F>
        + RankOneUpdate<V, F>
        + SymmetricEigen<V>
        + Clone,
{
    type Error = P::Error;

    fn init(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut PopulationProgress<V, F>,
    ) -> Result<crate::SolverInit<F>, Self::Error> {
        let mean = state.seed().expect("CmaEs requires a mean seed").clone();
        state.reset();
        self.rng = ChaCha8Rng::seed_from_u64(self.seed);
        self.work = None;
        let n = mean.vec_len();
        let lambda = self
            .lambda_override
            .unwrap_or_else(|| Self::default_lambda(n));
        self.constants = Some(compute_constants::<F>(n, lambda));
        let mut work = Distribution::new(mean, self.initial_sigma);
        if let Some(stds) = &self.initial_stds {
            work = work.with_stds(stds.clone());
        }
        sample_generation(&mut work, lambda, &mut self.rng);
        work.costs = Evaluation::evaluate(problem, &work.candidates)?;
        sort_population_ascending(&mut work.candidates, &mut work.costs);
        work.m_cost = Some(problem.cost(&work.m)?);
        publish(&mut work, state);
        self.work = Some(work);
        Ok(crate::SolverInit::Ready)
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut PopulationProgress<V, F>,
    ) -> Result<crate::SolverStep<F>, Self::Error> {
        let work = self.work.as_mut().expect("CMA init must precede iteration");
        let k = self
            .constants
            .as_ref()
            .expect("CmaEs::init must run before next_iter");

        work.candidates = std::mem::take(&mut state.candidates);
        work.costs = std::mem::take(&mut state.costs);
        work.generation += 1;

        let one = F::one();
        let two = F::from_f64(2.0).unwrap();
        let zero = F::zero();

        // Rebuild y_{i:λ} = (x_{i:λ} − m) / σ for the *previous* m, σ.
        // (work.candidates carries the most recent generation's x's,
        // sorted ascending by cost.)
        let mut y_sorted: Vec<V> = work
            .candidates
            .iter()
            .map(|x| {
                let mut y = x.clone();
                y.scaled_add(-one, &work.m);
                y.scale_in_place(one / work.sigma);
                y
            })
            .collect();

        // ⟨y⟩_w = Σ_{i=1..µ} w_i y_{i:λ}.
        let mut y_w = work.m.clone();
        y_w.scale_in_place(zero);
        for (i, y_i) in y_sorted.iter().enumerate().take(k.mu) {
            y_w.scaled_add(k.weights[i], y_i);
        }

        // m ← m + σ ⟨y⟩_w (c_m = 1 by default).
        work.m.scaled_add(work.sigma, &y_w);

        // C^{−1/2} ⟨y⟩_w = B (D^{−1} ⊙ Bᵀ ⟨y⟩_w).
        let mut bt_y_w = work.b.mat_transpose_vec(&y_w);
        bt_y_w.component_mul_assign(&work.d_inv);
        let c_invsqrt_y_w = work.b.matvec(&bt_y_w);

        // p_σ ← (1 − c_σ) p_σ + √(c_σ(2 − c_σ) µ_eff) C^{−1/2} ⟨y⟩_w.
        work.p_sigma.scale_in_place(one - k.c_sigma);
        let coef_sigma = (k.c_sigma * (two - k.c_sigma) * k.mu_eff).sqrt();
        work.p_sigma.scaled_add(coef_sigma, &c_invsqrt_y_w);

        // σ ← σ exp((c_σ / d_σ) (‖p_σ‖ / E‖N(0,I)‖ − 1)).
        let p_sigma_norm = work.p_sigma.norm_squared().sqrt();
        let log_factor =
            (k.c_sigma / k.d_sigma) * (p_sigma_norm / k.expected_norm - one);
        work.sigma = work.sigma * log_factor.exp();

        // h_σ test (Hansen 2016 p. 31, denominator uses 2(g+1)).
        let g_for_h = (work.generation + 1) as i32;
        let exponent = 2 * g_for_h;
        let denom = (one - (one - k.c_sigma).powi(exponent)).sqrt();
        let h_sigma = if p_sigma_norm / denom < k.h_sigma_threshold {
            one
        } else {
            zero
        };

        // p_c ← (1 − c_c) p_c + h_σ √(c_c(2 − c_c) µ_eff) ⟨y⟩_w.
        work.p_c.scale_in_place(one - k.c_c);
        let coef_c = h_sigma * (k.c_c * (two - k.c_c) * k.mu_eff).sqrt();
        work.p_c.scaled_add(coef_c, &y_w);

        // C update (eq. 47):
        //   C ← (1 + c_1 δ_h − c_1 − c_µ Σ w_j) C
        //       + c_1 p_c p_cᵀ
        //       + c_µ Σ_i w_i° y_{i:λ} y_{i:λ}ᵀ
        // with w_i° = w_i for w_i ≥ 0, else w_i · n / ‖C^{−1/2} y_{i:λ}‖².
        let delta_h = (one - h_sigma) * k.c_c * (two - k.c_c);
        let c_scale = one + k.c_1 * delta_h - k.c_1 - k.c_mu * k.sum_w;
        work.c.scale_in_place(c_scale);
        work.c.rank_one_update(k.c_1, &work.p_c);
        // Negative-weight path rescales by n / ‖C^{−1/2} y_i‖²;
        // positive-weight path uses w_i directly (eq. 46).
        let n_f = F::from_usize(k.n).unwrap();
        for (i, y_i) in y_sorted.iter().enumerate() {
            let w_i = k.weights[i];
            let w_i_o = if w_i >= zero {
                w_i
            } else {
                // ‖C^{−1/2} y_i‖² = ‖D^{−1} ⊙ Bᵀ y_i‖² (orthogonal B).
                let mut bt_y = work.b.mat_transpose_vec(y_i);
                bt_y.component_mul_assign(&work.d_inv);
                let cinv_norm_sq = bt_y.norm_squared();
                if cinv_norm_sq > zero {
                    w_i * n_f / cinv_norm_sq
                } else {
                    // Pathological zero-direction; drop this contribution.
                    zero
                }
            };
            if w_i_o != zero {
                work.c.rank_one_update(k.c_mu * w_i_o, y_i);
            }
        }
        // Drop y_sorted now to free memory before the eigendecomposition.
        drop(std::mem::take(&mut y_sorted));

        // Keep the sampling and whitening factors together between refreshes.
        if work.generation % self.eigen_update_period.get() == 0 {
            let (b_new, eigs) = match work.c.try_eigh() {
                Ok(pair) => pair,
                Err(_) => {
                    state.candidates = std::mem::take(&mut work.candidates);
                    state.costs = std::mem::take(&mut work.costs);
                    return Ok(crate::SolverStep::stopped(
                        Termination::numerical_failure(
                            "CMA-ES covariance eigendecomposition failed.",
                        ),
                    ));
                }
            };
            work.b = b_new;
            // d_i = √max(λ_i, 0); d_inv_i = 1/d_i. Floating-point can produce
            // tiny negative eigenvalues even when the algorithm preserves
            // positive definiteness; clamp to a small positive floor before
            // taking the square root.
            let eig_floor = F::from_f64(1e-30).unwrap();
            for i in 0..k.n {
                let lam = eigs[i].max(eig_floor);
                let s = lam.sqrt();
                work.d[i] = s;
                work.d_inv[i] = one / s;
            }
        }

        // Sample new generation: x_k = m + σ B (D ⊙ z_k). Sampling is
        // sequential (the RNG draws define the reproducible trajectory);
        // the λ independent candidates then evaluate in one batch
        // using the configured evaluation mode.
        let lambda = k.lambda;
        sample_generation(work, lambda, &mut self.rng);
        work.costs = Evaluation::evaluate(problem, &work.candidates)?;
        sort_population_ascending(&mut work.candidates, &mut work.costs);

        // Evaluate the mean so param()/cost() report `m` (xfavorite).
        let m_cost = problem.cost(&work.m)?;
        work.m_cost = Some(m_cost);

        publish(work, state);
        Ok(crate::SolverStep::completed())
    }

    fn check_convergence(
        &mut self,
        _: &Problem<P>,
        _state: &PopulationProgress<V, F>,
    ) -> Option<Termination<F>> {
        let tolerance = self.distribution_tolerance?;
        let work = self.work.as_ref()?;
        let metric = work.sigma * work.max_axis_std();
        (metric.is_finite()
            && (metric < tolerance
                || (tolerance == F::zero() && metric == F::zero())))
        .then(|| {
            Termination::upper_bound(
                crate::ConvergenceTest::DistributionSize,
                metric,
                tolerance,
                tolerance,
                None,
            )
        })
    }
}

impl<V, M, F, Evaluation> crate::core::inner::ResumableInner<V, F>
    for CmaEs<V, M, F, Evaluation>
where
    F: Scalar,
    V: VectorLen
        + Clone
        + ScaleInPlace<F>
        + std::ops::IndexMut<usize, Output = F>,
    M: MatrixIdentity,
{
    type State = PopulationProgress<V, F>;

    /// Seed a new distribution at `x` with the supplied chain scale and RNG seed.
    /// Configuration carries over from the prototype, including anisotropic
    /// standard deviations. Initialization evaluates the mean and first generation.
    fn seed_chain(
        &self,
        x: &V,
        _fx: F,
        scale: F,
        seed: u64,
    ) -> (Self, Self::State) {
        // Exhaustive literal (no `..`) so a future hyperparameter
        // field fails to compile here instead of silently reverting
        // to its default in every chain. The constants cache is left
        // empty: `Solver::init` derives it from the chain's own
        // dimension.
        let cma = Self {
            evaluation: std::marker::PhantomData,
            lambda_override: self.lambda_override,
            distribution_tolerance: self.distribution_tolerance,
            distribution_tolerance_configured: self
                .distribution_tolerance_configured,
            constants: None,
            rng: ChaCha8Rng::seed_from_u64(seed),
            initial_sigma: scale,
            initial_stds: self.initial_stds.clone(),
            seed,
            work: None,
            eigen_update_period: self.eigen_update_period,
        };
        (cma, PopulationProgress::from_point(x.clone()))
    }

    /// Reset the local iteration counter so the resumed segment starts
    /// at iter 0; the evolution state (`m`, `σ`, `C`, paths, previous
    /// generation) persists—that's the chain.
    fn prepare_resume(&self, state: &mut Self::State) {
        state.reset_segment_iter();
    }

    fn configure_segment(
        &mut self,
        _state: &Self::State,
        control: crate::RunControl<Self::State, crate::LocalHooks>,
    ) -> crate::RunControl<Self::State, crate::LocalHooks> {
        if !self.distribution_tolerance_configured {
            self.distribution_tolerance = Some(
                F::from_f64(1e-12).unwrap()
                    * self.sigma().unwrap_or(self.initial_sigma),
            );
        }
        control
    }
}

pub(crate) fn publish<V: VectorLen + Clone, M, F: Scalar>(
    work: &mut Distribution<V, M, F>,
    state: &mut PopulationProgress<V, F>,
) {
    state
        .replace(
            std::mem::take(&mut work.candidates),
            std::mem::take(&mut work.costs),
        )
        .expect("CMA generation has matching shapes");
    state
        .publish_representative_from(
            &work.m,
            work.m_cost.expect("CMA mean is evaluated"),
        )
        .expect("CMA mean matches the population");
}

impl<V: VectorLen + Clone, M, F: Scalar, Evaluation>
    crate::core::inner::InitialState<V> for CmaEs<V, M, F, Evaluation>
{
    type State = PopulationProgress<V, F>;
    fn seed(&self, x: &V) -> Self::State {
        PopulationProgress::from_point(x.clone())
    }
}

#[cfg(feature = "parallel")]
impl<V, M, F: Scalar> CmaEs<V, M, F> {
    /// Evaluate independent candidates on the active Rayon pool.
    pub fn with_parallel_evaluation(
        self,
    ) -> CmaEs<V, M, F, crate::ParallelEvaluation> {
        let Self {
            distribution_tolerance,
            distribution_tolerance_configured,
            lambda_override,
            constants,
            rng,
            initial_sigma,
            initial_stds,
            seed,
            eigen_update_period,
            work,
            evaluation: _,
        } = self;
        CmaEs {
            distribution_tolerance,
            distribution_tolerance_configured,
            lambda_override,
            constants,
            rng,
            initial_sigma,
            initial_stds,
            seed,
            eigen_update_period,
            work,
            evaluation: std::marker::PhantomData,
        }
    }
}

impl<V, M, F: Scalar> CmaEs<V, M, F> {
    /// Configure a seeded CMA distribution with initial overall step size `sigma`.
    /// Supply the mean through [`PopulationProgress::from_point`]. Population
    /// size defaults to `4 + ⌊3 ln n⌋`; distribution-size convergence is disabled.
    ///
    /// # Panics
    ///
    /// Panics unless `sigma` is finite and strictly positive.
    pub fn new(seed: u64, sigma: F) -> Self {
        assert!(
            sigma.is_finite() && sigma > F::zero(),
            "initial sigma must be finite and positive"
        );
        Self {
            evaluation: std::marker::PhantomData,
            lambda_override: None,
            distribution_tolerance: None,
            distribution_tolerance_configured: false,
            constants: None,
            rng: ChaCha8Rng::seed_from_u64(seed),
            initial_sigma: sigma,
            initial_stds: None,
            seed,
            work: None,
            eigen_update_period: default_eigen_update_period(),
        }
    }
}

#[cfg(test)]
mod zero_tolerance_tests {
    use super::*;
    use crate::{BoundedCmaEs, DenseMatrix, PopulationProgress};
    use std::convert::Infallible;

    #[test]
    fn population_sort_preserves_equal_cost_order_and_candidate_alignment() {
        for n in [0, 1, 40, 64, 65, 256] {
            let original: Vec<_> = (0..n)
                .map(|i| match (i * 13 + n / 2) % 17 {
                    0 => f64::NAN,
                    1 => f64::INFINITY,
                    2 => f64::NEG_INFINITY,
                    3 => -0.0,
                    j => (j % 7) as f64,
                })
                .collect();
            let mut candidates: Vec<_> = (0..n).collect();
            let mut expected = candidates.clone();
            expected.sort_by(|&i, &j| nan_last_cmp(&original[i], &original[j]));
            let mut costs = original.clone();
            sort_population_ascending(&mut candidates, &mut costs);
            assert_eq!(candidates, expected);
            for (i, &cost) in candidates.into_iter().zip(&costs) {
                assert_eq!(cost.to_bits(), original[i].to_bits());
            }
        }
    }

    struct FlatBox<F>(Vec<F>, Vec<F>);

    impl<F: Scalar> crate::Constraints for FlatBox<F> {
        type Set = crate::ConstraintSet<crate::BoxBounds<Vec<F>>>;
        fn constraints(
            &self,
        ) -> <Self::Set as crate::ConstraintDescription>::Borrowed<'_> {
            crate::ConstraintSet::new().with_bounds(crate::BoxBounds::new(
                Some(&self.0),
                Some(&self.1),
            ))
        }
    }
    impl<F: Scalar> CostFunction for FlatBox<F> {
        type Param = Vec<F>;
        type Output = F;
        type Error = Infallible;
        fn cost(&self, _: &Vec<F>) -> Result<F, Infallible> {
            Ok(F::zero())
        }
    }

    fn check<F: Scalar + Send + Sync>()
    where
        Vec<F>: SampleStandardNormal,
    {
        let mut problem = Problem::new(crate::SamplingDomain::new(FlatBox(
            vec![-F::one()],
            vec![F::one()],
        )));
        let mut solver: CmaEs<Vec<F>, DenseMatrix<F>, F> =
            CmaEs::new(42, F::one())
                .with_absolute_distribution_size_tolerance(F::zero());
        let mut state = PopulationProgress::from_point(vec![F::zero()]);
        assert!(solver.init(&mut problem, &mut state).unwrap().is_ready());
        assert!(solver.check_convergence(&problem, &state).is_none());
        solver.work.as_mut().unwrap().sigma = F::zero();
        assert!(
            solver
                .check_convergence(&problem, &state)
                .unwrap()
                .is_converged()
        );
        let mut problem =
            Problem::new(FlatBox(vec![-F::one()], vec![F::one()]));
        let mut bounded: BoundedCmaEs<Vec<F>, DenseMatrix<F>, F> =
            BoundedCmaEs::new(42, F::one())
                .with_absolute_distribution_size_tolerance(F::zero());
        let mut state = PopulationProgress::from_point(vec![F::zero()]);
        assert!(bounded.init(&mut problem, &mut state).unwrap().is_ready());
        assert!(bounded.check_convergence(&problem, &state).is_none());
        bounded.work.as_mut().unwrap().sigma = F::zero();
        assert!(
            bounded
                .check_convergence(&problem, &state)
                .unwrap()
                .is_converged()
        );
    }

    #[test]
    fn zero_tolx_observes_exact_distribution_collapse() {
        check::<f64>();
        check::<f32>();
    }

    #[test]
    fn periodic_refresh_retains_eigensolver_failure_reporting() {
        let mut problem = Problem::new(crate::SamplingDomain::new(FlatBox(
            vec![-1.0; 3],
            vec![1.0; 3],
        )));
        let mut solver = CmaEs::<Vec<f64>, DenseMatrix>::new(42, 1.0)
            .with_eigen_update_period(3);
        let mut state = PopulationProgress::from_point(vec![0.0; 3]);
        assert!(solver.init(&mut problem, &mut state).unwrap().is_ready());
        for _ in 0..2 {
            solver.next_iter(&mut problem, &mut state).unwrap();
        }
        let prior = state.clone();
        let invalid = DenseMatrix::from_row_slice(3, 3, &[f64::NAN; 9]);
        assert!(invalid.try_eigh().is_err());
        solver.work.as_mut().unwrap().c = invalid;
        let step = solver.next_iter(&mut problem, &mut state).unwrap();
        assert!(!step.completed);
        assert_eq!(
            step.termination.unwrap().code(),
            crate::TerminationCode::SolverFailed
        );
        assert_eq!(state, prior);
    }

    #[test]
    fn bounded_periodic_refresh_retains_eigensolver_failure_reporting() {
        let mut problem = Problem::new(FlatBox(vec![-1.0; 3], vec![1.0; 3]));
        let mut solver = BoundedCmaEs::<Vec<f64>, DenseMatrix>::new(42, 1.0)
            .with_eigen_update_period(3);
        let mut state = PopulationProgress::from_point(vec![0.0; 3]);
        assert!(solver.init(&mut problem, &mut state).unwrap().is_ready());
        for _ in 0..2 {
            solver.next_iter(&mut problem, &mut state).unwrap();
        }
        let before = *problem.counts();
        let prior = state.clone();
        solver.work.as_mut().unwrap().c =
            DenseMatrix::from_row_slice(3, 3, &[f64::NAN; 9]);
        let step = solver.next_iter(&mut problem, &mut state).unwrap();
        assert!(!step.completed);
        assert_eq!(
            step.termination.unwrap().code(),
            crate::TerminationCode::SolverFailed
        );
        assert_eq!(state, prior);
        assert_eq!(*problem.counts(), before);
    }
}
