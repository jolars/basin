use std::ops::IndexMut;

use crate::{SerialEvaluation, core::parallel::CostBatch};
use rand_distr::uniform::SampleUniform;

use crate::core::constraint::evaluation::BoxProblem;
use crate::core::math::{SampleUniformBox, Scalar, VectorLen};
use crate::core::problem::{CostFunction, Problem};
use crate::core::rng::{ChaCha8Rng, Rng, RngExt, SeedableRng};
use crate::core::solver::Solver;
use crate::core::state::PopulationProgress;
use crate::solver::cma_es::sort_population_ascending;

/// Mutation rule for [`De`]. See its formula table for the donor definitions.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum DeMutation {
    /// Random base plus one difference; the default.
    #[default]
    Rand1,
    /// Generation's best base plus one difference.
    Best1,
    /// Random base plus two differences; requires at least six members.
    Rand2,
    /// Generation's best base plus two differences; requires at least five members.
    Best2,
    /// Random base moved toward the best, plus one difference.
    RandToBest1,
    /// Target moved toward the best, plus one difference.
    CurrentToBest1,
}

impl DeMutation {
    fn peer_count(self) -> usize {
        match self {
            Self::Best1 | Self::CurrentToBest1 => 2,
            Self::Rand1 | Self::RandToBest1 => 3,
            Self::Best2 => 4,
            Self::Rand2 => 5,
        }
    }

    fn minimum_pop_size(self) -> usize {
        (self.peer_count() + 1).max(4)
    }
}

/// Crossover rule for [`De`], independent of its mutation rule.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum DeCrossover {
    /// Independent donor choices with one guaranteed donor coordinate; the default.
    #[default]
    Binomial,
    /// A consecutive, wrapping donor segment with at least one coordinate.
    Exponential,
}

/// Differential evolution over a finite box, with configurable mutation,
/// crossover, and generation-wise mutation dithering.
///
/// A stochastic, derivative-free optimizer for rugged continuous landscapes.
/// The default is Storn and Price's `DE/rand/1/bin`, with the original Basin
/// seeded trajectory. Select mutation and crossover independently using
/// [`with_mutation`](Self::with_mutation) and
/// [`with_crossover`](Self::with_crossover).
///
/// ```
/// use basin::{De, DeCrossover, DeMutation};
/// let solver = De::<f64>::new(42)
///     .with_mutation(DeMutation::Best1)
///     .with_crossover(DeCrossover::Exponential)
///     .with_dither(0.5, 1.0);
/// ```
///
/// # Algorithm
///
/// Each [`next_iter`](Solver::next_iter) performs one full generation and
/// `pop_size` cost evaluations. Every donor uses the frozen current population,
/// including its best member `b = x[0]`. Random peers `r0, …, r4` are pairwise
/// distinct and exclude the target `i`; the best member may also be a peer
/// when it differs from the target. The mutation scale is denoted by `F`:
///
/// | Mutation | Donor | Minimum population |
/// |---|---|---|
/// | `Rand1` (default) | `x[r0] + F·(x[r1] − x[r2])` | 4 |
/// | `Best1` | `b + F·(x[r0] − x[r1])` | 4 |
/// | `Rand2` | `x[r0] + F·(x[r1] + x[r2] − x[r3] − x[r4])` | 6 |
/// | `Best2` | `b + F·(x[r0] + x[r1] − x[r2] − x[r3])` | 5 |
/// | `RandToBest1` | `x[r0] + F·(b − x[r0]) + F·(x[r1] − x[r2])` | 4 |
/// | `CurrentToBest1` | `x[i] + F·(b − x[i] + x[r0] − x[r1])` | 4 |
///
/// The formulas follow the named strategies in SciPy 1.16.2. Basin retains
/// its own sampling order and repairs the donor *before* crossover: each
/// out-of-bounds or non-finite coordinate is replaced by a uniform draw from
/// its inclusive finite bounds. This avoids accumulating clipped donors at
/// the boundary. Overflow in mutation arithmetic is handled by the same repair.
///
/// - **Binomial crossover** independently chooses donor coordinates with
///   probability `CR`, with one uniformly chosen coordinate always taken
///   from the donor.
/// - **Exponential crossover** takes a consecutive, wrapping donor segment
///   starting at a uniformly chosen coordinate. It always copies the first
///   coordinate and continues with probability `CR`, up to the full dimension.
///
/// Both crossovers copy one donor coordinate when `CR = 0` and all coordinates
/// when `CR = 1`. Copied values can equal the target, including at fixed bounds.
/// All trials are evaluated in a batch, with deterministic ordering under
/// `parallel`. A trial replaces its target when its cost is no worse (`≤`).
/// The population is then sorted by cost, so `state.current_record().unwrap().cost.unwrap()` reports its best.
/// This is synchronous DE, corresponding to SciPy's `updating="deferred"`;
/// it does not reproduce SciPy's random trajectory.
///
/// # Defaults and dithering
///
/// Defaults are `Rand1`, `Binomial`, `F = 0.8`, `CR = 0.9`, and
/// [`default_pop_size(D)`](Self::default_pop_size) `= max(4, 10·D)`.
/// Use [`with_pop_size`](Self::with_pop_size), [`with_f`](Self::with_f), and
/// [`with_cr`](Self::with_cr) to override them.
/// [`with_dither(min, max)`](Self::with_dither) instead draws one `F` from
/// `[min, max)` before peer sampling in each generation. All donors share it.
/// `with_f` disables dithering; the last scale builder wins. Fixed scales and
/// dithering endpoints must be positive and finite, with `min < max`.
///
/// # Contract and lifecycle
///
/// The problem implements [`CostFunction`] and declares a box-only set with the
/// same vector type and scalar. Bounds must be non-empty, equal in length,
/// finite, and ordered (`lower[j] ≤ upper[j]`). Equal bounds pin a coordinate.
/// Invalid settings panic in their builders; initialization checks bounds and
/// the selected mutation's minimum population size, independently of builder
/// order. Typed problem errors propagate unchanged.
///
/// Supply [`PopulationProgress::empty`] to sample the configured population,
/// or [`PopulationProgress::from_population`] with that many finite vectors
/// whose dimension matches the bounds. Fresh initialization resets progress
/// and the configured [`ChaCha8Rng`], projects explicit members into the box,
/// and reevaluates every member. An explicit population with a different size
/// or dimension panics. Reusing final members is a population warm start;
/// an empty state reproduces the original seeded run.
/// [`DeInject`](crate::DeInject) accepts a configured `De` for local refinement.
///
/// The same seed and settings reproduce the trajectory, including with
/// parallel evaluation. Solver-aware exact checkpoints preserve configuration,
/// the live RNG, the population, and evaluation counts. The `serde` feature
/// enables serialization; checkpoint files require the same Basin version.
///
/// # Termination
///
/// There is no solver-internal optimality test. Configure optional
/// [`with_absolute_cost_change_tolerance`](Self::with_absolute_cost_change_tolerance)
/// or [`with_absolute_step_tolerance`](Self::with_absolute_step_tolerance),
/// and set execution budgets on [`Executor`](crate::Executor).
/// Greedy selection keeps the best cost non-increasing for finite objectives.
/// Optional change tests compare generation representatives, including
/// generations that retain the same best member.
///
/// # Backends
///
/// `Vec<F>`, `nalgebra::DVector<F>`, `ndarray::Array1<F>`, and `faer::Col<F>`
/// for every supported backend release, with `F = f32` or `f64`. Requires
/// [`SampleUniformBox`], [`VectorLen`], `Index<usize, Output = F>`,
/// `IndexMut<usize, Output = F>`, and `Clone`.
/// No matrix operations or BLAS/LAPACK provider are required.
///
/// # References
///
/// - R. Storn and K. Price, “Differential Evolution – A Simple and Efficient
///   Heuristic for Global Optimization over Continuous Spaces,”
///   *Journal of Global Optimization* 11 (1997), 341–359.
/// - [SciPy 1.16.2 differential evolution](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.optimize.differential_evolution.html):
///   mutation formulas, binomial and exponential crossover, and generation-wise
///   dithering. Donors and solution quality are checked against this version.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct De<F: Scalar = f64, Evaluation = SerialEvaluation> {
    pop_size_override: Option<usize>,
    f: F,
    cr: f64,
    seed: u64,
    rng: Option<ChaCha8Rng>,
    mutation: DeMutation,
    crossover: DeCrossover,
    dither: Option<(F, F)>,
    #[cfg_attr(feature = "serde", serde(skip))]
    parent_coordinates: Vec<F>,
    #[cfg_attr(feature = "serde", serde(skip))]
    evaluation: std::marker::PhantomData<fn() -> Evaluation>,
}

impl<F: Scalar> De<F> {
    /// Build a new DE with defaults (`F = 0.8`, `CR = 0.9`, `pop_size`
    /// resolved lazily to [`default_pop_size(D)`](De::default_pop_size)
    /// in [`Solver::init`]) and a PRNG seeded from `seed`.
    pub fn new(seed: u64) -> Self {
        Self {
            evaluation: std::marker::PhantomData,
            pop_size_override: None,
            f: F::from_f64(0.8).unwrap(),
            cr: 0.9,
            seed,
            rng: None,
            mutation: DeMutation::Rand1,
            crossover: DeCrossover::Binomial,
            dither: None,
            parent_coordinates: Vec::new(),
        }
    }
}

impl<F: Scalar> De<F> {
    /// Storn & Price's `10·D` rule, floored at 4 so mutation always has
    /// at least three peers to draw from. For non-empty parameter vectors,
    /// this default also satisfies every other mutation rule.
    ///
    /// `F`-free, so the `: Scalar` bound is dropped from this impl block;
    /// keeps `De::default_pop_size(D)` callable from the trait-impl
    /// `init` (`Self::default_pop_size`) and from F-agnostic test code
    /// (`De::default_pop_size(0)`, with `F` defaulting to `f64`).
    pub fn default_pop_size(n: usize) -> usize {
        (10 * n).max(4)
    }
}

impl<F: Scalar, Evaluation> De<F, Evaluation> {
    /// Select a mutation rule; defaults to [`DeMutation::Rand1`].
    ///
    /// Initialization checks the final population size against this rule,
    /// independently of builder order. `Rand2` needs six members, `Best2`
    /// needs five, and the other rules retain the minimum of four.
    pub fn with_mutation(mut self, mutation: DeMutation) -> Self {
        self.mutation = mutation;
        self
    }

    /// Select crossover independently of mutation; defaults to binomial.
    pub fn with_crossover(mut self, crossover: DeCrossover) -> Self {
        self.crossover = crossover;
        self
    }

    /// Draw one mutation scale uniformly from `[min, max)` per generation.
    ///
    /// All donors in that generation share the scale. The draw occurs before
    /// peer sampling, using the solver's seeded RNG. This overrides a previous
    /// [`with_f`](Self::with_f); calling `with_f` later disables dithering.
    /// There is no upper cap of two, matching Basin's fixed-scale API.
    ///
    /// # Panics
    ///
    /// Panics unless both endpoints are finite and `0 < min < max`.
    /// For a constant scale, use `with_f` instead of equal endpoints.
    pub fn with_dither(mut self, min: F, max: F) -> Self {
        assert!(
            min.is_finite() && max.is_finite() && min > F::zero() && min < max,
            "De dithering requires finite 0 < min < max, got {min:?}, {max:?}"
        );
        self.dither = Some((min, max));
        self
    }

    /// Override the population size (default
    /// [`default_pop_size(D)`](Self::default_pop_size), resolved at
    /// [`Solver::init`]).
    ///
    /// # Panics
    ///
    /// Panics if `pop_size < 4`. DE/rand/1 mutation samples three peers
    /// distinct from the target, so at least four individuals are
    /// required. Initialization also checks the selected mutation rule's
    /// minimum, which is five for `Best2` and six for `Rand2`.
    pub fn with_pop_size(mut self, pop_size: usize) -> Self {
        assert!(
            pop_size >= 4,
            "De requires pop_size >= 4 (DE/rand/1 mutation needs three peers distinct from the target), got {}",
            pop_size
        );
        self.pop_size_override = Some(pop_size);
        self
    }

    /// Override the mutation scale `F` (default `0.8`). Storn & Price
    /// recommend `F ∈ [0.4, 1.0]`; values near `0.5` mix conservatively,
    /// values near `1.0` explore aggressively. Disables previously configured
    /// [`with_dither`](Self::with_dither).
    ///
    /// # Panics
    ///
    /// Panics if `f` is not strictly positive and finite.
    pub fn with_f(mut self, f: F) -> Self {
        assert!(
            f.is_finite() && f > F::zero(),
            "De requires F > 0 and finite, got {:?}",
            f
        );
        self.f = f;
        self.dither = None;
        self
    }

    /// Override the crossover probability `CR` (default `0.9`). Larger
    /// `CR` ⇒ more donor coordinates per trial; `CR = 0` reduces to one
    /// donor coordinate (the `j_rand` guarantee), `CR ≈ 1` essentially
    /// replaces the entire target.
    ///
    /// # Panics
    ///
    /// Panics if `cr` is not in `[0, 1]`.
    pub fn with_cr(mut self, cr: f64) -> Self {
        assert!(
            (0.0..=1.0).contains(&cr),
            "De requires CR in [0, 1], got {}",
            cr
        );
        self.cr = cr;
        self
    }
}

#[inline]
fn pick_distinct<R>(
    n: usize,
    exclude: usize,
    count: usize,
    rng: &mut R,
) -> [usize; 5]
where
    R: Rng + ?Sized,
{
    debug_assert!(count <= 5 && n > count && exclude < n);
    let mut peers = [exclude; 5];
    // Both paths retain the same rejection sampling. Small populations fit
    // their exclusions in one bit set. For larger populations the unfilled
    // entries keep the target excluded until the last peer is drawn.
    if n <= u64::BITS as usize {
        let mut used = 1u64 << exclude;
        for peer in &mut peers[..count] {
            loop {
                let k = rng.random_range(0..n as u32) as usize;
                let bit = 1u64 << k;
                if used & bit == 0 {
                    used |= bit;
                    *peer = k;
                    break;
                }
            }
        }
        return peers;
    }
    for j in 0..count {
        peers[j] = loop {
            let k = rng.random_range(0..n);
            if !peers.contains(&k) {
                break k;
            }
        };
    }
    peers
}

#[inline]
fn write_donor<V, F>(
    donor: &mut V,
    mut component: impl FnMut(usize) -> F,
    mut repair: impl FnMut(usize, F) -> F,
) where
    V: VectorLen + IndexMut<usize, Output = F>,
{
    for j in 0..donor.vec_len() {
        donor[j] = repair(j, component(j));
    }
}

fn mutate<V, F>(
    donor: &mut V,
    mutation: DeMutation,
    population: &[F],
    target: usize,
    peers: &[usize],
    f: F,
    repair: impl FnMut(usize, F) -> F,
) where
    F: Scalar,
    V: VectorLen + IndexMut<usize, Output = F>,
{
    let dimension = donor.vec_len();
    let row = |i| &population[i * dimension..][..dimension];
    let best = row(0);
    match mutation {
        DeMutation::Rand1 | DeMutation::Best1 => {
            let (base, differences) = if mutation == DeMutation::Rand1 {
                (row(peers[0]), &peers[1..])
            } else {
                (best, peers)
            };
            let (left, right) = (row(differences[0]), row(differences[1]));
            write_donor(donor, |j| (left[j] - right[j]) * f + base[j], repair);
        }
        DeMutation::Rand2 | DeMutation::Best2 => {
            let (base, differences) = if mutation == DeMutation::Rand2 {
                (row(peers[0]), &peers[1..])
            } else {
                (best, peers)
            };
            let a = row(differences[0]);
            let b = row(differences[1]);
            let c = row(differences[2]);
            let d = row(differences[3]);
            write_donor(
                donor,
                |j| (a[j] + b[j] - c[j] - d[j]) * f + base[j],
                repair,
            );
        }
        DeMutation::RandToBest1 => {
            let base = row(peers[0]);
            let (left, right) = (row(peers[1]), row(peers[2]));
            write_donor(
                donor,
                |j| {
                    let toward_best = (best[j] - base[j]) * f + base[j];
                    (left[j] - right[j]) * f + toward_best
                },
                repair,
            );
        }
        DeMutation::CurrentToBest1 => {
            let base = row(target);
            let (left, right) = (row(peers[0]), row(peers[1]));
            write_donor(
                donor,
                |j| (best[j] - base[j] + left[j] - right[j]) * f + base[j],
                repair,
            );
        }
    }
}

// Finite bounds exclude infinities. The ordered comparisons also reject NaN.
fn repair_coordinate<F, R>(value: F, lo: F, hi: F, rng: &mut R) -> F
where
    F: Scalar + SampleUniform,
    R: Rng + ?Sized,
{
    if lo <= value && value <= hi {
        value
    } else {
        rng.random_range(lo..=hi)
    }
}

// rand samples f64 in multiples of 2^-53. Comparing those integer
// numerators to this cutoff gives the same strict comparison to CR.
fn binomial_cutoff(cr: f64) -> u64 {
    (cr * (1u64 << f64::MANTISSA_DIGITS) as f64).ceil() as u64
}

fn binomial_crossover<V, F>(
    target: &[F],
    trial: &mut V,
    cutoff: u64,
    rng: &mut ChaCha8Rng,
) where
    F: Scalar,
    V: IndexMut<usize, Output = F>,
{
    let forced = rng.random_range(0..target.len());
    for (j, &value) in target.iter().enumerate() {
        if j != forced
            && rng.next_u64() >> (u64::BITS - f64::MANTISSA_DIGITS) >= cutoff
        {
            trial[j] = value;
        }
    }
}

fn exponential_crossover<V, F, R>(
    target: &[F],
    trial: &mut V,
    cr: f64,
    rng: &mut R,
) where
    F: Scalar,
    V: IndexMut<usize, Output = F>,
    R: Rng + ?Sized,
{
    let n = target.len();
    let start = rng.random_range(0..n);
    let mut donor_len = 1;
    while donor_len < n && rng.random::<f64>() < cr {
        donor_len += 1;
    }
    let end = (start + donor_len) % n;
    for j in (end..n).chain(0..end).take(n - donor_len) {
        trial[j] = target[j];
    }
}

// Retain the frozen parents while writing and evaluating the trials in
// the population's storage. Restore the parents if the batch aborts.
struct TrialBatch<'a, V: IndexMut<usize, Output = F>, F: Scalar> {
    candidates: &'a mut [V],
    parents: &'a [F],
    dimension: usize,
    restore_on_drop: bool,
}

impl<'a, V, F> TrialBatch<'a, V, F>
where
    V: IndexMut<usize, Output = F>,
    F: Scalar,
{
    fn new(
        candidates: &'a mut [V],
        parents: &'a mut [F],
        dimension: usize,
    ) -> Self {
        for (candidate, parent) in
            candidates.iter().zip(parents.chunks_exact_mut(dimension))
        {
            for (j, value) in parent.iter_mut().enumerate() {
                *value = candidate[j];
            }
        }
        Self {
            candidates,
            parents,
            dimension,
            restore_on_drop: true,
        }
    }

    fn select(mut self, costs: &mut [F], trial_costs: &[F]) {
        self.restore_on_drop = false;
        for (i, ((candidate, parent), cost)) in self
            .candidates
            .iter_mut()
            .zip(self.parents.chunks_exact(self.dimension))
            .zip(costs)
            .enumerate()
        {
            // Equal-cost replacements keep the population moving on plateaus.
            if let Some(&next) =
                trial_costs.get(i).filter(|&&next| next <= *cost)
            {
                *cost = next;
            } else {
                for (j, &value) in parent.iter().enumerate() {
                    candidate[j] = value;
                }
            }
        }
    }
}

impl<V, F> Drop for TrialBatch<'_, V, F>
where
    V: IndexMut<usize, Output = F>,
    F: Scalar,
{
    fn drop(&mut self) {
        if self.restore_on_drop {
            for (candidate, parent) in self
                .candidates
                .iter_mut()
                .zip(self.parents.chunks_exact(self.dimension))
            {
                for (j, &value) in parent.iter().enumerate() {
                    candidate[j] = value;
                }
            }
        }
    }
}

impl<P, V, F, Evaluation> Solver<P, PopulationProgress<V, F>>
    for De<F, Evaluation>
where
    F: Scalar + SampleUniform,
    P: CostFunction<Param = V, Output = F> + BoxProblem<Param = V>,
    Evaluation: CostBatch<P>,
    V: VectorLen + Clone + SampleUniformBox + IndexMut<usize, Output = F>,
{
    type Error = crate::ConstraintSolveError<P::Error>;

    fn init(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut PopulationProgress<V, F>,
    ) -> Result<crate::SolverInit<F>, Self::Error> {
        crate::core::constraint::evaluation::validate_box_problem(
            problem.inner(),
            None,
            true,
        )
        .map_err(crate::core::constraint::evaluation::invalid)?;
        let (lo, hi) =
            problem.inner().box_bounds().expect("validated box bounds");
        let n = lo.vec_len();
        assert!(n > 0, "De requires non-empty parameter bounds");
        let pop_size = self
            .pop_size_override
            .unwrap_or_else(|| De::<F>::default_pop_size(n));
        // Check the final configuration so builder order cannot affect validity.
        let minimum = self.mutation.minimum_pop_size();
        assert!(
            pop_size >= minimum,
            "De {:?} requires pop_size >= {minimum} (got {pop_size})",
            self.mutation
        );
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        state.reset();
        super::population::prepare_population(
            &mut state.candidates,
            lo,
            hi,
            pop_size,
            &mut rng,
        );
        state.costs = Evaluation::evaluate(problem, &state.candidates)?;
        sort_population_ascending(&mut state.candidates, &mut state.costs);
        state.select_first_member();
        self.rng = Some(rng);
        Ok(crate::SolverInit::Ready)
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut PopulationProgress<V, F>,
    ) -> Result<crate::SolverStep<F>, Self::Error> {
        let (lo, hi) =
            problem.inner().box_bounds().expect("validated box bounds");
        let rng = self
            .rng
            .as_mut()
            .expect("De::init must run before next_iter");
        let np = state.candidates.len();
        let f = match self.dither {
            Some((min, max)) => rng.random_range(min..max),
            None => self.f,
        };

        // Every trial uses the same frozen parent generation, even though
        // the candidates are overwritten while the trials are constructed.
        let dimension = state.candidates[0].vec_len();
        let size = np.checked_mul(dimension).expect("population size overflow");
        self.parent_coordinates.resize(size, F::zero());
        let trials = TrialBatch::new(
            &mut state.candidates,
            &mut self.parent_coordinates,
            dimension,
        );
        let count = self.mutation.peer_count();
        let cutoff = binomial_cutoff(self.cr);
        for (i, (trial, parent)) in trials
            .candidates
            .iter_mut()
            .zip(trials.parents.chunks_exact(dimension))
            .enumerate()
        {
            let peers = pick_distinct(np, i, count, rng);
            mutate(
                trial,
                self.mutation,
                trials.parents,
                i,
                &peers[..count],
                f,
                |j, value| repair_coordinate(value, lo[j], hi[j], rng),
            );
            match self.crossover {
                DeCrossover::Binomial => {
                    binomial_crossover(parent, trial, cutoff, rng)
                }
                DeCrossover::Exponential => {
                    exponential_crossover(parent, trial, self.cr, rng)
                }
            }
        }
        let trial_costs = Evaluation::evaluate(problem, trials.candidates)?;
        trials.select(&mut state.costs, &trial_costs);
        sort_population_ascending(&mut state.candidates, &mut state.costs);
        state.select_first_member();
        Ok(crate::SolverStep::completed())
    }
}

#[cfg(feature = "parallel")]
impl<F: Scalar> De<F> {
    /// Evaluate independent candidates on the active Rayon pool.
    pub fn with_parallel_evaluation(self) -> De<F, crate::ParallelEvaluation> {
        let Self {
            pop_size_override,
            f,
            cr,
            seed,
            rng,
            mutation,
            crossover,
            dither,
            parent_coordinates,
            evaluation: _,
        } = self;
        De {
            pop_size_override,
            f,
            cr,
            seed,
            rng,
            mutation,
            crossover,
            dither,
            parent_coordinates,
            evaluation: std::marker::PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::ChaCha8Rng;

    const MUTATIONS: [DeMutation; 6] = [
        DeMutation::Rand1,
        DeMutation::Best1,
        DeMutation::Rand2,
        DeMutation::Best2,
        DeMutation::RandToBest1,
        DeMutation::CurrentToBest1,
    ];

    #[test]
    fn mutation_donors_match_scipy_1_16_2() {
        let population = [
            1.0, 2.0, 3.0, 2.0, -1.0, 4.0, 4.0, 5.0, -2.0, -3.0, 1.0, 2.0, 6.0,
            -4.0, 1.0, 0.0, 3.0, -5.0,
        ];
        let rows: Vec<_> =
            include_str!("../../tests/fixtures/de_mutations.tsv")
                .lines()
                .filter(|line| !line.starts_with('#'))
                .collect();
        assert_eq!(rows.len(), MUTATIONS.len());
        for (mutation, row) in MUTATIONS.into_iter().zip(rows) {
            let expected: Vec<f64> = row
                .split_whitespace()
                .skip(1)
                .map(|x| x.parse().unwrap())
                .collect();
            let mut actual = vec![0.0; 3];
            mutate(
                &mut actual,
                mutation,
                &population,
                3,
                &[1, 2, 4, 5, 0],
                0.5,
                |_, value| value,
            );
            assert_eq!(actual, expected, "{mutation:?}");
        }
    }

    #[test]
    fn peer_sampling_excludes_target_at_minimum_population_sizes() {
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        for count in 2..=5 {
            let n = count + 1;
            for target in 0..n {
                for _ in 0..100 {
                    let peers = pick_distinct(n, target, count, &mut rng);
                    let mut actual = peers[..count].to_vec();
                    actual.sort_unstable();
                    let expected: Vec<_> =
                        (0..n).filter(|&i| i != target).collect();
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn peer_sampling_retains_the_original_draw_order() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut reference = rng.clone();
        for n in [6, 40, 64, 65, 200] {
            for exclude in [0, n - 1] {
                for count in 2..=5 {
                    let mut expected = Vec::new();
                    while expected.len() < count {
                        let k = reference.random_range(0..n);
                        if k != exclude && !expected.contains(&k) {
                            expected.push(k);
                        }
                    }
                    let peers = pick_distinct(n, exclude, count, &mut rng);
                    assert_eq!(peers[..count], expected);
                    assert_eq!(rng.get_word_pos(), reference.get_word_pos());
                }
            }
        }
    }

    #[test]
    fn exponential_crossover_copies_one_wrapping_segment() {
        let target = vec![0.0; 5];
        let donor = vec![1.0; 5];
        let mut saw_wrapping = false;
        for seed in 0..100 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut trial = donor.clone();
            exponential_crossover(&target, &mut trial, 0.6, &mut rng);
            assert!(trial.contains(&1.0));
            let transitions =
                (0..5).filter(|&i| trial[i] != trial[(i + 1) % 5]).count();
            assert!(transitions <= 2, "non-contiguous crossover: {trial:?}");
            saw_wrapping |=
                trial[0] == 1.0 && trial[4] == 1.0 && trial.contains(&0.0);
            trial.clone_from(&donor);
            exponential_crossover(&target, &mut trial, 0.0, &mut rng);
            assert_eq!(trial.iter().filter(|&&x| x == 1.0).count(), 1);
            trial.clone_from(&donor);
            exponential_crossover(&target, &mut trial, 1.0, &mut rng);
            assert_eq!(trial, donor);
            for cr in [0.0, 0.5, 1.0] {
                let mut trial = [1.0];
                exponential_crossover(&[0.0], &mut trial, cr, &mut rng);
                assert_eq!(trial, [1.0]);
            }
        }
        assert!(saw_wrapping);
    }

    struct Plateau {
        lower: Vec<f64>,
        upper: Vec<f64>,
    }

    impl crate::Constraints for Plateau {
        type Set = crate::ConstraintSet<crate::BoxBounds<Vec<f64>>>;
        fn constraints(
            &self,
        ) -> <Self::Set as crate::ConstraintDescription>::Borrowed<'_> {
            crate::ConstraintSet::new().with_bounds(crate::BoxBounds::new(
                Some(&self.lower),
                Some(&self.upper),
            ))
        }
    }
    impl CostFunction for Plateau {
        type Param = Vec<f64>;
        type Output = f64;
        type Error = std::convert::Infallible;
        fn cost(&self, _: &Vec<f64>) -> Result<f64, Self::Error> {
            Ok(0.0)
        }
    }

    #[test]
    fn failed_trial_evaluation_restores_the_parent_population() {
        struct Fallible {
            bounds: Plateau,
            calls: std::cell::Cell<usize>,
        }
        impl crate::Constraints for Fallible {
            type Set = <Plateau as crate::Constraints>::Set;

            fn constraints(
                &self,
            ) -> <Self::Set as crate::ConstraintDescription>::Borrowed<'_>
            {
                crate::Constraints::constraints(&self.bounds)
            }
        }
        impl CostFunction for Fallible {
            type Param = Vec<f64>;
            type Output = f64;
            type Error = &'static str;

            fn cost(&self, x: &Vec<f64>) -> Result<f64, Self::Error> {
                let calls = self.calls.get();
                self.calls.set(calls + 1);
                if calls == 6 {
                    Err("trial failed")
                } else {
                    Ok(x.iter().sum())
                }
            }
        }

        let mut problem = Problem::new(Fallible {
            bounds: Plateau {
                lower: vec![-1.0; 2],
                upper: vec![1.0; 2],
            },
            calls: std::cell::Cell::new(0),
        });
        let mut solver = De::new(42).with_pop_size(4);
        let mut state = PopulationProgress::empty();
        assert!(solver.init(&mut problem, &mut state).unwrap().is_ready());
        let before = state.clone();
        let error = solver.next_iter(&mut problem, &mut state).unwrap_err();
        assert!(matches!(
            error,
            crate::ConstraintSolveError::Evaluation("trial failed")
        ));
        assert_eq!(state, before);
        assert_eq!(problem.counts().cost_evals, 8);
    }

    #[test]
    fn dithering_draws_one_shared_scale_before_each_generation() {
        for mutation in MUTATIONS {
            for crossover in [DeCrossover::Binomial, DeCrossover::Exponential] {
                let mut problem = Problem::new(Plateau {
                    lower: vec![-2.0; 3],
                    upper: vec![3.0; 3],
                });
                let make = || {
                    De::new(17)
                        .with_pop_size(8)
                        .with_mutation(mutation)
                        .with_crossover(crossover)
                };
                let mut dithered = make().with_dither(0.3, 1.7);
                let mut fixed = make();
                let mut actual = PopulationProgress::empty();
                assert!(
                    dithered
                        .init(&mut problem, &mut actual)
                        .unwrap()
                        .is_ready()
                );
                let mut expected = PopulationProgress::empty();
                assert!(
                    fixed.init(&mut problem, &mut expected).unwrap().is_ready()
                );
                let mut scales = Vec::new();
                for _ in 0..4 {
                    let mut rng = dithered.rng.clone().unwrap();
                    let scale = rng.random_range(0.3..1.7);
                    scales.push(scale);
                    fixed = fixed.with_f(scale);
                    fixed.rng = Some(rng);
                    dithered.next_iter(&mut problem, &mut actual).unwrap();
                    fixed.next_iter(&mut problem, &mut expected).unwrap();
                    assert_eq!(
                        actual.candidates, expected.candidates,
                        "{mutation:?} {crossover:?}"
                    );
                    assert_eq!(
                        dithered.rng.as_ref().unwrap().get_word_pos(),
                        fixed.rng.as_ref().unwrap().get_word_pos()
                    );
                }
                assert!(scales.windows(2).any(|pair| pair[0] != pair[1]));
            }
        }
    }

    #[test]
    fn repair_reinitializes_non_finite_donor_coordinates() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let donor = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.5];
        let trial =
            donor.map(|value| repair_coordinate(value, -1.0, 1.0, &mut rng));
        assert!(
            trial
                .iter()
                .all(|x| x.is_finite() && (-1.0..=1.0).contains(x))
        );
        assert_eq!(trial[3], 0.5);
    }

    #[test]
    fn default_pop_size_uses_ten_d_with_floor_of_four() {
        // F-explicit so inference picks the f64 monomorphization; the
        // formula is F-free but `default_pop_size` lives on `De<F>`.
        assert_eq!(De::<f64>::default_pop_size(0), 4);
        assert_eq!(De::<f64>::default_pop_size(1), 10);
        assert_eq!(De::<f64>::default_pop_size(5), 50);
        assert_eq!(De::<f64>::default_pop_size(20), 200);
    }

    #[test]
    fn pick_three_distinct_returns_pairwise_distinct_indices_avoiding_target() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for _ in 0..2_000 {
            let [r1, r2, r3, _, _] = pick_distinct(10, 4, 3, &mut rng);
            assert_ne!(r1, 4);
            assert_ne!(r2, 4);
            assert_ne!(r3, 4);
            assert_ne!(r1, r2);
            assert_ne!(r1, r3);
            assert_ne!(r2, r3);
            assert!(r1 < 10 && r2 < 10 && r3 < 10);
        }
    }

    #[test]
    fn rand_1_mutation_computes_x_r1_plus_f_times_diff() {
        // v = [1, 2] + 0.5 * ([4, 5] - [3, 3]) = [1 + 0.5*1, 2 + 0.5*2] = [1.5, 3]
        let population = [1.0, 2.0, 4.0, 5.0, 3.0, 3.0, 0.0, 0.0];
        let mut v = [0.0_f64; 2];
        mutate(
            &mut v,
            DeMutation::Rand1,
            &population,
            3,
            &[0, 1, 2],
            0.5,
            |_, value| value,
        );
        assert!((v[0] - 1.5).abs() < 1e-12, "v[0] = {}", v[0]);
        assert!((v[1] - 3.0).abs() < 1e-12, "v[1] = {}", v[1]);
    }

    #[test]
    fn repair_reinit_per_coord_only_touches_violated_coordinates() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let donor = [0.5, -2.0, 3.0]; // coord 0 in-box, 1 below, 2 above
        let v = donor.map(|value| repair_coordinate(value, 0.0, 1.0, &mut rng));
        assert_eq!(v[0], 0.5, "in-box coord must be untouched");
        assert!(
            (0.0..=1.0).contains(&v[1]),
            "below-bound coord must land in [0, 1], got {}",
            v[1]
        );
        assert!(
            (0.0..=1.0).contains(&v[2]),
            "above-bound coord must land in [0, 1], got {}",
            v[2]
        );
    }

    #[test]
    fn binomial_crossover_with_cr_zero_takes_exactly_one_donor_coordinate() {
        // CR = 0 means only j_rand comes from the donor; the rest stay
        // from the target. Across many seeds, exactly one coordinate
        // differs per call.
        let target = vec![0.0, 0.0, 0.0, 0.0, 0.0];
        let donor = vec![1.0, 1.0, 1.0, 1.0, 1.0];
        for seed in 0..50 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut u = donor.clone();
            binomial_crossover(&target, &mut u, binomial_cutoff(0.0), &mut rng);
            let donor_count = u.iter().filter(|&&x| x == 1.0).count();
            assert_eq!(
                donor_count, 1,
                "with CR = 0, exactly one donor coordinate expected; got u = {:?}",
                u
            );
        }
    }

    #[test]
    fn binomial_crossover_with_cr_one_takes_all_donor_coordinates() {
        // CR = 1 (rng.uniform() < 1.0 is always true) means every
        // coordinate is donor. The j_rand guarantee is vacuous here.
        let target = vec![0.0, 0.0, 0.0];
        let donor = vec![1.0, 1.0, 1.0];
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let mut u = donor.clone();
        binomial_crossover(&target, &mut u, binomial_cutoff(1.0), &mut rng);
        assert_eq!(u, donor);
    }

    #[test]
    fn integer_binomial_comparison_matches_float_draws() {
        for n in [1, 5, 16, 17, 18, 33, 65] {
            let target = vec![0.0; n];
            let donor = vec![1.0; n];
            for cr in [0.0, f64::EPSILON / 4.0, 0.5, 0.9, 1.0] {
                for position in [0, 1, 60, 61, 62, 63, 64] {
                    let mut scalar_rng = ChaCha8Rng::seed_from_u64(42);
                    scalar_rng.set_word_pos(position);
                    let mut integer_rng = scalar_rng.clone();
                    let forced = scalar_rng.random_range(0..n);
                    let expected: Vec<_> = (0..n)
                        .map(|j| {
                            if j == forced || scalar_rng.random::<f64>() < cr {
                                donor[j]
                            } else {
                                target[j]
                            }
                        })
                        .collect();
                    let mut actual = donor.clone();
                    binomial_crossover(
                        &target,
                        &mut actual,
                        binomial_cutoff(cr),
                        &mut integer_rng,
                    );
                    assert_eq!(actual, expected);
                    assert_eq!(
                        integer_rng.get_word_pos(),
                        scalar_rng.get_word_pos()
                    );
                }
            }
        }
    }
}
