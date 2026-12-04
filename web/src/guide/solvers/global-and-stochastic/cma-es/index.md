<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
    import { COMPETITOR_BENCHMARKS as data } from "#lib/data/competitors.ts";

    const cmaesNalgebraVersion = data.versions["nalgebra-cmaes"];
</script>

# CMA-ES

The covariance matrix adaptation evolution strategy, CMA-ES, learns a
Gaussian search distribution from objective rankings. It adapts the
distribution's center, overall scale, and shape, including correlations
between parameters. Basin implements active CMA-ES, which also uses poorly
ranked samples to reduce exploration in unsuccessful directions.

[API
reference](https://docs.rs/basin/latest/basin/solver/cma_es/struct.CmaEs.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function of continuous parameters |
| Evaluations | `CostFunction` |
| Search | Stochastic population search from an initial mean |
| Constraints | Unconstrained; declarations are ignored |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Consider CMA-ES when derivatives are unavailable and interactions between
parameters make independent coordinate steps ineffective. Learning a full
covariance can help on elongated valleys and problems whose useful search
directions do not align with the coordinate axes. [Hansen
(2016)](#ref-hansen-2016) derives the method and its default parameters.

CMA-ES spends multiple evaluations on each generation and stores a dense
covariance matrix. It suits small to moderate dimensions when those costs
are acceptable. If gradients are reliable, compare a local method such as
[L-BFGS](../../quasi-newton/l-bfgs/). For a population method without covariance
factorization, compare [differential evolution](../de/).

A single run can concentrate on one local optimum. A learned distribution
and a low objective value do not certify global optimality. Compare runs
with different seeds and starting means when finding different basins
matters. Use [bounded CMA-ES](../bounded-cma-es/) when the objective must
only receive points inside a box.

## How it works

The search distribution is `N(m, sigma² C)`, with mean `m`, scalar scale
`sigma`, and covariance shape `C`. Initialization uses `C = I`, or
`C = diag(stds²)` when configured with `with_stds`. The default population
size is `lambda = 4 + floor(3 ln n)` for `n` parameters.

Initialization draws and evaluates a population and evaluates its mean.
Each subsequent generation ranks the previous samples by increasing
objective value and moves the mean toward a weighted combination of the
best half. Two smoothed histories of the mean's motion, called evolution
paths, guide the scale and covariance updates. Persistent movement can
increase the scale, while short, inconsistent movement can decrease it.

The covariance update combines the selected samples and a history of
successful directions. Negative weights from poorly ranked samples make
the update active. Basin refreshes the symmetric eigendecomposition every
generation, then draws the next population from the updated distribution.

The current result reports the distribution mean and its evaluated cost.
The historical best considers both the sampled members and the mean, so
The selected point from `selected_record()` can differ from `param()`. Neither sequence of mean costs
nor the best member of each new generation must improve monotonically.

## Example

The sphere objective has its unique minimum at the origin. This example
starts with five coordinates equal to `1`, uses a fixed seed, and stops on
a small search distribution or the generation budget. The mean and the
best evaluated point both approach the minimum.

<<< ../../../../../../crates/basin/examples/solver_guides/cma_es.rs

[View `cma_es.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/cma_es.rs)

## Practical considerations

### Choose the initial scale and coordinate units

`CmaEs::new(seed, sigma)` requires a finite, strictly positive `sigma`.
It sets the initial standard deviation in every coordinate when the
covariance is isotropic. Match it to the size of the region you want to
explore around the initial mean.

Use `with_stds` when parameters have different natural scales. Each
coordinate initially has standard deviation `sigma * stds[i]`; these
values are relative factors, not replacements for `sigma`. The vector
must match the mean's dimension and contain finite, strictly positive
entries. Adaptation can learn correlations later, but useful initial
scaling can save many evaluations.

### Count generations and evaluations separately

`with_lambda` overrides the population size and requires at least four
members. A larger population spends more evaluations per update and can
improve exploration, so compare settings at a fixed evaluation budget.
`default_lambda(n)` exposes the default formula.

Initialization uses `lambda + 1` objective evaluations, and every completed
generation uses another `lambda + 1`. The extra evaluation measures the
mean, even when a sampled member has a lower cost. Executor budgets are
checked at iteration boundaries and can therefore be exceeded by work
inside a generation. Set a generation limit as well as any evaluation
limit needed for your application.

### Interpret distribution convergence carefully

There is no default convergence test. Configure
`with_absolute_distribution_size_tolerance` for TolX, which compares the
largest principal-axis standard deviation, `sigma * max(d[i])`, with the
tolerance. Here `d[i]` is the square root of a covariance eigenvalue.
`None` disables the check; zero requests exact collapse. A positive
threshold uses a strict inequality and reports `CmaEsTolerance`.

The tutorial suggests `1e-12 * initial_sigma` for isotropic starts; account
for the largest initial axis scale when using `with_stds`, and choose a
threshold appropriate for the scalar precision and parameter units. This
test describes the search distribution, not a gradient or an error bound.
Basin does not implement the tutorial's other CMA stopping heuristics,
including covariance-condition and fitness-stagnation tests.

### Keep the objective defined where sampling can reach

Gaussian sampling has unbounded support. Plain CMA-ES ignores constraint
declarations and does not repair points. Select bounded CMA-ES for box
bounds, or apply an explicit problem transformation suited to other
constraints. Sorting places NaN costs last, but that ordering does not
make an objective with mostly invalid samples a useful search problem.
A covariance eigendecomposition failure reports numerical failure.

## Benchmarks

Basin is compared with [cmaes](https://docs.rs/cmaes/0.2.2/cmaes/)
{{ data.versions.cmaes }} on two unconstrained problems with 40 variables. Both
use active covariance adaptation; the reference explicitly selects
`Weights::Negative`. Both start with mean $(3,\ldots,3)$, identity covariance,
step size $\sigma_0 = 2$, and a population of 16. Runs use a fixed seed of 0,
without restarts or local search. Matching seed numbers do not produce the same
random samples across libraries.

The rotated ellipsoid is a nonseparable quadratic with condition number $10^6$:

$$
f(\mathbf{x}) = \sum_{i=0}^{39} 10^{6i/39}(Q\mathbf{x})_i^2,
$$

where $Q$ is the orthonormal discrete cosine transform, with
$Q_{0j} = 1/\sqrt{40}$ and
$Q_{ij} = \sqrt{2/40}\cos(\pi i(j+1/2)/40)$ for $i > 0$. Its global minimum
is zero at the origin. The dense rotation prevents the solvers from exploiting
coordinate separability.

<CompetitorFigure solver="cmaes" problem="rotated_ellipsoid" />

[Ackley](https://docs.rs/basin/latest/basin/problems/ackley/struct.Ackley.html)
has a broad outer funnel and many local minima. We use Basin's standard formula
with $a = 20$, $b = 0.2$, and
$c = 2\pi$, whose global minimum is also zero at the origin. These runs impose
no box bounds.

<CompetitorFigure solver="cmaes" problem="ackley" />

Both drivers seek a best evaluated objective of at most $10^{-8}$, with safety
caps of 100,000 objective calls and 10,000 sampled generations. Budgets are
checked at generation boundaries, so a run can exceed its evaluation cap by
less than one generation. The reference's optional objective-change and
distribution-size tolerances are zeroed, and its stagnation window lies beyond
the generation cap. Its intrinsic numerical safeguards remain enabled, and
their termination reasons remain visible. Basin's optional distribution-size
check is disabled. Independent checks recompute the best returned point's
objective outside the timer; a budget or safeguard stop alone does not count
as success.

Basin uses nalgebra {{ data.versions.nalgebra }}, while `cmaes` uses nalgebra
{{ cmaesNalgebraVersion }}. Basin evaluates the mean as well as the 16
population members, charging 17 objective calls per sampled generation; the
reference evaluates only the 16 members. Basin uses
`with_eigen_update_period(3)` to refresh its eigendecomposition every three
generations, matching the reference's cadence for this workload. Basin's solver
default remains every generation. Periodic refresh changes seeded trajectories
and can affect convergence.

Each run warms up once and uses {{ data.repetitions }} timing repetitions of the
same numerical path. A single seed does not measure stochastic reliability.

[Benchmark methodology and reproduction](https://github.com/jolars/basin/blob/main/web/README.md#competitors)

[Backend benchmark](../../../benchmarks/backends/#cma-es)

## Implementation

`PopulationProgress` owns evaluated members, their costs, the evaluated
mean, and the incumbent. `Executor::from_start` creates it from an initial
mean; the explicit equivalent is `PopulationProgress::from_point(mean)`.
The population is sorted by objective cost. The solver owns the mean,
covariance, eigenpairs, evolution paths, scale, constants, and seeded
`ChaCha8Rng`.

Retain the solver with `Executor::run_with_solver` to inspect `mean()`,
`sigma()`, or the borrowed `distribution()` diagnostics. Reading those
views performs no evaluations. Dense covariance storage costs `O(n²)`,
population storage costs `O(lambda * n)`, and refreshing its decomposition
adds cubic dense matrix work per generation.

Fresh initialization restores the original seed and configured scale and
covariance, then evaluates a new population around the supplied point.
An exact solver-and-state checkpoint retains the live distribution, RNG,
population, and counts and skips initialization. A state-only snapshot
starts a new distribution. Repeated runs with the same seed and backend
reproduce a deterministic objective's trajectory; different backends can
round eigendecompositions differently.

Supported pairs are `Vec<F>`/`DenseMatrix<F>`,
`nalgebra::DVector<F>`/`DMatrix<F>`, `ndarray::Array1<F>`/`Array2<F>`, and
`faer::Col<F>`/`Mat<F>`, with `F = f32` or `f64`. Specify the matrix type on
the solver. All four dense paths provide the required symmetric
eigendecomposition in pure Rust, without a BLAS/LAPACK provider.

<References :entries='["hansen-2016"]' />
