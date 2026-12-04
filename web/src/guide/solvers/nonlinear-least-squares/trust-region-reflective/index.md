<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import trf from "#lib/data/trf-competitor-benchmarks.json";
</script>

# Trust-region reflective

Trust-region reflective (TRF) minimizes nonlinear least-squares objectives with
box bounds. It combines distance-to-bound scaling, an explicit trust radius,
reflected trial steps, and a rank-aware dense SVD solve.

[API
reference](https://docs.rs/basin/latest/basin/solver/trust_region_reflective/struct.TrustRegionReflective.html)

  | Property    | Requirement                                                  |
  | ----------- | ------------------------------------------------------------ |
  | Objective   | A smooth sum of squared residuals, or an adapted robust loss |
  | Evaluations | `Residual` and `Jacobian`                                    |
  | Search      | Local, from one starting point                               |
  | Constraints | Box bounds only                                              |
  | Parameters  | All four dense backends, with `f32` or `f64`                 |

## When to use it

Consider TRF for small and medium dense bounded fits, especially when the
Jacobian may be rank deficient or some parameters must be fixed. For sparse
Jacobians, compare [bounded LM](../bounded-levenberg-marquardt/).

The scaling follows [Branch, Coleman, and Li
(1999)](#ref-branch-coleman-li-1999), with trust-region parameter selection
related to [Moré (1978)](#ref-more-1978). Candidate selection and radius updates
follow SciPy's dense TRF variant. This is a local method; bound-aware steps do
not ensure a global minimum.

## How it works

The solver scales free coordinates by their distance to the relevant bound and
adds a nonnegative curvature correction to the linear residual model. It uses
a thin SVD to omit singular directions below the rank cutoff. The portable
path can use Cholesky for a well-conditioned step inside the radius when
there are up to four free parameters in `f64`. It can also use QR to reduce
tall models before computing the SVD. The solver takes the minimum-norm
Gauss–Newton step when it fits inside the radius. Otherwise, a safeguarded
secular solve limits its length.

When a proposed step meets a bound, the solver compares a truncated step, a
first-boundary reflection, and a scaled-gradient step. It accepts finite
objective decreases and updates the radius using actual versus predicted
reduction. Rejected trials reuse the factorization. Finite equal bounds fix
coordinates, which are eliminated internally.

## Example

The unconstrained residual minimum is `[3.0, 2.0]`, outside the declared box.
The bounded solution is `[2.0, 2.0]` and has cost `0.5`.

<<< ../../../../../../crates/basin/examples/solver_guides/trust_region_reflective.rs

[View `trust_region_reflective.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/trust_region_reflective.rs)

## Practical considerations

### Declare the complete box

Attach a box-only constraint declaration to the residual problem. Finite starts
are projected strictly inside free intervals. Equal finite bounds fix a
parameter; an all-fixed problem evaluates residuals once and finishes without a
Jacobian. Signed infinite bounds are supported. Bounds and residual dimensions
must remain fixed during a solve.

Use `BoundedFiniteDiff` when numerical Jacobians must respect bounds. Invalid
shapes, reversed or NaN bounds, non-finite starts, and invalid settings panic. A
free interval without a representable interior fails before any callback.

### Interpret rank and stopping settings

`with_rank_tolerance` controls which singular directions the dense solve
retains. Storage is `O(mn + n²)` for `m` residuals and `n` parameters; there is
no sparse or large-scale subspace path.

`with_absolute_scaled_gradient_tolerance` tests `max |v ⊙ Jᵀr|` over free
coordinates, with a default of `1e-8` for `f64` and `1e-6` for `f32`. The bound-scaled
metric remains
sensitive to units. Optional observed cost and step checks combine with OR and
inspect accepted iterates. Small changes alone do not certify stationarity.

Non-finite trial residuals cause rejection and radius contraction. Numerical
breakdowns or exhausted retries produce `SolverFailed`; an unchanged trial after
finite equal-cost rejection can produce `NumericalNoProgress`. Inspect the
report, feasibility, and fit quality, and keep budgets on the executor.

## Benchmarks

Basin is built from the source checkout at package version
{{ trf.versions.basin }} and uses its dense `Vec<f64>` backend.
[`rmpfit`](https://docs.rs/rmpfit/2.0.3/rmpfit/) {{ trf.versions.rmpfit }}
uses bounded Levenberg–Marquardt. Both solve the same problems in Rust with
analytic Jacobians and identical starting points and bounds.

- **Bounded exponential fit.** Fit $a\exp(-bt)+c$ to 80 exact observations.
  The solution lies inside the box at $(3, 0.65, 0.25)$, with residual sum
  of squares (RSS) of zero.
- **Active-bound fit.** Minimize the sum of squares of $a^2-4$, $b-a$, and
  $c-3$ with $0.25 \le a \le 1$. The minimum is at $(1,1,3)$, with RSS of 9.

TRF checks a bound-scaled gradient and relative changes in cost and
parameters. `rmpfit` checks orthogonality, relative reduction, and the scaled
step bound. The thresholds are all $10^{-10}$. Each solve has a budget of
20,000 residual evaluations and a 2,000-iteration cap. The residual counts
include evaluations inside `rmpfit`’s Jacobian callback.

<table>
    <thead>
        <tr>
            <th scope="col">Fit</th>
            <th scope="col">Solver</th>
            <th scope="col">Solve time (µs)</th>
            <th scope="col">Residual calls</th>
            <th scope="col">Jacobian calls</th>
            <th scope="col">RSS</th>
            <th scope="col">Accuracy target</th>
        </tr>
    </thead>
    <tbody>
        <template v-for="comparison in trf.comparisons" :key="comparison.name">
            <tr v-for="result in comparison.results" :key="result.solver">
                <td>{{ comparison.name }}</td>
                <th scope="row">{{ result.solver }}</th>
                <td v-if="result.timing">
                    {{ result.timing.median_us.toFixed(2) }}
                    ({{ result.timing.p25_us.toFixed(2) }}–{{ result.timing.p75_us.toFixed(2) }})
                </td>
                <td v-else>Unavailable</td>
                <td>{{ result.calls.residual_calls }}</td>
                <td>{{ result.calls.jacobian_calls }}</td>
                <td>{{ result.quality?.rss.toPrecision(3) ?? "Unavailable" }}</td>
                <td>{{ result.meets_target ? "Met" : "Missed" }}</td>
            </tr>
        </template>
    </tbody>
</table>

The time is the median per solve, with the middle 50% of samples in
parentheses. Measurements use {{ trf.samples }} paired batches on one thread
on the {{ trf.environment.cpu ?? trf.environment.arch }}. Timing includes
solver initialization and callbacks.

A fit meets the accuracy target when the independently checked parameter
error is at most $10^{-6}$, absolute RSS error is at most $10^{-8}$, bound
violation is at most $10^{-12}$, and the projected gradient infinity norm is
at most $10^{-6}$.

<details>
    <summary>Solver stop reasons</summary>
    <ul>
        <template v-for="comparison in trf.comparisons" :key="comparison.name">
            <li v-for="result in comparison.results" :key="result.solver">
                {{ comparison.name }}, {{ result.solver }} finished with <code>{{ result.stop }}</code>.
            </li>
        </template>
    </ul>
</details>

[Reproduce the TRF benchmark](https://github.com/jolars/basin/blob/main/web/README.md#trust-region-reflective)

[Backend benchmark](../../../benchmarks/backends/#trust-region-reflective)

## Implementation

Trust-region reflective publishes matching parameters and cost through
`PointState`. It computes the gradient internally; the state does not expose it
through `GradientState`. Residuals, Jacobians, and model caches belong to the
solver. Fresh runs reset them, while exact solver-and-state checkpoints retain
them.

For ordinary residuals, the reported cost is `0.5 * sum(r[i]^2)`. The solver
requires `Residual` and `Jacobian`, without a `CostFunction` implementation.
Wrapping the problem in
[`RobustLeastSquares`](https://docs.rs/basin/latest/basin/core/least_squares/struct.RobustLeastSquares.html)
selects a robust loss and residual scale. The adapter supplies a safeguarded
model, while costs and convergence use the robust objective and its gradient.
Custom Jacobians additionally need `ScaleRowsInPlace` for robust losses.

Supported dense pairs are `Vec<F>`/`DenseMatrix<F>`,
`nalgebra::DVector<F>`/`DMatrix<F>`, `ndarray::Array1<F>`/`Array2<F>`, and
`faer::Col<F>`/`Mat<F>`, with `F = f32` or `f64`. The default `Vec` path needs
no BLAS/LAPACK provider.

Native arrays use `[F; N]` parameters and `[F; M]` residuals with an analytic
`[[F; N]; M]` Jacobian or one built by `FiniteDiff::with_array_jacobian::<M>()`.
Both `f32` and `f64` work without optional backend features.

The solver uses a backend's thin SVD where available and a portable
factorization otherwise. With `ndarray-blas` or the matching versioned BLAS
feature, it tries LAPACK SVD when the augmented model has at least 16 free
coordinates, or at least eight free coordinates and six rows per column.
This path needs a linked LP64 BLAS/LAPACK provider.

Sparse Jacobians are unsupported. Use
`Executor::run_with_solver` to retain the solver and inspect native convergence
diagnostics, including whether an all-fixed problem caused termination.

Reference comparisons use [SciPy 1.16.2's dense
TRF](https://github.com/scipy/scipy/blob/v1.16.2/scipy/optimize/_lsq/trf.py).
Fixed-coordinate elimination and minimum-norm interior steps under rank
deficiency are Basin extensions; trajectories need not agree.

<References :entries='["branch-coleman-li-1999", "more-1978"]' />
