<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import DoglegFigure from "#lib/benchmarks/DoglegFigure.vue";
</script>

# Trust-region Newton

`TrustRegion` limits each quadratic-model step to a ball and adjusts the
radius according to how well the model predicts objective reduction. It can
use a full Hessian, Hessian-vector products, or a Gauss–Newton model for
least squares.

[API
reference](https://docs.rs/basin/latest/basin/solver/trust_region/struct.TrustRegion.html)

  | Property    | Requirement                                                    |
  | ----------- | -------------------------------------------------------------- |
  | Objective   | A smooth scalar function or a nonlinear least-squares fit      |
  | Evaluations | `CostFunction`, `Gradient`, and `Hessian` or `HessianProduct` for Newton. `Residual` and `Jacobian` for Gauss–Newton. |
  | Search      | Local, from one starting point                                 |
  | Constraints | Unconstrained; the trust-region ball is an internal step limit |
  | Parameters  | All four dense backends, with `f32` or `f64`                   |

## When to use it

Consider this solver when you can supply useful second-order information. The
matrix-free mode is useful when forming and storing a Hessian is too expensive.
If you only have a gradient, compare [L-BFGS](../../quasi-newton/l-bfgs/).
For a fit expressed as residuals, [least-squares dogleg](#least-squares-dogleg)
limits the Gauss–Newton step using the trust radius.

[Nocedal and Wright (2006)](#ref-nocedal-wright-2006), Chapter 4 and Algorithm
4.1, describe the trust-region framework. Its convergence results require
assumptions on the objective and model quality. A finite run does not certify a
global minimum, and a small gradient alone need not exclude a saddle.

## How it works

Each iteration approximately minimizes `gᵀp + 0.5 pᵀBp` subject to `‖p‖ ≤ Δ`,
where `B` is the curvature of the model.
The ratio of actual to predicted reduction determines whether to accept the
trial and shrink or grow `Δ`. Rejected trials solve the model again at a smaller
radius.

The default Steihaug strategy uses truncated conjugate gradient. It clips a
step that would leave the trust region. When it detects non-positive curvature,
it chooses the boundary point with the lower model value along the search line.
Other strategies trade subproblem cost against model accuracy:

  | Strategy       | Model operations                | Behavior                                                                   |
  | -------------- | ------------------------------- | -------------------------------------------------------------------------- |
  | `Steihaug`     | Hessian-vector products         | Truncated CG; supports matrix-free mode                                    |
  | `CauchyPoint`  | Hessian-vector products         | Minimizes along the negative gradient; supports matrix-free mode           |
  | `Dogleg`       | Matrix products and Cholesky    | Combines Cauchy and Newton steps; falls back to Cauchy for a non-SPD model |
  | `MoreSorensen` | Eigendecomposition and Cholesky | Near-exact secular solve with explicit hard-case handling                  |

[Moré and Sorensen (1983)](#ref-more-sorensen-1983) describe the near-exact
subproblem method. Even a globally solved quadratic subproblem does not make the
outer nonlinear search global.

## Example

This quadratic supplies Hessian-vector products directly. The example uses
matrix-free Steihaug with a gradient tolerance and an iteration budget.

<<< ../../../../../../crates/basin/examples/solver_guides/trust_region_newton.rs

[View `trust_region_newton.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/trust_region_newton.rs)

## Practical considerations

### Match the strategy to the derivative interface

`TrustRegion::new()` uses a full `Hessian` and Steihaug.
`TrustRegion::with_subproblem(Dogleg)` selects another matrix strategy.
`TrustRegion::matrix_free()` requires `HessianProduct` instead;
`matrix_free_with(CauchyPoint)` is also available. Dogleg and Moré–Sorensen
require a matrix and cannot run in matrix-free mode.

`FiniteDiff` can synthesize Hessian-vector products on every backend. With
ndarray, exact-Hessian mode needs a supplied `Array2` Hessian because the
adapter cannot construct one. Numerical derivatives add evaluations and
approximation error; set budgets and tolerances accordingly.

### Least-squares dogleg

`TrustRegion::least_squares_with(Dogleg)` takes a problem implementing
`Residual` and `Jacobian`. It uses the model `0.5 ‖r + Jp‖²` and measures
actual reduction using the residuals at the trial point. Rejected steps reuse
the current model. With `RobustLeastSquares`, the solver uses the safeguarded
model and measures reduction in the robust objective.

Dogleg forms the full Gauss–Newton step by Cholesky on `JᵀJ`. If factorization
fails, for example when the Jacobian is rank deficient, it uses a Cauchy step.
The mode publishes `FirstOrderState` and supports Vec, nalgebra, ndarray, and
faer with both `f32` and `f64`.
[Constructor example](https://docs.rs/basin/latest/basin/solver/trust_region/struct.TrustRegion.html#method.least_squares_with)

### Configure resolution and stopping separately

`with_radius` and `with_max_radius` control the model's step scale; `with_eta`
controls acceptance. Scale parameters so one Euclidean radius is meaningful.
These settings are algorithm controls, not accuracy tolerances.

By default, the solver checks the gradient infinity norm at the starting point
and before each subsequent subproblem. The threshold is `1e-8` in `f64` and
`1e-6` in `f32`. In exact-Hessian mode, `MoreSorensen` examines the model
first so it can find negative curvature even at a zero gradient.

Use `with_absolute_gradient_infinity_tolerance` to set an early infinity-norm
check, or use `with_absolute_gradient_l2_tolerance` or
`with_relative_gradient_tolerance` for a Euclidean gradient check. Any of these
checks can stop at a saddle before the solver examines the model. Pass `None`
to disable the early gradient check. Steihaug's forcing parameters control
how accurately it solves the subproblem.

Observed step and cost-change checks are opt-in. If a finite model predicts no
decrease, an exactly zero gradient reports convergence and a nonzero gradient
reports `NumericalNoProgress`. Set iteration and evaluation budgets on the executor.

### Budget Hessian-vector products

Exact mode reuses the Hessian across radius retries at one point. Matrix-free
mode repeats CG products when it retries with a smaller radius. Steihaug uses
the CG residual to compute the predicted model reduction. Count and limit
`EvaluationKind::HessianProduct` separately when those calls dominate the cost.

## Benchmarks

### Steihaug against argmin

Basin and argmin 0.11.0 solve the same Rosenbrock problem with analytic
gradients and exact Hessians in `f64` using nalgebra 0.34.2. The
two-variable run starts at `[-1.2, 1]`, and the 32-variable run starts at
zero. Both executors use an objective target of $10^{-10}$ and a limit of
1,000 outer iterations. The verifier recomputes the objective at the returned
point and checks that every coordinate is within $10^{-4}$ of 1.

Both start with radius 1, cap it at 100, accept a reduction ratio above
0.125, and cap conjugate gradient at the problem dimension. Basin retries
rejected steps within an outer iteration and forms the Hessian when the next
step needs it. Argmin starts a new outer iteration after each trial and
evaluates the Hessian at every accepted point, including the final one. The
runs use the common objective stop with Basin's early gradient stop disabled.
[Argmin's trust-region driver](https://argmin-rs.github.io/argmin/src/argmin/solver/trustregion/trustregion_method.rs.html)

Argmin uses a fixed relative inner residual tolerance of $10^{-9}$. Basin's
default is $\min(0.5, \sqrt{\lVert g\rVert_2})$, where $g$ is the gradient at
the start of the subproblem. The fixed-CG run passes
`Steihaug::new().with_forcing_parameters(1e-9, 0.0)` to
`TrustRegion::with_subproblem` to match argmin's relative tolerance.
[Argmin's Steihaug source](https://argmin-rs.github.io/argmin/src/argmin/solver/trustregion/steihaug.rs.html)

| Variables | Solver | Objective calls | Gradient calls | Hessian calls | Final objective | Median time (25th–75th percentile) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Basin | 29 | 26 | 25 | 6.34e-12 | 3.75 µs (3.74–3.78 µs) |
| 2 | Basin (fixed CG) | 25 | 22 | 21 | 6.57e-14 | 3.49 µs (3.48–3.50 µs) |
| 2 | argmin | 25 | 22 | 22 | 6.57e-14 | 14.44 µs (14.40–14.47 µs) |
| 32 | Basin | 158 | 137 | 136 | 1.31e-11 | 209.30 µs (208.98–209.71 µs) |
| 32 | Basin (fixed CG) | 103 | 85 | 84 | 1.05e-13 | 271.60 µs (271.14–272.14 µs) |
| 32 | argmin | 104 | 87 | 87 | 1.80e-11 | 455.84 µs (455.17–456.19 µs) |

All runs reach the objective target and pass the parameter check. Matching
the inner tolerance closes the callback gap on these starts. A tighter solve
can spend more Hessian-vector products per model while reducing the number
of objectives, gradients, and Hessians the solver evaluates.

Each Basin configuration runs in a separate comparison against argmin, using
25 paired batches of 128 fresh solves per solver in alternating order after
warm-up. The table shows argmin timing from the run with Basin's default. Timing
includes executor setup, callbacks, and teardown. Verification runs separately.
The benchmark uses Rust 1.89.0 and the workspace release profile on one logical
CPU of an AMD Ryzen 7 8700G.

From the repository root in the development shell, choose an available CPU in
place of `7` for the timed run.

```sh
cargo build --locked --release -p competitor-bench --bin verify_steihaug
target/release/verify_steihaug --verify-only
taskset -c 7 target/release/verify_steihaug
taskset -c 7 target/release/verify_steihaug --matched-cg
```

### Dogleg against argmin

Basin and argmin 0.11.0 solve Rosenbrock with analytic gradients and exact
Hessians in `f64` using nalgebra 0.34.2. The two-variable run starts at
`[-1.2, 1]`, and the 32-variable run starts at zero. Both start with radius 1,
cap it at 100, and accept a reduction ratio above 0.125. The executors use
an objective target of $10^{-10}$ and a limit of 1,000 outer iterations.
Basin's early gradient stop is disabled.

Basin solves the Newton system by Cholesky and falls back to a Cauchy step if
factorization fails. Argmin computes the Newton step with an explicit Hessian
inverse. Basin retries rejected trials within an outer iteration and forms the
Hessian when the next step needs it. Argmin starts a new outer iteration after
each trial and evaluates the Hessian at every accepted point.
[Argmin's dogleg source](https://argmin-rs.github.io/argmin/src/argmin/solver/trustregion/dogleg.rs.html)
and [trust-region driver](https://argmin-rs.github.io/argmin/src/argmin/solver/trustregion/trustregion_method.rs.html)

| Variables | Solver | Objective calls | Gradient calls | Hessian calls | Final objective | Median time (25th–75th percentile) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Basin | 25 | 22 | 21 | 6.57e-14 | 2.97 µs (2.94–2.99 µs) |
| 2 | argmin | 25 | 22 | 22 | 8.07e-16 | 10.80 µs (10.77–10.82 µs) |
| 32 | Basin | 78 | 65 | 64 | 3.94e-11 | 222.19 µs (221.92–223.03 µs) |
| 32 | argmin | 82 | 63 | 63 | 1.47e-12 | 1243.65 µs (1243.07–1244.69 µs) |

All four runs reach the target and return parameters within $10^{-4}$ of 1
in every coordinate. The verifier checks the objective at each returned point
outside the timed runs. Timing includes executor setup, callbacks, and teardown.
After warm-up, the benchmark runs 25 paired batches of 128 fresh solves per
solver in alternating order. It uses Rust 1.89.0 and the workspace release
profile on one logical CPU of an AMD Ryzen 7 8700G.

From the repository root in the development shell, choose an available CPU in
place of `7` for the timed run.

```sh
cargo build --locked --release -p competitor-bench --bin verify_dogleg_argmin
target/release/verify_dogleg_argmin --verify-only
taskset -c 7 target/release/verify_dogleg_argmin
```

### Powell dogleg

The Powell dogleg comparison uses the first published start for BoxBOD, one of
the 27 NIST Statistical Reference Datasets for nonlinear regression. All three
configurations use the same residuals and analytic Jacobian, with `f64` and
nalgebra 0.34.

Basin's dogleg uses the Gauss–Newton least-squares model, with Cholesky on
$J^\top J$ and a Cauchy step if the solve fails. The
[`dogleg` 0.1.1 crate](https://docs.rs/dogleg/0.1.1/dogleg/) uses an SVD of
the Jacobian. The unscaled configuration shares Basin's Euclidean trust region
and initial radius of 1. The default configuration uses the crate's own
scaling and initial radius. Each implementation applies its own acceptance
and stopping rules.

<DoglegFigure />

[Benchmark methodology and reproduction](https://github.com/jolars/basin/blob/main/web/README.md#competitors)

## Implementation

The solver publishes matching parameters, cost, and gradient through
`FirstOrderState`. It owns the trust radius and rejection history. Fresh
initialization restores the configured radius and reevaluates the start; exact
solver-and-state checkpoints retain the current history. Use
`Executor::run_with_solver` and `radius()` to inspect the retained radius.

Supported parameter types are `Vec<F>`, `nalgebra::DVector<F>`,
`ndarray::Array1<F>`, and `faer::Col<F>`, with `F = f32` or `f64`. All four
dense backends provide the operations for every shipped matrix strategy.
Matrix-free mode binds no matrix type. Pure-Rust configurations work on WASM
without a BLAS/LAPACK provider; optional LAPACK acceleration has separate
platform requirements.

<References :entries='["nocedal-wright-2006", "more-sorensen-1983"]' />
