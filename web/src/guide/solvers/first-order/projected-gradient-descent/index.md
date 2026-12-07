<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Projected gradient descent

Projected gradient descent is a local optimizer for smooth functions with box
bounds. It takes a step along the negative gradient, then clamps each parameter
to its permitted interval. This gives a simple way to keep iterates feasible
without storing a Hessian approximation.

[API
reference](https://docs.rs/basin/latest/basin/solver/projected_gradient_descent/struct.ProjectedGradientDescent.html)

  | Property    | Requirement                                             |
  | ----------- | ------------------------------------------------------- |
  | Objective   | A smooth scalar function                                |
  | Evaluations | `CostFunction` and `Gradient`                           |
  | Search      | Local, from one starting point                          |
  | Constraints | A box-only `ConstraintSet<BoxBounds<V>>` on the problem |
  | Parameters  | All four dense backends, with `f32` or `f64`            |

## When to use it

Consider projected gradient descent when each parameter has an independent lower
or upper bound and you want a method with little working storage. It is also a
useful baseline for comparing more elaborate bound-constrained solvers. Gradient
projection methods are discussed in [Nocedal and Wright
(2006)](#ref-nocedal-wright-2006).

For a smooth problem where curvature information could reduce the number of
iterations, compare [L-BFGS-B](../../quasi-newton/l-bfgs-b/). For an unconstrained problem, use
[gradient descent](../gradient-descent/) or
[L-BFGS](../../quasi-newton/l-bfgs/). Linear and nonlinear constraints need a
method that supports those blocks, such as
[SLSQP](../../general-constrained/slsqp/).

The method follows local descent directions. Different starting points can lead
to different constrained minima, and a poorly scaled objective can make progress
slow even though every published iterate satisfies the box bounds.

## How it works

Basin first projects the starting point into the box, then evaluates the
objective and gradient there. At each iteration it chooses a step length, moves
along the negative gradient, and projects the result back into the box.
Projection clamps each coordinate to its lower and upper bounds. Equal bounds
pin a coordinate at a fixed value.

At a constrained minimum, the negative gradient can point out of the box. The
relevant stationarity test measures the infinity norm of
`x - projection(x - gradient)`. This residual vanishes when a unit gradient step
followed by projection returns to the same point. It accounts for active bounds,
so it can vanish even when the raw gradient is nonzero.

`ProjectedGradientDescent::new(alpha)` uses a fixed step length. To adapt the
step length, use `ProjectedGradientDescent::with_line_search(ProjectedArmijo::new())`.
Projected Armijo starts at a unit step and reduces it until the projected
trial provides sufficient decrease. The test uses the trial's displacement
after projection.

## Example

This quadratic has its unconstrained minimum at `[1.0, -2.0]`. The box moves the
constrained minimum to `[0.5, -1.0]`, where the raw gradient is nonzero. The
example declares bounds on the problem, uses a fixed step, and stops on the
projected-gradient residual.

<<< ../../../../../../crates/basin/examples/solver_guides/projected_gradient_descent.rs

[View `projected_gradient_descent.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/projected_gradient_descent.rs)

The starting point lies outside the box. Initialization projects it to
`[-1.0, 1.0]` before the first objective or gradient evaluation.

## Practical considerations

### Choose a step for your objective's scale

A small fixed step can make progress slow, while an overly large one can cause
oscillation or repeated jumps between bounds. Rescale parameters and check
objective values as you tune the step. The value `0.1` is appropriate for the
example's curvature; it is not a general default.

### Use a projected stationarity test

Basin stops when the infinity norm of `x - projection(x - gradient)` is at most
`1e-8` for `f64` or `1e-6` for `f32`. The check starts at the projected seed.
Use `with_absolute_projected_gradient_tolerance` to change the cutoff, pass
`None` to disable it, or use zero to test exact stationarity. Optional step and
cost-change checks can also stop a run.

### Keep budgets on the executor

Set iteration and evaluation limits there, then inspect the termination report.
Reaching a budget and satisfying a convergence test give different reasons for
stopping.

### Choose how to evaluate Armijo trials

Projected Armijo evaluates each point inside the box and skips repeated
projected trials. By default, rejected trials request only a cost. Select
`ProjectedArmijo::with_fused_evaluations` when a combined callback can share
work between the cost and gradient. The accepted trial's values are reused.
If the search exhausts its trials, the solver retains its last accepted
iterate and reports a numerical failure.

## Benchmarks

Basin and Optimization Engine 0.12.0 take the same fixed-step projected
gradient update on a box. Both start at zero and take 640 steps of size $1/32$
in serial `f64` arithmetic. The reference uses the `FBSOptimizer` with a
rectangle projection. [Optimization Engine's forward-backward splitting API](https://docs.rs/optimization_engine/latest/optimization_engine/core/fbs/index.html)

The objective is $\frac12\sum_{i=0}^{1023} w_i(x_i-c_i)^2$ over $[-1,1]^{1024}$.
The weights cycle through 1 to 16, and the centers cycle through $-2$, $1/4$,
and $2$. Clamping each center to its bounds gives the exact minimizer. The
harness checks that the iterates match and stay feasible. Both finish with an
objective gap of $1.47\times10^{-18}$ and a unit-step projected gradient
infinity norm of $3.74\times10^{-10}$, within the common $10^{-8}$ accuracy
targets. Both runs stop at the step budget. `FBSOptimizer` reports 639
iterations because it takes its first step before incrementing its counter.

Basin evaluates the objective and gradient at the start and at every published
iterate. Optimization Engine evaluates the gradient before each update and
the objective at the final point. The timings include each solver's native
evaluation work, setup, and teardown. Trajectory recording and final accuracy
checks run outside the timer.

| Solver | Objective calls | Gradient calls | Median time | Range |
| --- | ---: | ---: | ---: | ---: |
| Basin | 641 | 641 | 0.97 ms | 0.96–0.98 ms |
| Optimization Engine | 1 | 640 | 1.35 ms | 1.34–1.38 ms |

Timings use 21 runs per solver in alternating order after a diagnostic run,
with Rust 1.89.0 and the workspace release profile on one logical CPU of an
AMD Ryzen 7 8700G.

From the repository root in the development shell, build the verifier and
choose an available CPU in place of `4`.

```sh
cargo build --locked --release -p competitor-bench \
  --features optimization-engine-reference --bin verify_projected_gradient
taskset -c 4 target/release/verify_projected_gradient
```

## Implementation

Bounds belong to the problem through `Constraints`, using a box-only
`ConstraintSet<BoxBounds<V>>`. The solver requires this declaration and rejects
unsupported constraint blocks. It validates the bounds and projects the seed
before publishing the first evaluated point through `FirstOrderState`.

Each accepted iteration publishes the projected point with its matching
objective and gradient. The solver stores the step strategy; it does not keep
curvature history or momentum. Exact checkpoints retain the configured
step strategy with the solver.

Supported parameter types are `Vec<F>`, `nalgebra::DVector<F>`,
`ndarray::Array1<F>`, and `faer::Col<F>`, with `F = f32` or `f64`. The method
uses vector operations and coordinate-wise clamping without matrix
factorizations or a BLAS/LAPACK provider. Projected Armijo also supports
strided ndarray vectors. See the API's
[Backends
section](https://docs.rs/basin/latest/basin/solver/projected_gradient_descent/struct.ProjectedGradientDescent.html#backends)
for the requirements.

<References :entries='["nocedal-wright-2006"]' />
