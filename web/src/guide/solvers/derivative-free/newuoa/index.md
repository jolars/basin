<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
    import { COMPETITOR_BENCHMARKS as data } from "#lib/data/competitors.ts";
</script>

# NEWUOA

NEWUOA is a local optimizer for smooth functions whose derivatives are
unavailable. It builds a quadratic model from objective values at a set of
nearby points, then searches within a trust region. You supply the function and
a starting point; the solver maintains the interpolation points and the model.

[API
reference](https://docs.rs/basin/latest/basin/solver/newuoa/struct.Newuoa.html)

  | Property    | Requirement                                  |
  | ----------- | -------------------------------------------- |
  | Objective   | A smooth scalar function                     |
  | Evaluations | `CostFunction`                               |
  | Search      | Local, from one starting point               |
  | Constraints | Unconstrained                                |
  | Parameters  | All four dense backends, with `f32` or `f64` |

## When to use it

Consider NEWUOA when function evaluations are expensive enough to justify
maintaining a quadratic model, and an analytic gradient is unavailable.
[Powell (2006)](#ref-powell-newuoa-2006) describes the method and recommends
using `2n + 1` interpolation points for `n` parameters, reducing the initial
sampling compared with a fully determined quadratic.

Use [BOBYQA](../bobyqa/) when the variables have box bounds, or
[LINCOA](../lincoa/) for linear inequalities. NEWUOA ignores constraint
declarations. If a reliable gradient is available, compare
[BFGS](../../quasi-newton/bfgs/) or
[L-BFGS](../../quasi-newton/l-bfgs/). For nonsmooth functions, compare
[MADS](../mads/).

## How it works

The quadratic model interpolates the stored objective values. With fewer
points than a full quadratic needs, the remaining freedom is resolved by
minimizing the Frobenius norm of the change to its Hessian. A trust-region
subproblem proposes a step, and the agreement between predicted and actual
improvement controls the next trust-region radius. These are the central
ideas in [Powell (2006)](#ref-powell-newuoa-2006).

Basin also takes geometry steps to improve the arrangement of interpolation
points. Such evaluations can improve the model without improving the current
objective. One solver iteration can include both a trial step and a geometry
step, so iterations and function evaluations are different budgets.

The solver maintains a resolution `rho` separately from the trust-region
radius. It reduces this resolution in stages and finishes after completing
the stage at the configured final radius.

## Example

This quadratic has its minimum at `[1.0, -2.0]`. The example supplies only
objective values, chooses the initial and final resolutions, and places an
evaluation budget on the executor.

<<< ../../../../../../crates/basin/examples/solver_guides/newuoa.rs

[View `newuoa.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/newuoa.rs)

## Practical considerations

### Choose radii in parameter units

`with_initial_radius` sets the initial resolution and trust-region radius;
its default is `1.0`. Choose a useful initial displacement for your variables,
and rescale variables with very different units. `with_final_radius` defaults
to `1e-6` and must satisfy `initial_radius > final_radius > 0`. Finishing the
final stage records a convergence condition; it does not certify a global
minimum or a particular parameter error.

`with_absolute_radius_tolerance` provides an optional early stopping test on
the current `rho`. It is disabled by default, and it does not change the
radius schedule. Keep evaluation budgets on the executor and inspect the
termination report to distinguish completion from an exhausted budget.

### Account for interpolation work

`with_npt` chooses the interpolation-set size. Basin currently implements
`2n + 1 <= npt <= (n + 1)(n + 2) / 2`, with `2n + 1` as the default. The
smaller partial-model sizes allowed by the original algorithm are not yet
implemented. Initialization evaluates all `npt` points. Larger sets therefore
require more initial evaluations and more model storage and work.

### Match the resolution to the objective

Interpolation models assume that nearby function values contain useful local
information. Noise, discontinuities, and a final radius below meaningful
numerical resolution can undermine that information. Choose radii for the
objective's accuracy and the scalar precision; the example's `1e-8` is an
`f64` choice for an exact quadratic.

## Benchmarks

Basin and NLopt run Powell's model-based derivative-free method on
30-dimensional Styblinski–Tang, starting at the origin. Basin follows the
modernized PRIMA implementation, while NLopt uses Powell's reference.

The initial radius is $0.5$, the final radius is $10^{-6}$, and the
interpolation set has $2n + 1$ points. Basin has a 10,000-iteration safety cap
and NLopt a 10,000-evaluation cap.

<CompetitorFigure solver="newuoa" problem="styblinski" />

A single start does not measure the probability of finding the global minimum on
a multimodal problem.

[Benchmark methodology and reproduction](https://github.com/jolars/basin/blob/main/web/README.md#competitors)

## Implementation

NEWUOA publishes the current evaluated point and its historical incumbent
through `PointState`. The solver owns the quadratic model, interpolation
geometry, and radius schedule. Fresh initialization rebuilds the model; exact
solver-and-state checkpoints preserve it. Use `Executor::run_with_solver` to
retain the final solver and inspect `rho()` or `geometry_diagnostics()`. The
diagnostic gradient comes from the interpolation model, rather than an
evaluation of the objective's gradient.

Supported parameter types are `Vec<F>`, `nalgebra::DVector<F>`,
`ndarray::Array1<F>`, and `faer::Col<F>`, with `F = f32` or `f64`. The model
uses internal vectors and pure-Rust algebra, so no matrix capability or
BLAS/LAPACK provider is required from the parameter backend. Basin's model
updates and driver have been cross-validated against
[PRIMA](https://github.com/libprima/prima) v0.7.2.

<References :entries='["powell-newuoa-2006"]' />
