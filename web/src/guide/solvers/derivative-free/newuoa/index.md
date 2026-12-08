<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
</script>

# NEWUOA

NEWUOA learns a quadratic model of the objective from nearby function values.
Each step minimizes that model within a trust region.

[API
reference](https://docs.rs/basin/latest/basin/solver/newuoa/struct.Newuoa.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth scalar function |
| Evaluations | `CostFunction` |
| Search | Local, from one starting point |
| Constraints | Unconstrained |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Try NEWUOA for a smooth objective when gradients are unavailable and function
evaluations are expensive enough to justify maintaining a model. Use
[BOBYQA](../bobyqa/) for box bounds and [LINCOA](../lincoa/) for general linear
constraints.

## How it works

NEWUOA builds a quadratic through objective values sampled around
the current point $x_k$. Write $q_k(p)=a_k+g_k^\top p+\tfrac12p^\top H_kp$
for the predicted value after moving by $p$. At a sampled point $z_j$,
the prediction must match the value we already have,
$q_k(z_j-x_k)=f(z_j)$.

A full quadratic would take $(n+1)(n+2)/2$ samples in $n$ dimensions.
With fewer samples, several models can fit the same values. NEWUOA
chooses the one that changes the curvature matrix least, measured by
$\|H_k-H_{k-1}\|_F$.

A trial step approximately minimizes $q_k(p)$ for $\|p\|_2\le\Delta_k$.
The reduction in $f$ relative to the predicted reduction determines how to
adjust $\Delta_k$. When the interpolation points are poorly arranged, the
solver can spend an evaluation on improving the geometry. A separate
resolution $\rho$ decreases in stages through the run.
[Powell (2006)](#ref-powell-newuoa-2006)

## Example

The solver gets function values for a quadratic with minimum $(1,-2)$. The
initial radius sets the scale of the first interpolation points.

<<< ../../../../../../crates/basin/examples/solver_guides/newuoa.rs

[View `newuoa.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/newuoa.rs)

## Practical considerations

Choose the initial radius in the units of your parameters. For
example, if moving one parameter by $1$ is a useful first change but
moving another by $1$ is enormous, rescale them before using one
radius for both.

The default spends $2n+1$ evaluations on the first model. A larger
interpolation set via `with_npt` gives the model more values to fit,
at the cost of using more of your evaluation budget before the first
model-based step.

## Benchmarks

Here we compare Basin and NLopt on the Styblinski–Tang function.
The objective is a sum of quartic terms and has several minima.
We start both NEWUOA implementations at the origin and let each build
its own local model from objective values.

<CompetitorFigure solver="newuoa" problem="styblinski" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

Basin uses internal vectors for the interpolation model. If you keep the
solver with `run_with_solver`, `geometry_diagnostics()` gives the model's
gradient and interpolation information. The implementation is checked against
[PRIMA](https://github.com/libprima/prima).

<References :entries='["powell-newuoa-2006"]' />
