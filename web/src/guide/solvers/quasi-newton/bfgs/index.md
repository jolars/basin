<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
</script>

# BFGS

BFGS estimates the inverse Hessian from changes in the gradient. Its search
direction uses this estimate to account for curvature along and across the
coordinate axes.

[API
reference](https://docs.rs/basin/latest/basin/solver/bfgs/struct.Bfgs.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth scalar function |
| Evaluations | `CostFunction` and `Gradient` |
| Search | Local, from one starting point |
| Constraints | Unconstrained. See [L-BFGS-B](../l-bfgs-b/) for boxes |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

BFGS is a good fit when you can compute gradients and the dense model fits
comfortably in memory. The model takes $O(n^2)$ space for $n$ parameters. For
large problems, [L-BFGS](../l-bfgs/) applies the same update using a short
history of steps.

## How it works

Suppose you take a short step and the gradient changes sharply.
That tells you something about the curvature in the direction you
moved. BFGS uses that information when choosing its next direction.

Write $g_k=\nabla f(x_k)$ and let $H_k$ be the current approximation to
the inverse Hessian. The search direction is $-H_k g_k$. After accepting
a step, BFGS measures how far it moved, $s_k=x_{k+1}-x_k$, and how much
the gradient changed, $y_k=g_{k+1}-g_k$. It then folds that information
into the model.

$$
H_{k+1} =
(I-\rho_k s_k y_k^\top) H_k (I-\rho_k y_k s_k^\top)
+ \rho_k s_k s_k^\top,\qquad
\rho_k = \frac{1}{y_k^\top s_k}.
$$

This rank-two update satisfies $H_{k+1}y_k=s_k$. If $H_k$ is positive
definite and $y_k^\top s_k>0$, then $H_{k+1}$ is positive definite too. Basin uses a strong Wolfe line
search and skips updates when the measured curvature is too small.
See [Nocedal and Wright (2006), Chapter 6](#ref-nocedal-wright-2006).

## Example

This quadratic has its minimum at $(1,-2)$. The solver infers the matrix type
from the parameter vector.

<<< ../../../../../../crates/basin/examples/solver_guides/bfgs.rs

[View `bfgs.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/bfgs.rs)

## Practical considerations

With the default identity matrix, the first direction is the
negative gradient. Basin uses the first usable pair of step and
gradient changes to scale that matrix before updating it. If you
already know something about the scale of curvature, for example
from the Hessian of a related problem, you can supply an initial
inverse-Hessian estimate with `with_initial_inverse_hessian`. Basin
then uses the scale you supplied by default.

## Benchmarks

We compare the dense BFGS implementations in Basin and argmin on
chained Rosenbrock. Its narrow, curved valley calls for steps that
account for curvature across coordinates. Both solvers start at
$(-1.2,1,-1.2,1,\ldots)$ with the identity as their initial inverse-Hessian
approximation.

<CompetitorFigure solver="bfgs" problem="rosenbrock" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

The inverse Hessian lives on `Bfgs`. The matrix backend needs matrix-vector
products and rank-one updates, so the algorithm can use any of the four dense
backends without a factorization. Custom vector types can implement
`DenseBackend` to select a matrix type or pass it explicitly with
`with_matrix_and_line_search`.

<References :entries='["nocedal-wright-2006"]' />
