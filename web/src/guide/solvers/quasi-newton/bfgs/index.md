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

Let $H_k$ be the inverse-Hessian approximation and $g_k=\nabla f(x_k)$.
BFGS searches along $-H_k g_k$. After accepting a step it forms
$s_k=x_{k+1}-x_k$ and $y_k=g_{k+1}-g_k$, then updates its model by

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

By default, the first search starts from $H_0=I$. Basin then rescales that
identity by $s^\top y/(y^\top y)$ before the first usable update. If you have an
estimate of the inverse Hessian in your parameterization, pass it through
`with_initial_inverse_hessian`. Basin preserves the scale of a user-supplied
matrix by default.

## Benchmarks

Basin and argmin minimize chained Rosenbrock from alternating
coordinates $(-1.2,1,-1.2,1,\ldots)$. Both start BFGS with the
identity as their inverse-Hessian approximation.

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
