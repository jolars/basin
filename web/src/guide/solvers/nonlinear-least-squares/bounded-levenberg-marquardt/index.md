<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Bounded Levenberg–Marquardt

Bounded Levenberg–Marquardt adapts the damped least-squares step to the
distance to each bound. It shortens a trial that would leave the box.

[API
reference](https://docs.rs/basin/latest/basin/solver/bounded_levenberg_marquardt/struct.BoundedLevenbergMarquardt.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth sum of squared residuals, or an adapted robust loss |
| Evaluations | `Residual` and `Jacobian` |
| Search | Local, from one starting point |
| Constraints | Box bounds only |
| Parameters | All four dense backends, plus nalgebra-sparse and faer-sparse |

## When to use it

Use bounded LM for a nonlinear least-squares fit with box bounds, including
fits with sparse Jacobians. Use [trust-region reflective](../trust-region-reflective/)
if a dense fit needs minimum-norm steps or fixed parameters.

## How it works

Suppose a parameter is close to its upper bound and the gradient
suggests increasing it. The model should account for the small
distance available in that direction. Write $g=J^\top r$ for the
gradient with Jacobian $J$ and residuals $r$. The Coleman–Li scale
$v_i$ is the distance from $x_i$ to the bound toward which $-g_i$
points, or $1$ when that side is unbounded or $g_i=0$. The diagonal
matrix $D=\operatorname{diag}(v_i^{-1/2})$ uses those distances to
weight the damping. The correction $C$ adds $|g_i|/v_i$ to the
diagonal of a coordinate with a bound in its descent direction.
Basin then solves the following system for the step $p$.

$$
(J^\top J+C+\mu D^2)p=-g.
$$

A step that would reach a box face is shortened to stay in the interior.
Basin adjusts $\mu$ using Nielsen's gain-ratio update.
The scaling is due to [Branch, Coleman, and Li (1999)](#ref-branch-coleman-li-1999).

## Example

The unconstrained fit is $(3,2)$. The upper bound on the first coordinate
moves the solution to $(2,2)$, where the cost is $1/2$.

<<< ../../../../../../crates/basin/examples/solver_guides/bounded_levenberg_marquardt.rs

[View `bounded_levenberg_marquardt.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/bounded_levenberg_marquardt.rs)

## Practical considerations

Declare the bounds on the residual problem. If the seed lies on a
bound, Basin moves it inside the interval before building the model,
because the scale uses the inverse distance to the bound. If a
parameter must stay fixed, remove it from the variables you pass
to bounded LM or use [trust-region reflective](../trust-region-reflective/),
which accepts equal bounds.

## Implementation

Basin uses Cholesky for the damped system. For nalgebra-sparse and faer-sparse
Jacobians, the sparsity pattern of $J^\top J$ must include the diagonal.

<References :entries='["branch-coleman-li-1999"]' />
