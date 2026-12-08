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

Write $g=J^\top r$. The Coleman–Li scale $v_i$ is the distance from $x_i$ to
the bound toward which $-g_i$ points. It is $1$ when that side is unbounded
or $g_i=0$. Let $D=\operatorname{diag}(v_i^{-1/2})$ and let $C$ have diagonal
entry $|g_i|/v_i$ on coordinates with a bound in the descent direction and
zero elsewhere. Basin computes a step from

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

Declare the bounds on the residual problem. Basin moves the starting point
into the strict interior because the scaling involves inverse distances to
the bounds. Each interval must leave room for the coordinate to move.

## Implementation

Basin uses Cholesky for the damped system. For nalgebra-sparse and faer-sparse
Jacobians, the sparsity pattern of $J^\top J$ must include the diagonal.

<References :entries='["branch-coleman-li-1999"]' />
