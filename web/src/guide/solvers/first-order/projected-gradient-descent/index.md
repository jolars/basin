<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Projected gradient descent

Projected gradient descent takes a gradient step and clamps the result to the
box. The projection is inexpensive because each coordinate can be treated
separately.

[API
reference](https://docs.rs/basin/latest/basin/solver/projected_gradient_descent/struct.ProjectedGradientDescent.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth scalar function |
| Evaluations | `CostFunction` and `Gradient` |
| Search | Local, from one starting point |
| Constraints | A box-only `ConstraintSet<BoxBounds<V>>` on the problem |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

The algorithm needs little working memory beyond the parameters and
gradient. [L-BFGS-B](../../quasi-newton/l-bfgs-b/) is worth trying if
curvature could help you take larger steps.
[Nocedal and Wright (2006)](#ref-nocedal-wright-2006) discuss gradient
projection methods.

## How it works

Let $C = [\ell,u]$ be the box. Projection onto $C$ clamps each coordinate,
$\bigl(P_C(z)\bigr)_i = \min(u_i,\max(\ell_i,z_i))$. Basin projects the starting
point and then applies the update

$$
x_{k+1} = P_C(x_k - \alpha_k \nabla f(x_k)).
$$

At a bound, the negative gradient can point out of the box. The residual
$x-P_C(x-\nabla f(x))$ measures how much of a unit gradient step survives
projection. It is zero at a stationary point, even when the gradient is
nonzero.

Projected Armijo backtracking tests a trial $z=P_C(x-\alpha\nabla f(x))$ using
$f(z) \le f(x) + c_1\nabla f(x)^\top(z-x)$. This uses the displacement that
remains after projection, which can be much shorter than the original trial
step.

## Example

The quadratic has its unconstrained minimum at $(1,-2)$. The box moves the
minimum to $(0.5,-1)$. Basin also projects the starting point to $(-1,1)$
before evaluating the objective.

<<< ../../../../../../crates/basin/examples/solver_guides/projected_gradient_descent.rs

[View `projected_gradient_descent.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/projected_gradient_descent.rs)

## Practical considerations

A fixed step that is too large can make the iterates bounce between faces of
the box. Try `ProjectedArmijo::new()` with
`ProjectedGradientDescent::with_line_search` when the curvature makes a fixed
step hard to choose.

## Benchmarks

Basin and Optimization Engine minimize a weighted sum of squared
distances from prescribed centers inside $[-1,1]^{1024}$. Both start
at zero and use the same fixed-step projected gradient update.

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#projected-gradient-descent)
for details on the comparison.

## Implementation

With projected Armijo, Basin evaluates the gradient once a trial is accepted.
If your objective and gradient can share work, enable fused evaluations with
`ProjectedArmijo::with_fused_evaluations`. This requests both at every trial.

<References :entries='["nocedal-wright-2006"]' />
