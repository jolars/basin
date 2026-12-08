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

Suppose a gradient step would take one of your parameters above its
upper bound. You can still take the step in the other coordinates, and
set that parameter to its upper bound. Applying this rule to every
coordinate gives the projection $P_C$ onto the box $C=[\ell,u]$.
More precisely, $\bigl(P_C(z)\bigr)_i=\min(u_i,\max(\ell_i,z_i))$.
Basin projects the starting point and then uses the same operation
after each gradient step.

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

On a narrow box, a large fixed step can send a parameter from one
face to the opposite face on successive iterations. If that happens,
try `ProjectedGradientDescent::with_line_search(ProjectedArmijo::new())`.
The search shortens a trial and projects it again until the move you
can actually take gives enough decrease.

## Benchmarks

Here we compare Basin and Optimization Engine on a quadratic with
1,024 parameters, each restricted to $[-1,1]$. The objective measures
the weighted squared distance from a set of prescribed centers.
Some centers lie outside the box, so projection matters even though
the quadratic separates by coordinate. We start both solvers at zero
and give them the same fixed-step update.

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#projected-gradient-descent)
for details on the comparison.

## Implementation

With projected Armijo, Basin evaluates the gradient once a trial is accepted.
If your objective and gradient can share work, enable fused evaluations with
`ProjectedArmijo::with_fused_evaluations`. This requests both at every trial.

<References :entries='["nocedal-wright-2006"]' />
