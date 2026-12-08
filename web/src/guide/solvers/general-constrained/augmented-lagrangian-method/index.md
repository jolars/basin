<script setup lang="ts">
    import AugmentedLagrangianFigure from "#lib/benchmarks/AugmentedLagrangianFigure.vue";
    import References from "#lib/docs/References.vue";
</script>

# Augmented Lagrangian

The augmented Lagrangian method handles linear equalities by adding a
multiplier term and a quadratic penalty to the objective. You can reuse an
unconstrained solver for the resulting subproblems.

[API
reference](https://docs.rs/basin/latest/basin/solver/augmented_lagrangian_method/struct.AugmentedLagrangianMethod.html)

| Property | Requirement |
| --- | --- |
| Objective | A differentiable scalar function, including off the constraint surface |
| Evaluations | `CostFunction` and `Gradient`, plus a compatible `WarmStart` inner |
| Search | Local continuation through augmented-Lagrangian subproblems |
| Constraints | A linear equality block |
| Parameters | All four dense backends with a compatible inner |

## When to use it

Use this method when the constraints are $Ax=b$ and your objective and
gradient can be evaluated off that surface. The multiplier estimates help
avoid solving all the subproblems with a very large penalty.

## How it works

Start with a point that misses the equality $Ax=b$. The residual
$c(x)=Ax-b$ tells us both how far off it is and in which direction.
A quadratic penalty makes large violations expensive. The multiplier
vector $\lambda$ adds a linear term that shifts the next subproblem
toward satisfying the equality. With penalty weight $\rho>0$, the
inner solver sees the following objective.

$$
L_\rho(x,\lambda)=f(x)+\lambda^\top c(x)+\tfrac{\rho}{2}\|c(x)\|_2^2.
$$

Basin starts with $\lambda=0$ and holds $\lambda$ and $\rho$ fixed during
each inner solve. If the returned point reduces the constraint residual
enough, the outer step updates $\lambda\leftarrow\lambda+\rho c(x)$.
Otherwise, it raises $\rho$ and keeps the multipliers. The next subproblem
starts at the returned point.
[Nocedal and Wright (2006), Algorithm 17.4](#ref-nocedal-wright-2006)

## Example

The equality $x_1+x_2=2$ moves the quadratic's minimum from $(2,2)$ to
$(1,1)$. The inner solver starts off the constraint surface at $(0,0)$.

<<< ../../../../../../crates/basin/examples/solver_guides/augmented_lagrangian_method.rs

[View `augmented_lagrangian_method.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/augmented_lagrangian_method.rs)

## Practical considerations

Look at the equality residuals in the units you care about. If one
row is expressed in kilometers and another in meters, a numerically
large residual can dominate the penalty even when it describes the
same physical error. Scaling the rows makes the penalty easier to
interpret.

Increasing the penalty makes violations more expensive, but it can
also make the inner objective harder to minimize. The wrapper uses
the original gradient to check stationarity even if the inner solver
only asks for objective values.

## Benchmarks

Here we compare the augmented Lagrangian methods in Basin and NLopt
on a weighted quadratic with one equality, $\sum_i x_i/8=6$. We start
at the origin, so the initial point violates that equality. Both
methods use L-BFGS for the inner minimizations.

<AugmentedLagrangianFigure />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#augmented-lagrangian)
for details on the comparison.

## Implementation

`SelectedState` keeps the original objective and the equality residual norm
together. It selects by feasibility first, preferring the lowest cost among
points within the feasibility tolerance and the smallest violation until then.
An outer iteration includes a full inner segment, so an evaluation budget can
be crossed before the executor checks it again.

<References :entries='["nocedal-wright-2006"]' />
