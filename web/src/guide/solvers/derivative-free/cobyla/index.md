<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
</script>

# COBYLA

COBYLA approximates the objective and constraints by linear interpolation.
It can move from an infeasible start using only function values.

[API
reference](https://docs.rs/basin/latest/basin/solver/cobyla/struct.Cobyla.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function, preferably smooth |
| Evaluations | `CostFunction` and values for declared nonlinear blocks |
| Search | Local, from one starting point |
| Constraints | Bounds, linear blocks, nonlinear equalities, and nonlinear inequalities |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

COBYLA is particularly useful with nonlinear constraints whose values
are easier to compute than their Jacobian. For linear constraints and a
smooth objective, [LINCOA](../lincoa/) can use a quadratic objective model.

## How it works

At each stage, $n+1$ interpolation points in $n$ dimensions determine affine
models $\hat f$ and $\hat c_j$ for the objective and constraint residuals.
COBYLA seeks a step within its trust region that improves these models.
It compares points using the objective and the maximum violation,

$$
f(x)+\mu\max\bigl(0,c_1(x),\ldots,c_m(x)\bigr),
$$

where $\mu$ changes as the search balances improvement and feasibility. It
repairs the simplex when its shape makes the linear models unreliable.
[Powell (1994)](#ref-powell-1994-cobyla)

## Example

The minimum of $x_1x_2$ in the unit disk is $-1/2$. Declare the disk as the
inequality $x_1^2+x_2^2-1\le0$.

<<< ../../../../../../crates/basin/examples/solver_guides/cobyla.rs

[View `cobyla.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/cobyla.rs)

## Practical considerations

COBYLA compares constraint residuals in the units you supply. Rescaling a
row by a positive constant keeps the feasible set and changes how much that
row influences the search. Use comparable scales for violations you want
the solver to treat alike.

## Benchmarks

Basin, the `cobyla` crate, and NLopt minimize a quadratic that penalizes
deviations from one and differences between adjacent coordinates. Each
coordinate lies in $[0,2]$, and the average coordinate is at most $0.75$.

<CompetitorFigure solver="cobyla" problem="quadratic_30d" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

Basin expresses bounds and every constraint block as residuals $c_j(x)\le0$,
using two residuals of opposite signs for each equality. `SelectedState`
reports the selected point and its maximum violation. Selection can trade a
higher objective for better feasibility. Nonlinear block calls have a
separate `EvaluationKind::ConstraintValues` counter.

<References :entries='["powell-1994-cobyla"]' />
