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

Suppose you know the values of the objective and constraints at
several nearby points. COBYLA uses these samples to estimate how each
quantity changes as you move. In $n$ dimensions, $n+1$ points form a
simplex, and the solver fits an affine model to the values at its
vertices. Since a trial can improve the objective while violating a
constraint, COBYLA compares the two effects with a penalty.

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

Suppose one constraint measures a length in meters and another
measures a similar length in millimeters. The same physical violation
has a much larger numerical value in millimeters, so that constraint
would dominate the maximum violation. Convert the constraints to
comparable scales if you want violations of the same size to have
similar influence on the search.

## Benchmarks

In this benchmark, we compare Basin, the `cobyla` crate, and NLopt
on a quadratic that penalizes differences between adjacent coordinates
and deviations from one. The coordinates must lie in $[0,2]$, and
their average may be at most $0.75$. The average constraint keeps the
solvers from simply moving every coordinate to one.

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
