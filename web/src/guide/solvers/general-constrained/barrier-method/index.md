<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Barrier method

The barrier method solves a sequence of unconstrained problems to minimize
$f(x)$ under linear inequalities $Ax\le b$. A log term makes it increasingly
expensive to approach the boundary of the feasible region.

[API
reference](https://docs.rs/basin/latest/basin/solver/barrier_method/struct.BarrierMethod.html)

| Property | Requirement |
| --- | --- |
| Objective | A differentiable scalar function inside the feasible region |
| Evaluations | `CostFunction` and `Gradient`, plus a compatible `WarmStart` inner |
| Search | Local continuation through barrier subproblems |
| Constraints | A linear inequality block with a nonempty strict interior |
| Parameters | All four dense backends with a compatible inner |

## When to use it

The feasible region needs a strict interior, and the original objective
only has to be defined there. For linear equalities, see the
[augmented Lagrangian method](../augmented-lagrangian-method/).

## How it works

For rows $a_i^\top$ of $A$, the inner solver minimizes

$$
\phi_\mu(x)=f(x)-\mu\sum_{i=1}^{m}\log(b_i-a_i^\top x).
$$

The log terms diverge as their slacks approach zero. Starting from the current
point, the inner solver finds an approximate minimizer at the current weight
$\mu$. Once the subproblem is centered, Basin reduces $\mu$ and starts the next
solve. For a convex objective, an exact minimizer of $\phi_\mu$ is within
$m\mu$ of the optimal objective value.

If the start is on or outside the boundary, Basin first looks for $Ax<b$.
This phase relaxes every inequality by a common scalar $s$, with the goal of
making $s$ negative. Basin minimizes out $s$ for each $x$, so the inner solver
still works in the original parameter space.
[Boyd and Vandenberghe (2004), Sections 11.3–11.4.1](#ref-boyd-vandenberghe-2004)

## Example

The unconstrained minimum is $(2,2)$. The inequality $x_1+x_2\le2$ moves
the solution to $(1,1)$. The example starts in the interior and uses
backtracking on the barrier objective.

<<< ../../../../../../crates/basin/examples/solver_guides/barrier_method.rs

[View `barrier_method.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/barrier_method.rs)

## Practical considerations

Use an inner solver with Armijo backtracking, such as BFGS or gradient descent
with `Backtracking::new()`. The barrier gives out-of-domain trials infinite
cost, and backtracking can shorten the step until it stays inside. Use
gradient descent without momentum so the accepted line-search point is the
one it takes.

## Implementation

`PointState` reports the original objective at strictly feasible points.
Use checked access to the best point when the run may finish during Phase I.
To see the last inner outcome, enable `with_inner_diagnostics(true)` and
retain the solver with `run_with_solver`.

<References :entries='["boyd-vandenberghe-2004"]' />
