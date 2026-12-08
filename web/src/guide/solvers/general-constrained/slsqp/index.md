<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
</script>

# SLSQP

Sequential least-squares programming (SLSQP) uses derivatives of the objective
and constraints to build a constrained quadratic problem at each step. Basin
estimates the Lagrangian Hessian from the steps it accepts.

[API
reference](https://docs.rs/basin/latest/basin/solver/slsqp/struct.Slsqp.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth scalar function |
| Evaluations | `CostFunction`, `Gradient`, and derivatives of present nonlinear blocks |
| Search | Local, from one starting point |
| Constraints | Bounds, linear equalities and inequalities, and nonlinear equalities and inequalities |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Try SLSQP for small or medium smooth problems that mix bounds, linear
constraints, and nonlinear constraints. You can start outside the linear or
nonlinear feasible region. If you have only bounds, see
[L-BFGS-B](../../quasi-newton/l-bfgs-b/). If derivatives are unavailable, see
[COBYLA](../../derivative-free/cobyla/).

## How it works

Write $h(x)=0$ for the equalities and $c(x)\le 0$ for the inequalities.
At $x$, with objective gradient $g$ and Lagrangian Hessian approximation $B$,
the step solves

$$
\begin{aligned}
\min_p\quad &g^\top p+\tfrac12p^\top Bp\\
\text{subject to}\quad
& h(x)+J_h(x)p=0,\\
& c(x)+J_c(x)p\le0,\\
& \ell\le x+p\le u.
\end{aligned}
$$

Basin solves the quadratic subproblem as a constrained least-squares problem.
A line search along $p$ balances a reduction in the objective against an
$\ell_1$ penalty for constraint violations. After accepting the step, it
updates $B$ with damped BFGS. A slack variable helps when the linearized
constraints are inconsistent. [Kraft (1988), Sections 2.2 and 3.2](#ref-kraft-1988)

## Example

The unit disk moves the minimum of this quadratic from $(2,0)$ to $(1,0)$.
The example starts outside the disk and supplies the derivatives of the
objective and the disk constraint.

<<< ../../../../../../crates/basin/examples/solver_guides/slsqp.rs

[View `slsqp.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/slsqp.rs)

## Practical considerations

Declare the full constraint set with `Constrained` or implement `Constraints`
directly. The rows of `ConstraintJacobian` are the nonlinear equalities
followed by the nonlinear inequalities. Linear derivatives come from their
declared matrices. Callbacks should accept points outside the nonlinear and
linear feasible region. Basin clips trials to the declared box.

## Benchmarks

Basin, the `slsqp` crate, and NLopt minimize a quadratic that couples
adjacent coordinates. The feasible region is a ball defined by
$\sum_i x_i^2/n\le0.75^2$ for $n$ coordinates.

<CompetitorFigure solver="slsqp" problem="constrained_quadratic" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

`SelectedFirstOrderState` pairs each accepted point's objective and gradient
with its constraint violation. Keep the solver with `run_with_solver` to
inspect the multiplier estimates, projected Lagrangian gradient, or the
details reported by `failure()`.

<References :entries='["kraft-1988"]' />
