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

Suppose a trial would reduce the objective but move you outside a
curved constraint. SLSQP uses both the objective and constraint
derivatives to work out a better direction. At each point $x$, it
linearizes the constraints and builds a quadratic model. It uses
the objective gradient $g$ and a curvature matrix $B$ that accounts
for the constraints as well as the objective.

Write $h=0$ for the equalities, $c\le0$ for the inequalities, and
$[\ell,u]$ for any box bounds. The step $p$ comes from the resulting
quadratic problem.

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

Declare every constraint in the problem with `Constrained` or by
implementing `Constraints` directly. If you have one nonlinear
equality and two nonlinear inequalities, return three rows from
`ConstraintJacobian`, with the equality first. Basin already has
the derivatives for any linear constraints in their declared matrices.

During the search, a point can violate the linear or nonlinear
constraints. Write those callbacks so they can be evaluated there.
Basin clips trial points to the box when you declare one.

## Benchmarks

We compare Basin, the `slsqp` crate, and NLopt on a quadratic with a
ball constraint. The objective penalizes differences between
neighboring coordinates. The constraint $\sum_i x_i^2/n\le0.75^2$
limits their root mean square, putting the solution on the surface
of the ball.

<CompetitorFigure solver="slsqp" problem="constrained_quadratic" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

`SelectedFirstOrderState` pairs each accepted point's objective and gradient
with its constraint violation. Keep the solver with `run_with_solver` to
inspect the multiplier estimates, projected Lagrangian gradient, or the
details reported by `failure()`.

<References :entries='["kraft-1988"]' />
