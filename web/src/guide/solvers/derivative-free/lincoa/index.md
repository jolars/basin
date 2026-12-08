<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# LINCOA

LINCOA builds a quadratic model from function values and uses an active set
of linear constraints to find a step.

[API
reference](https://docs.rs/basin/latest/basin/solver/lincoa/struct.Lincoa.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function, preferably smooth |
| Evaluations | `CostFunction` |
| Search | Local, from one starting point |
| Constraints | Bounds, linear equalities, and linear inequalities |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

The model is useful when the objective is expensive or gradients are
unavailable, but the constraint matrices are known. [BOBYQA](../bobyqa/)
specializes in boxes, and [COBYLA](../cobyla/) can use nonlinear constraints.

## How it works

As in [NEWUOA](../newuoa/), the quadratic $q_k$ interpolates objective
values at a set of nearby points. The next step approximately solves

$$
\min_p q_k(p)
\quad\text{subject to}\quad
\|p\|_2\le\Delta_k,\quad A(x_k+p)\le b.
$$

Basin searches the model with projected truncated conjugate gradient. A QR
factorization of the active constraint normals gives the subspace in which
the step can move. Basin also takes steps to improve the geometry of the
interpolation set. [Powell (2015)](#ref-powell-2015-lincoa)

## Example

The unconstrained minimum is $(2,2)$. Adding $x_1+x_2\le2$ moves it to
$(1,1)$. The example attaches this constraint with `Constrained`.

<<< ../../../../../../crates/basin/examples/solver_guides/lincoa.rs

[View `lincoa.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/lincoa.rs)

## Practical considerations

Start at a feasible point. If a row is violated at the start, LINCOA relaxes
its right-hand side to admit that point, which changes the problem. The
objective must also be defined at infeasible points because interpolation and
geometry steps can sample outside the constraints.

## Implementation

Basin converts bounds to coordinate inequalities and represents each equality
by two inequalities. It drops zero-normal rows and normalizes the remaining
rows. `PointState` reports the feasible incumbent for the resulting
constraints.

<References :entries='["powell-2015-lincoa"]' />
