<script setup lang="ts">
    import BobyqaFigure from "#lib/benchmarks/BobyqaFigure.vue";
    import References from "#lib/docs/References.vue";
</script>

# BOBYQA

BOBYQA uses objective evaluations inside a box to build a quadratic model.
It can use curvature even when you have no gradients and the solution lies on
a bound.

[API
reference](https://docs.rs/basin/latest/basin/solver/bobyqa/struct.Bobyqa.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth scalar function |
| Evaluations | `CostFunction` |
| Search | Local, from one starting point |
| Constraints | A box-only declaration through `Constraints` |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

If the optimum is near a bound, BOBYQA can update the curvature model
using feasible samples. For general linear constraints, see
[LINCOA](../lincoa/). For a nonsmooth objective in a box, see [MADS](../mads/).

## How it works

Think of the model as a quadratic drawn through the objective values
we already have. At the current point $x_k$, it predicts the cost of a
move $p$ as $q_k(p)=a_k+g_k^\top p+\tfrac12p^\top H_kp$. There can be
many quadratics through the same points, so BOBYQA picks the one whose
curvature matrix $H_k$ changes least in Frobenius norm. It then looks
for a step that lowers this model and stays both near $x_k$ and inside
the box.

$$
\min_p q_k(p)
\quad\text{subject to}\quad
\|p\|_2\le \Delta_k,\quad \ell\le x_k+p\le u.
$$

Agreement between the model and the observed reduction controls $\Delta_k$.
Separate geometry steps move interpolation points to improve the model while
staying inside the box. If roundoff damages the interpolation system, the
RESCUE procedure can rebuild it. [Powell (2009)](#ref-powell-bobyqa-2009)

## Example

The first coordinate cannot exceed $1$, so the box moves the minimum from
$(2,-1)$ to $(1,-1)$.

<<< ../../../../../../crates/basin/examples/solver_guides/bobyqa.rs

[View `bobyqa.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/bobyqa.rs)

## Practical considerations

Supply both bound vectors and remove coordinates whose values are
fixed. Each free coordinate needs enough room for the first set of
samples. For example, if you start at a bound and the first samples
would fall outside the box, Basin can move the start inward. It also
reduces the initial radius if it is too large for the narrowest interval.

By default, the first model uses $2n+1$ evaluations for $n$ free
parameters. `with_npt` lets you use more points if you want to spend
more evaluations on the initial model.

## Benchmarks

We compare the BOBYQA implementations in Basin and NLopt on two
problems with box bounds. The bounded Powell singular function gives
the solver quartic directions that flatten near the minimum. The
rotated quadratic couples the variables and places the solution on
a face of the box.

<BobyqaFigure />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#bobyqa)
for details on the comparison.

## Implementation

Use `run_with_solver` to inspect the model through `geometry_diagnostics()`.
The model, bound-constrained step, and RESCUE procedure use internal pure-Rust
algebra. Basin checks the implementation against
[PRIMA](https://github.com/libprima/prima).

<References :entries='["powell-bobyqa-2009"]' />
