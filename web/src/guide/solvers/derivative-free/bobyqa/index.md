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

The model $q_k(p)=a_k+g_k^\top p+\tfrac12p^\top H_kp$ interpolates function
values at nearby points. As the interpolation set changes, BOBYQA chooses the
new Hessian to minimize its change in Frobenius norm. The trial step solves
approximately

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

Supply both bound vectors. Remove fixed coordinates from the parameter vector
so each interval has room for interpolation. Basin can move the start away
from a face to build the initial interpolation set, and it reduces an initial
radius that is too large for the narrowest interval. In $n$ dimensions,
initialization evaluates $2n+1$ points by default. Change that count with
`with_npt` if you want to fit a more fully determined quadratic.

## Benchmarks

Basin and NLopt run BOBYQA on two box-constrained problems. The bounded
Powell singular function has flat quartic directions near its minimum.
The rotated quadratic has a cross term and a solution on a box face.

<BobyqaFigure />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#bobyqa)
for details on the comparison.

## Implementation

Use `run_with_solver` to inspect the model through `geometry_diagnostics()`.
The model, bound-constrained step, and RESCUE procedure use internal pure-Rust
algebra. Basin checks the implementation against
[PRIMA](https://github.com/libprima/prima).

<References :entries='["powell-bobyqa-2009"]' />
