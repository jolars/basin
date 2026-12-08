<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
</script>

# L-BFGS-B

L-BFGS-B fits a limited-memory curvature model and uses the box bounds to
decide which coordinates to move. The line search then stays inside the box.

[API
reference](https://docs.rs/basin/latest/basin/solver/lbfgs/struct.LimitedMemoryBfgs.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth scalar function |
| Evaluations | `CostFunction` and `Gradient` |
| Search | Local, from one starting point |
| Constraints | A box-only `ConstraintSet<BoxBounds<V>>` on the problem |
| Parameters | Contiguous vectors on all four dense backends, with `f32` or `f64` |

## When to use it

Use L-BFGS-B for smooth problems with independent lower or upper bounds,
especially when a dense Hessian would be expensive. It extends
[L-BFGS](../l-bfgs/) by combining the quasi-Newton model with gradient
projection. [Byrd et al. (1995)](#ref-byrd-lu-nocedal-zhu-1995)

## How it works

Consider a point on the upper bound of a parameter whose negative
gradient points farther up. A projected gradient step leaves that
coordinate in place while the others can still move.
L-BFGS-B starts by building a quadratic model of the objective around
its current point $x_k$. Here $g_k$ is the gradient and $B_k$ is the
curvature approximation.

$$
m_k(p) = f(x_k)+g_k^\top p+\tfrac12 p^\top B_k p.
$$

The generalized Cauchy point is the first local minimizer of this model along
the path $p(t)=P_C(x_k-tg_k)-x_k$, where $P_C$ projects onto the box. As $t$ increases,
coordinates reaching a bound stop moving. The solver refines the model on the
coordinates still free at the Cauchy point, then runs a bounded line search
toward the resulting point.

The accepted changes $s_k=x_{k+1}-x_k$ and $y_k=g_{k+1}-g_k$ update the
limited-memory model $B_k$. Basin follows L-BFGS-B 3.0 by default.
See [Zhu et al. (1997)](#ref-zhu-byrd-lu-nocedal-1997) and
[Morales and Nocedal (2011)](#ref-morales-nocedal-2011).

## Example

The box moves the minimum of this quadratic from $(1,-2)$ to $(0.5,-1)$.
Declare the bounds on the problem. Basin projects the starting point before
evaluating it.

<<< ../../../../../../crates/basin/examples/solver_guides/lbfgsb.rs

[View `lbfgsb.rs` on
GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/lbfgsb.rs)

## Choose a model and direction policy

Start with `Lbfgsb::new()` for the reference algorithm. `with_compact_model()`
selects a different representation of the limited-memory model and lets you
choose the direction with `ModelDirection`.

| Direction | Step |
| --- | --- |
| `Bounded` | Find the generalized Cauchy point and refine the model on its free coordinates. |
| `InteriorFirst` | Try an inverse L-BFGS step in the interior, then use the bounded direction if needed. |
| `ProjectedChord` | Apply the model on the free coordinates and project the full endpoint onto the box. |

To choose how the line search handles the box directly, use
`with_projected_search`. `FeasibleRay` stops the search at the first bound,
`Armijo(search)` projects each trial, and `Chord` searches toward the projected
endpoint. In the example below, each Armijo trial shares work between the
objective and gradient callbacks.

<<< ../../../../../../crates/basin/examples/solver_guides/lbfgsb_projected_policy.rs

[View `lbfgsb_projected_policy.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/lbfgsb_projected_policy.rs)

## Practical considerations

Start with the default history of ten pairs. If you are fitting
many parameters and memory is tight, reduce the capacity with
`with_m_capacity`. The [L-BFGS guide](../l-bfgs/#practical-considerations)
explains how the history affects memory and the work per step.

When a parameter ends on a bound, the raw gradient may still be
large there. What matters is whether the negative gradient suggests
a move you can make inside the box. Basin checks the projected
gradient, which accounts for those blocked directions.

## Benchmarks

In this benchmark, we compare Basin and the `lbfgsb` crate on a
box-constrained extended Rosenbrock problem. Every coordinate starts
at $3$ and the lower bounds alternate between $1$ and $-100$. At
the all-ones minimizer, every odd coordinate sits on its lower bound,
so the search has to adjust to an active set.

<CompetitorFigure solver="lbfgsb" problem="extended_rosenbrock" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

The default solver ports the Fortran L-BFGS-B 3.0 compact model and subspace
step. When a model factorization fails, Basin clears the curvature history and
retries. The optional projected-search policies restrict the inverse updates to
the current free coordinates. A pair that has too little curvature on those
coordinates can still be useful when the free set changes.

<References
:entries='["byrd-lu-nocedal-zhu-1995", "zhu-byrd-lu-nocedal-1997", "morales-nocedal-2011", "more-thuente-1994"]' />
