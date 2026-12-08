<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import TrustRegionReflectiveFigure from "#lib/benchmarks/TrustRegionReflectiveFigure.vue";
</script>

# Trust-region reflective

Trust-region reflective (TRF) fits nonlinear least-squares models with box
bounds. It scales steps by the distance to the bounds and can change direction
when a trial meets a face of the box.

[API
reference](https://docs.rs/basin/latest/basin/solver/trust_region_reflective/struct.TrustRegionReflective.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth sum of squared residuals, or an adapted robust loss |
| Evaluations | `Residual` and `Jacobian` |
| Search | Local, from one starting point |
| Constraints | Box bounds only |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Use TRF for a small or medium dense fit, particularly when the Jacobian may
be rank deficient or you need to hold some parameters fixed. For sparse
Jacobians, see [bounded LM](../bounded-levenberg-marquardt/).

## How it works

For the objective $\tfrac12\|r(x)\|^2$, let $r$ and $J$ be the residuals and
Jacobian at $x$, and write $g=J^\top r$. Define $v_i$ as the distance to the
bound in the direction $-g_i$, or $1$ if that side is unbounded or $g_i=0$.
With $D=\operatorname{diag}(\sqrt{v_i})$ and
$C=\operatorname{diag}(g_i\,\mathrm{d}v_i/\mathrm{d}x_i)$, TRF models the
change in cost from a step $p=Dh$ by

$$
m(h)=(Dg)^\top h+\tfrac12\|JDh\|_2^2+\tfrac12 h^\top C h,
\qquad \|h\|_2\le\Delta.
$$

The scaling limits movement toward nearby bounds. An SVD of the augmented
model lets Basin discard directions below the rank cutoff and compute a
minimum-norm step. If that step exceeds $\Delta$, the solver chooses a
damping parameter to put the step on the trust-region boundary.

If the resulting step meets a box face, Basin compares shortening the step,
reflecting it at that face, and following the scaled gradient. The trial that
wins this comparison is evaluated on the objective. The ratio of actual to
predicted reduction updates the radius.
[Branch, Coleman, and Li (1999)](#ref-branch-coleman-li-1999) ·
[Moré (1978)](#ref-more-1978)

## Example

The unconstrained fit is $(3,2)$. With the upper bound on the first
coordinate, the solution is $(2,2)$ and the cost is $1/2$.

<<< ../../../../../../crates/basin/examples/solver_guides/trust_region_reflective.rs

[View `trust_region_reflective.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/trust_region_reflective.rs)

## Practical considerations

Use equal finite bounds to fix a coordinate. Basin removes fixed coordinates
from the subproblem and moves the starting point strictly inside the intervals
for free coordinates. For numerical Jacobians, `BoundedFiniteDiff` keeps
perturbations inside the box.

## Benchmarks

The comparison pairs Basin TRF with rmpfit's bounded Levenberg–Marquardt.
The first problem fits an exponential decay with an offset,
$a\exp(-bt)+c$. The second fits the residuals $a^2-4$, $b-a$, and $c-3$
with an upper bound on $a$ that is active at the solution.

<TrustRegionReflectiveFigure />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#trust-region-reflective)
for details on the comparison.

## Implementation

Basin reuses the factorization when it retries a trial at a smaller radius.
It uses a backend's thin SVD when available and has a portable factorization.
For a dense fit with $m$ residuals and $n$ free parameters, storage grows as
$O(mn+n^2)$. Optional LAPACK SVD paths require a linked LP64 provider.
[Backend requirements](https://docs.rs/basin/latest/basin/solver/trust_region_reflective/struct.TrustRegionReflective.html#backends)

<References :entries='["branch-coleman-li-1999", "more-1978"]' />
