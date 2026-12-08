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

  | Property    | Requirement                                                  |
  | ----------- | ------------------------------------------------------------ |
  | Objective   | A smooth sum of squared residuals, or an adapted robust loss |
  | Evaluations | `Residual` and `Jacobian`                                    |
  | Search      | Local, from one starting point                               |
  | Constraints | Box bounds only                                              |
  | Parameters  | All four dense backends, with `f32` or `f64`                 |

## When to use it

Use TRF for a small or medium dense fit, particularly when the Jacobian may be
rank deficient or you need to hold some parameters fixed. For sparse Jacobians,
see [bounded LM](../bounded-levenberg-marquardt/).

## How it works

If the gradient points toward a nearby bound, one coordinate may have very
little room to move while the rest can still take a long step. TRF works in
scaled coordinates so a single trust-region radius can account for the different
distances to the bounds.

For the objective $\tfrac12\|r(x)\|^2$, let $r$ and $J$ be the residuals and
Jacobian at $x$, with gradient $g = J^\top r$. Write $v_i$ for the distance to
the bound in direction $-g_i$, or $1$ if that side is unbounded or $g_i = 0$.
The scaling $D = \operatorname{diag}(\sqrt{v_i})$ converts a model step $h$ into
the actual step $p = Dh$. The diagonal term
$C = \operatorname{diag}(g_i\,\mathrm{d}v_i/\mathrm{d}x_i)$ accounts for how the
distances change with position. TRF uses the model

$$
  m(h) = (Dg)^\top h + \tfrac12\|JDh\|_2^2 + \tfrac12 h^\top C h,
  \qquad
  \|h\|_2 \le \Delta.
$$

The scaling limits movement toward nearby bounds. An SVD of the augmented model
lets Basin discard directions below the rank cutoff and compute a minimum-norm
step. If that step exceeds $\Delta$, the solver chooses a damping parameter to
put the step on the trust-region boundary.

If the resulting step meets a box face, Basin compares shortening the step,
reflecting it at that face, and following the scaled gradient. The trial that
wins this comparison is evaluated on the objective. The ratio of actual to
predicted reduction updates the radius. [Branch, Coleman, and Li
(1999)](#ref-branch-coleman-li-1999) · [Moré (1978)](#ref-more-1978)

## Example

The unconstrained fit is $(3,2)$. With the upper bound on the first coordinate,
the solution is $(2,2)$ and the cost is $1/2$.

<<<
../../../../../../crates/basin/examples/solver_guides/trust_region_reflective.rs

[View `trust_region_reflective.rs` on
GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/trust_region_reflective.rs)

## Practical considerations

If you know a parameter's value and want to hold it fixed, give it equal finite
bounds. For example, bounds of $2$ and $2$ keep the parameter at $2$ while the
solver fits the others. Basin removes that coordinate from the trust-region
model and moves the starting values of the remaining coordinates strictly inside
their intervals.

When you approximate the Jacobian by finite differences, use `BoundedFiniteDiff`
if your residual function is only defined inside the box. It keeps the probes
within the declared bounds.

## Benchmarks

In these benchmarks, we compare Basin TRF with rmpfit's bounded
Levenberg–Marquardt method. The first problem fits an exponential decay with an
offset, $a\exp(-bt) + c$. The second minimizes the sum of squares of $a^2 - 4$,
$b - a$, and $c - 3$. The interval $0.25 \le a \le 1$ prevents the first
residual from reaching zero.

<TrustRegionReflectiveFigure />

See the [benchmark
README](https://github.com/jolars/basin/blob/main/web/README.md#trust-region-reflective)
for details on the comparison.

## Implementation

Basin reuses the factorization when it retries a trial at a smaller radius. It
uses a backend's thin SVD when available and has a portable factorization. For a
dense fit with $m$ residuals and $n$ free parameters, storage grows as
$O(mn + n^2)$. Optional LAPACK SVD paths require a linked LP64 provider.
[Backend
requirements](https://docs.rs/basin/latest/basin/solver/trust_region_reflective/struct.TrustRegionReflective.html#backends)

<References :entries='["branch-coleman-li-1999", "more-1978"]' />
