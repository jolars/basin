<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Bounded CMA-ES with local search

Bounded CMA injection adds local refinement to
[bounded CMA-ES](../../global-and-stochastic/bounded-cma-es/). The refined
samples are ranked with the same boundary penalty as ordinary draws.

[API reference](https://docs.rs/basin/latest/basin/solver/bounded_cma_inject/struct.BoundedCmaInject.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function with useful local refinement |
| Evaluations | `CostFunction`, plus the inner operator's requirements |
| Search | Population search with fresh local polishing |
| Constraints | A box-only Constraints declaration |
| Parameters | All four dense backends with a compatible inner |

## When to use it

If a local solver can make quick progress from the stronger samples, it
can refine them before the next covariance update. A box-aware local
solver can use the same bounds as the population search.

## How it works

Suppose a promising sample lies near a face of the box and a local
solver can improve it. Basin starts that local search after the CMA
generation, selecting the best $k$ samples by their penalized
objectives. A local solution far from the mean could pull the next
generation away from the rest of the population. Basin shortens
that move in directions where the current distribution has little
spread. If $z$ is the local solution, $m$ the updated mean, and
$\Sigma=\sigma^2 C$ the covariance, the point before box repair is

$$
z' = m+\frac{z-m}{\max(1,\|\Sigma^{-1/2}(z-m)\|_2/c_y)}.
$$

Basin evaluates the box projection of $z'$ and adds the penalty for the
distance moved by projection. The resulting fitness contributes to
selection in the next generation. [Hansen (2011)](#ref-hansen-2011)

## Example

Refine a bounded CMA-ES population on a sphere. The objective here can
be evaluated outside the box, so the example can use an unconstrained
local solver through `RelaxedInner`.

<<< ../../../../../../crates/basin/examples/solver_guides/bounded_cma_inject.rs

[View `bounded_cma_inject.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/bounded_cma_inject.rs)

## Practical considerations

If your objective can only be evaluated inside the box, choose a
local solver such as L-BFGS-B that respects the same bounds. If the
bounds only matter for the point you report, `RelaxedInner` can
wrap an unconstrained local solver. Its trials can leave the box
before Basin repairs the result.

## Implementation

Published costs are the raw objective at the repaired points. The CMA
update uses the penalized ranking and the coordinates before repair.
`with_inner_diagnostics(true)` records the results of the local solves.

<References :entries='["hansen-2011"]' />
