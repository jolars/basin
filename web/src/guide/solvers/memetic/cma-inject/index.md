<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# CMA-ES with local search

CMA injection runs a local solver on promising members of a CMA-ES
population. The refined points can influence the next update of the search
distribution.

[API reference](https://docs.rs/basin/latest/basin/solver/cma_inject/struct.CmaInject.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function with useful local refinement |
| Evaluations | `CostFunction`, plus the inner operator's requirements |
| Search | Population search with fresh local polishing |
| Constraints | Unconstrained search |
| Parameters | All four dense backends with a compatible inner |

## When to use it

Use this combination when a local solver can improve an approximate
solution more cheaply than further Gaussian samples. For problems with
box constraints, use [bounded CMA injection](../bounded-cma-inject/).

## How it works

A point drawn by [CMA-ES](../../global-and-stochastic/cma-es/) may
land in a good region without being the best point in that region.
After a generation, Basin starts a local solve from each of the
best $k$ samples. To bring a local result $z$ back into the population,
we first measure its distance from the updated mean $m$ in units of
the current distribution's scale $\sigma$ and shape $C$.
The standardized move $y=(z-m)/\sigma$ is shortened if it is too far
from that distribution.

$$
y' = \frac{y}{\max(1,\|C^{-1/2}y\|_2/c_y)}.
$$

It reevaluates $m+\sigma y'$ and puts it into the population. Bounding
the displacement in the current covariance geometry keeps a faraway
local solution from pulling the distribution too abruptly.
[Hansen (2011)](#ref-hansen-2011)

## Example

Use Nelder–Mead to refine members of a seeded CMA-ES search on a sphere.

<<< ../../../../../../crates/basin/examples/solver_guides/cma_inject.rs

[View `cma_inject.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/cma_inject.rs)

## Practical considerations

Start by refining one member per generation, the default. Increase
`with_k` if you want to refine more members, or `with_inner_max_iter`
if the promising members need longer local solves. Either change
spends calls that would otherwise be available for later generations.
If each local solve is expensive, start by keeping both settings small.

## Implementation

Basin passes the current CMA scale to the inner solver as a starting
hint. Nelder–Mead uses it to size its initial simplex. Read
`selected_record()` for the best point across both searches.

<References :entries='["hansen-2011"]' />
