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

After a [CMA-ES](../../global-and-stochastic/cma-es/) generation, Basin
starts fresh local solves from the best $k$ members. Let $z$ be a local
solution and $m,\sigma,C$ the updated mean, scale, and covariance shape.
Basin forms the standardized displacement $y=(z-m)/\sigma$ and shortens
it if necessary,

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

The default is one refinement per generation. `with_k` sets how many
members to refine and `with_inner_max_iter` limits the work on each.
Increasing either spends more of the evaluation budget on the basins
already found.

## Implementation

Basin passes the current CMA scale to the inner solver as a starting
hint. Nelder–Mead uses it to size its initial simplex. Read
`selected_record()` for the best point across both searches.

<References :entries='["hansen-2011"]' />
