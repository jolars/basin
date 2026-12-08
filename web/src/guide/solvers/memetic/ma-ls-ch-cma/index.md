<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# CMA-ES chains

MA-LSCh-CMA uses CMA-ES for the local segments of a population search.
Resuming a segment preserves the covariance the local search has learned.

[API reference](https://docs.rs/basin/latest/basin/solver/ma_ls_ch/struct.MaLsCh.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function with useful local refinement |
| Evaluations | `CostFunction`, plus the inner operator's requirements |
| Search | Persistent local-search chains within a steady-state GA |
| Constraints | SamplingBounds on an unconstrained objective |
| Parameters | All four dense backends with a compatible inner |

## When to use it

Try this variant when useful local moves depend on correlations between
parameters and a dense covariance matrix is affordable. For a local search
with linear storage, use [Solis–Wets chains](../ma-ls-ch-sw/).

## How it works

The [chain algorithm](../ma-ls-ch/) chooses a member for refinement after
a steady-state genetic search. A new local distribution at member $x_i$
starts with mean $x_i$ and scale
$\sigma_i=\tfrac12\min_{j\ne i}\|x_i-x_j\|_2$, with a fallback if the
distance is unusable.

A segment runs [CMA-ES](../../global-and-stochastic/cma-es/) for its
evaluation allowance and returns its best evaluated point. When the
objective improves by enough, later segments can continue from the same
covariance, scale, and random stream.
[Molina et al. (2010)](#ref-molina-et-al-2010)

## Example

Search a sphere using a steady-state population and local CMA-ES
segments.

<<< ../../../../../../crates/basin/examples/solver_guides/ma_ls_ch_cma.rs

[View `ma_ls_ch_cma.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/ma_ls_ch_cma.rs)

## Practical considerations

The sampling box covers the population search. The local Gaussian samples
can leave it. `with_inner_lambda` sets the local population size, and each
CMA generation completes before the segment checks its remaining allowance.

## Implementation

An active chain stores its own distribution. The local solver therefore
needs the dense covariance operations of CMA-ES in addition to the vector
operations used by the genetic search.

<References :entries='["molina-et-al-2010"]' />
