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

When a local CMA-ES search has learned a promising direction,
starting it over would throw that information away. The
[chain algorithm](../ma-ls-ch/) can instead return to the same
distribution later. For a new chain at population member $x_i$,
start the mean at $x_i$ and set the scale to half the distance
to its closest neighbor,
$\sigma_i=\tfrac12\min_{j\ne i}\|x_i-x_j\|_2$. This gives the first
local samples a scale that reflects how crowded the population is
near that point. A fallback supplies the scale when the distance
cannot be used.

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

The sampling box defines the region for the population search.
A local Gaussian draw can fall outside it. Choose `with_inner_lambda`
with the local segment's allowance in mind. A large population spends
more evaluations on each distribution update, and the segment always
finishes its current generation before checking its allowance.

## Implementation

An active chain stores its own distribution. The local solver therefore
needs the dense covariance operations of CMA-ES in addition to the vector
operations used by the genetic search.

<References :entries='["molina-et-al-2010"]' />
