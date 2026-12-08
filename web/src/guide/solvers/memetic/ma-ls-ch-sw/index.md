<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Solis–Wets chains

MA-LSCh-SW uses Solis–Wets steps to refine the members of a population.
A resumed chain carries forward the local step scale and directional bias.

[API reference](https://docs.rs/basin/latest/basin/solver/ma_ls_ch/struct.MaLsCh.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function with useful local refinement |
| Evaluations | `CostFunction`, plus the inner operator's requirements |
| Search | Persistent local-search chains within a steady-state GA |
| Constraints | SamplingBounds on an unconstrained objective |
| Parameters | All four dense backends with a compatible inner |

## When to use it

Use this variant when you want cheap local proposals in a problem large
enough that a covariance matrix would be expensive. See
[Molina, Lozano, and Herrera (2010)](#ref-molina-lozano-herrera-2010) for
its use on large-scale problems.

## How it works

After a round of genetic search, the [chain algorithm](../ma-ls-ch/)
chooses a member $x_i$ to refine. On the first visit, the distance
to its neighbors gives us a useful idea of what counts as a local
move. The new Solis–Wets chain sets its sampling standard deviation
to half the closest distance $\min_{j\ne i}\|x_i-x_j\|_2$, or uses
a fallback when that distance is unusable.

Within the segment, [Solis–Wets](../../derivative-free/solis-wets/) tests
a random forward step, then its reversal if needed. If the segment improves
the objective by enough, the population can resume the local search from
its adapted scale and bias. [Molina et al. (2010)](#ref-molina-et-al-2010)

## Example

Refine a seeded population on a sphere with Solis–Wets segments.

<<< ../../../../../../crates/basin/examples/solver_guides/ma_ls_ch_sw.rs

[View `ma_ls_ch_sw.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/ma_ls_ch_sw.rs)

## Practical considerations

The local proposals can step outside the initial sampling box.
Make sure the objective can be evaluated there. When a proposal
fails, Solis–Wets tests the reverse direction before the segment
can end. That final reversal can take it one evaluation past its
local allowance.

## Implementation

The chain stores a direction bias and scalar step scale. This lets the
local search use vector operations on the same backend as the global
population.

<References :entries='["molina-et-al-2010", "molina-lozano-herrera-2010"]' />
