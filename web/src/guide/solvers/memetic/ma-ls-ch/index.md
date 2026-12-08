<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Local-search chains

Local-search chains evolve a population and spend short local-search
segments on its promising members. When a segment makes enough progress,
the next segment can resume the same search.

[API reference](https://docs.rs/basin/latest/basin/solver/ma_ls_ch/struct.MaLsCh.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function with useful local refinement |
| Evaluations | `CostFunction`, plus the inner operator's requirements |
| Search | Persistent local-search chains within a steady-state GA |
| Constraints | SamplingBounds on an unconstrained objective |
| Parameters | All four dense backends with a compatible inner |

## When to use it

Splitting local search into segments lets you alternate refinement with
exploration. An inner solver that can resume can build on earlier work
in the same region. Basin provides [CMA-ES](../ma-ls-ch-cma/) and
[Solis–Wets](../ma-ls-ch-sw/) versions of this scheme.
[Molina et al. (2010)](#ref-molina-et-al-2010)

## How it works

Suppose a short local search has made progress on one population
member and you want to return to it later. The chain keeps the local
solver's state so it can pick up where it left off. After a round
of [steady-state genetic search](../../global-and-stochastic/ssga/),
Basin chooses the lowest-cost member that is new to local search or
improved enough in its last segment. If neither condition holds for
any member, it chooses the best in the population.

For a new chain at $x_i$, the initial scale is half the distance to the
nearest other member,

$$
s_i=\tfrac12\min_{j\ne i}\|x_i-x_j\|_2.
$$

Basin uses a fallback for a zero or unusable distance. It resumes existing
chains at their saved state and gives each segment an evaluation allowance.
An improvement updates the population member. A chain is retained if its
improvement reaches the threshold, and a member replaced by the genetic
search loses its old chain.

## Example

Search a sphere with a population and refine it in Solis–Wets segments.
The box sets the initial sampling region.

<<< ../../../../../../crates/basin/examples/solver_guides/ma_ls_ch.rs

[View `ma_ls_ch.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/ma_ls_ch.rs)

## Practical considerations

The bounds you provide through `SamplingBounds` tell the population
search where to draw its initial points. A local chain can move
outside that region, so its objective evaluations need to work
there as well. If you already have box bounds and want to use them
as sampling limits, `SamplingDomain` can reinterpret them that way.

Choose `with_nfrec` for the work you want between refinements and
`with_ls_intensity` for the work you want to spend once a local
chain starts or resumes.

## Implementation

The inner solver implements `ResumableInner`. Use `chain(i)` on the
retained outer solver to inspect a chain for a member in the current
population order. An exact checkpoint preserves the local solvers as well
as the population.

<References :entries='["molina-et-al-2010"]' />
