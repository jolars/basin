<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Steady-state genetic algorithm

The steady-state genetic algorithm (SSGA) combines and mutates real-valued
parameter vectors. A child can enter the population as soon as it improves
on the worst member.

[API reference](https://docs.rs/basin/latest/basin/solver/ssga/struct.Ssga.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function of continuous parameters |
| Evaluations | `CostFunction` |
| Search | Global population search with seeded crossover and mutation |
| Constraints | A finite box declared through `Constraints` |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Replacing one member at a time lets the search reuse a good child in
the very next mating event, even when it improves only on the current
worst member. This is the population search used by
[MA-LSCh-CMA](../../memetic/ma-ls-ch-cma/). [Molina et al. (2010), Section 4.4](#ref-molina-et-al-2010)

## How it works

If two parents are nearly identical, drawing a child between them
will usually keep the search in the same part of the box. Basin
chooses the first parent at random and picks the farthest from it
among a small pool of possible second parents. For coordinates
$a$ and $b$ from the parents, the child's coordinate is drawn
uniformly from the interval below. The parameter $\alpha$ controls
how far that interval extends beyond the two parents.

$$
[\min(a,b)-\alpha|a-b|,\ \max(a,b)+\alpha|a-b|]\cap[\ell,u].
$$

This is bounded BLX-$\alpha$ crossover. BGA mutation independently perturbs
each coordinate with a configured probability, using a mix of perturbation
sizes proportional to the coordinate's box width. Basin clamps mutations
to the box and replaces the current worst member if the child has lower
cost.

## Example

Evolve a population in $[-5,5]^2$ for a quadratic with solution $(1,-2)$.
The seed determines the initial population and subsequent draws.

<<< ../../../../../../crates/basin/examples/solver_guides/ssga.rs

[View `ssga.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/ssga.rs)

## Practical considerations

Parent selection uses ordinary distances in the supplied coordinates.
A parameter measured in thousands can dominate a parameter that varies
between zero and one. If both should contribute to the choice, scale them
to comparable ranges.

`with_blx_alpha` controls how far a child can begin beyond its
parents. `with_bga_range_fraction` controls mutation size relative to
the full interval, so it still sets the size of possible moves after
the population has gathered in a small region.

## Implementation

Basin evaluates children sequentially so that an accepted child can be a
parent for the next one. Use `PopulationProgress::from_population` to
supply starting members for this process.

<References :entries='["molina-et-al-2010"]' />
