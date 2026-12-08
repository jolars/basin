<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Globalized bounded Nelder–Mead

Globalized bounded Nelder–Mead (GBNM) restarts simplex searches inside a
box. The restart mechanism uses previous start locations and possible local
minima to steer new searches toward less explored regions.

[API
reference](https://docs.rs/basin/latest/basin/solver/gbnm/struct.Gbnm.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function on a finite box |
| Evaluations | `CostFunction` |
| Search | Bounded local searches with seeded global restarts |
| Constraints | A box-only declaration through `Constraints` |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

GBNM is suited to small problems with several basins. The simplex
refines a solution within a basin and is cheap to store at low dimension.
[Luersen and Le Riche (2004)](#ref-luersen-le-riche-2004)

## How it works

Each local search starts with a regular simplex in the free coordinates
and uses the steps of [Nelder–Mead](../../derivative-free/nelder-mead/).
Basin projects trials into the box. A small or degenerate simplex can
trigger a test with a new simplex around the best vertex or a new search
elsewhere.

For a global restart, let $z_1,\ldots,z_m$ be the stored start locations
and possible minima. The solver draws candidate centers uniformly and
chooses the one with the lowest density under Gaussian kernels centered
at the $z_i$. The default kernel variance for coordinate $j$ is
$0.01(u_j-\ell_j)^2$. This gives preference to candidates farther from
visited regions.

## Example

Run a seeded search for the minimum of a sphere in a box. Use
`selected_record()` for the best point across all the local searches.

<<< ../../../../../../crates/basin/examples/solver_guides/gbnm.rs

[View `gbnm.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/gbnm.rs)

## Practical considerations

The first simplex edge is a fraction of the narrowest free interval.
Rescale the problem if one narrow interval would make every other
initial move too small. The simplex size and cost tolerances control when
to try a restart. Use an executor budget to limit the whole search.

## Implementation

`param()` and `cost()` describe the active local search, so they can get
worse after a restart. Keep the solver with `run_with_solver` to inspect
the restart locations and the current simplex.

<References :entries='["luersen-le-riche-2004"]' />
