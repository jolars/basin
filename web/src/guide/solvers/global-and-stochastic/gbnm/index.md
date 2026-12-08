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

Projecting a Nelder–Mead trial back into a box can put several
vertices on the same face. A small simplex may then reflect the
effect of projection. GBNM can build a new simplex nearby to see if
there is more room to improve, or start a search elsewhere. Each
local search uses the moves described in the
[Nelder–Mead guide](../../derivative-free/nelder-mead/).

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

The narrowest free interval sets the size of the first simplex.
If one coordinate spans $0.01$ and another spans $100$, the initial
moves can be very small in the wide coordinate. Scaling the
parameters to comparable ranges gives the simplex useful moves in
both directions.

The simplex size and cost tolerances help decide when to restart a
local search. Use an executor budget when you want to limit the time
or work spent across all the restarts.

## Implementation

`param()` and `cost()` describe the active local search, so they can get
worse after a restart. Keep the solver with `run_with_solver` to inspect
the restart locations and the current simplex.

<References :entries='["luersen-le-riche-2004"]' />
