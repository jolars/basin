<script setup lang="ts">
    import PsoFigure from "#lib/benchmarks/PsoFigure.vue";
    import References from "#lib/docs/References.vue";
</script>

# Global-best particle swarm optimization

Particle swarm optimization moves a population of points through a box.
Each particle remembers both its own best position and the best position
found by the swarm.

[API reference](https://docs.rs/basin/latest/basin/solver/global_best_pso/struct.GlobalBestPso.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function of continuous parameters |
| Evaluations | `CostFunction` |
| Search | Global population search with personal and shared memory |
| Constraints | A finite box declared through `Constraints` |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Try this method when you want a population search with inexpensive
proposals and a finite box. A swarm can explore in parallel while sharing
its most promising location. [Kennedy and Eberhart (1995)](#ref-kennedy-eberhart-1995)

## How it works

Write $x_i$ and $v_i$ for particle $i$'s position and velocity, $p_i$ for
its personal best, and $b$ for the swarm best. One generation proposes

$$
v_i'=\omega v_i+c_1 r_1\odot(p_i-x_i)+c_2 r_2\odot(b-x_i),
\qquad x_i'=x_i+v_i'.
$$

Here $\odot$ denotes coordinate-wise multiplication and the entries of
$r_1,r_2$ are independent uniform draws on $[0,1]$. The inertia $\omega$
carries motion forward. The other terms pull toward the remembered points.
Basin evaluates the new swarm before updating any bests, so every proposal
uses the previous generation's history. See
[Shi and Eberhart (1998)](#ref-shi-eberhart-1998) and
[Bratton and Kennedy (2007)](#ref-bratton-kennedy-2007).

## Example

Minimize a quadratic with solution $(1,-2)$ in a box. The empty
`PopulationProgress` asks Basin to sample the initial swarm.

<<< ../../../../../../crates/basin/examples/solver_guides/global_best_pso.rs

[View `global_best_pso.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/global_best_pso.rs)

## Practical considerations

When a coordinate crosses a bound, Basin clamps the position. The default
policy, `Absorb`, also zeros that velocity component. `Preserve` keeps it
and `Reflect { damping }` sends it back with a smaller or equal magnitude.
A velocity limit can cap the size of a trial displacement as a fraction of
the corresponding interval width.

## Benchmarks

Basin and argmin search a shifted Ackley function and a rotated
ellipsoid within a finite box. The two solvers share the initial
particle positions and velocities for each seed.

<PsoFigure />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#particle-swarm)
for details on the comparison.

## Implementation

`PopulationProgress` reports the best position found by the swarm. Use
`run_with_solver` to inspect the particle velocities and personal bests.
You can supply starting positions and velocities in the same order with
`PopulationProgress::from_population` and `with_initial_velocities`.

<References :entries='["kennedy-eberhart-1995", "shi-eberhart-1998", "bratton-kennedy-2007"]' />
