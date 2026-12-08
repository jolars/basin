<script setup lang="ts">
    import DifferentialEvolutionFigure from "#lib/benchmarks/DifferentialEvolutionFigure.vue";
    import References from "#lib/docs/References.vue";
</script>

# Differential evolution

Differential evolution uses differences between members of a population
to make proposals. As the population spreads out or contracts, the size of
those differences changes with it.

[API reference](https://docs.rs/basin/latest/basin/solver/de/struct.De.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function of continuous parameters |
| Evaluations | `CostFunction` |
| Search | Global population search, with seeded randomness |
| Constraints | A finite box declared through `Constraints` |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Try differential evolution for a continuous objective with several
attractive regions inside a finite box. The default mutation uses only
vector operations, so there is no covariance matrix to maintain.

## How it works

For a target $x_i$, the default mutation selects three distinct peers
$a,b,c$ and forms a donor

$$
v=a+F(b-c).
$$

Basin redraws donor coordinates outside the box uniformly within their
intervals. Binomial crossover then copies each coordinate from $v$ with
probability $\mathrm{CR}$ and takes it from $x_i$ otherwise. One randomly
chosen coordinate always comes from $v$. The resulting trial $u_i$
replaces $x_i$ if $f(u_i)\le f(x_i)$.

All donors come from the same population at the start of the generation.
This default combination is `DE/rand/1/bin`. Other rules choose a different
base, use more differences, or copy a consecutive segment in crossover.
[Storn and Price (1997)](#ref-storn-price-1997)

## Example

Search for $(1,-2)$ inside a finite box. An empty `PopulationProgress` asks
the solver to draw the initial population uniformly.

<<< ../../../../../../crates/basin/examples/solver_guides/de.rs

[View `de.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/de.rs)

## Practical considerations

A larger population covers more of the box at initialization and uses more
evaluations per generation. `with_pop_size` lets you adjust that trade-off.
`with_f` sets the mutation scale. With `with_dither`, one scale is drawn for
the whole generation.

## Benchmarks

Basin, optibo, and math-differential-evolution run `DE/rand/1/bin` on
bounded Rastrigin and Rosenbrock problems. Each comparison starts the
three solvers from the same population.

<DifferentialEvolutionFigure />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#differential-evolution)
for details on the comparison.

## Implementation

Use `PopulationProgress::from_population` to supply starting points.
The solver projects them into the box and evaluates them before the first
generation. With the `parallel` feature, `with_parallel_evaluation()`
can evaluate the generation's independent trials concurrently.

<References :entries='["storn-price-1997"]' />
