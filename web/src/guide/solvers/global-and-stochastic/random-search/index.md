<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Random search

Random search evaluates independent uniform draws from a finite box.
Basin retains the best point it has seen.

[API reference](https://docs.rs/basin/latest/basin/solver/random_search/struct.RandomSearch.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function |
| Evaluations | `CostFunction` |
| Search | Independent uniform sampling with an elite carried between batches |
| Constraints | A finite box declared through `Constraints` |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Random search is a baseline for problems where you can evaluate a large
number of candidates and have a useful box to sample from. Its proposals
are independent, which makes the batches straightforward to evaluate
concurrently. For random steps around a promising point, see
[Solis–Wets](../../derivative-free/solis-wets/).

## How it works

Imagine drawing a point uniformly from the box and keeping it whenever
it beats your best point so far. Basin does these comparisons one batch
at a time. If coordinate $i$ has bounds $\ell_i$ and $u_i$, each new
point draws that coordinate independently from
$\operatorname{Uniform}(\ell_i,u_i)$. A batch gives $\lambda$ new
points. Basin ranks them alongside the previous best and keeps the best
$\lambda$ members. Including the initial batch, $k$ complete iterations
require $\lambda(k+1)$ calls to the objective.

## Example

Sample a quadratic on $[-5,5]^2$ whose minimum is at $(1,-2)$. The example
uses a fixed seed and compares the best value with an objective threshold.

<<< ../../../../../../crates/basin/examples/solver_guides/random_search.rs

[View `random_search.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/random_search.rs)

## Practical considerations

Choose the sampling scale based on what a useful draw means for
your problem. If a positive parameter may be around $0.01$, $1$, or
$100$, a uniform draw in the original units spends most of its
effort on the larger values. Sampling its logarithm gives each
order of magnitude the same amount of attention. The batch size
then determines how many evaluations you spend before Basin
reports an updated population.

## Implementation

Use `PopulationProgress::from_population` to supply the initial batch.
Subsequent draws still cover the whole box. With the `parallel` feature,
`with_parallel_evaluation()` evaluates proposals in a batch concurrently.

<References :entries='["solis-wets-1981"]' />
