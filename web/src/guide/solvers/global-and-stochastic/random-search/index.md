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

With bounds $\ell$ and $u$, each proposal has coordinates
$x_i\sim\operatorname{Uniform}(\ell_i,u_i)$, drawn independently for the
free coordinates. A batch supplies $\lambda$ new points. Basin ranks them
together with the previous best and keeps the best $\lambda$ members.
The first batch and $k$ complete iterations use $\lambda(k+1)$ calls
to the objective.

## Example

Sample a quadratic on $[-5,5]^2$ whose minimum is at $(1,-2)$. The example
uses a fixed seed and compares the best value with an objective threshold.

<<< ../../../../../../crates/basin/examples/solver_guides/random_search.rs

[View `random_search.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/random_search.rs)

## Practical considerations

The box defines where the evaluations go. If useful values of a positive
parameter span several orders of magnitude, sampling uniformly on a log
scale can give more coverage at the smaller values. Set a budget for the
number of batches or objective evaluations you want to spend.

## Implementation

Use `PopulationProgress::from_population` to supply the initial batch.
Subsequent draws still cover the whole box. With the `parallel` feature,
`with_parallel_evaluation()` evaluates proposals in a batch concurrently.

<References :entries='["solis-wets-1981"]' />
