<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
</script>

# CMA-ES

CMA-ES learns where to sample by ranking points drawn from a Gaussian.
It adapts the center, overall scale, and correlations of that distribution.

[API
reference](https://docs.rs/basin/latest/basin/solver/cma_es/struct.CmaEs.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function of continuous parameters |
| Evaluations | `CostFunction` |
| Search | Stochastic population search from an initial mean |
| Constraints | Unconstrained |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

The covariance is useful when promising directions run obliquely to
the axes. It is also the most expensive part of the method in high
dimensions because Basin stores and factors a dense matrix. For a finite
box, see [bounded CMA-ES](../bounded-cma-es/).

## How it works

At generation $k$, CMA-ES draws a population from
$\mathcal N(m_k,\sigma_k^2 C_k)$. Let $x_{(i)}$ be the sample with the
$i$th-lowest objective. With positive weights $w_i$ that sum to one over
the best $\mu$ samples, the next mean is

$$
m_{k+1}=\sum_{i=1}^{\mu}w_i x_{(i)}.
$$

Two running averages of the mean's motion, called evolution paths, guide
changes to the scale $\sigma_k$ and covariance shape $C_k$. For example, a
long path compared with the motion expected from random steps prompts an
increase in scale. The active covariance update uses both favorable
directions and negative weights for poorly ranked samples.
[Hansen (2016)](#ref-hansen-2016)

## Example

The sphere objective is minimized at the origin. Begin with a mean whose
five coordinates are all $1$.

<<< ../../../../../../crates/basin/examples/solver_guides/cma_es.rs

[View `cma_es.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/cma_es.rs)

## Practical considerations

Choose $\sigma$ for the region you want to explore around the initial mean.
Use `with_stds` when different coordinates need different scales. The
initial standard deviation of coordinate $i$ is then $\sigma\,s_i$, where
$s_i$ is the supplied factor. Each generation evaluates the full population
and its mean. A generation or evaluation limit is a natural way to allocate
work.

## Benchmarks

Basin and the `cmaes` crate run active CMA-ES on two problems with the
same initial mean and scale. The rotated ellipsoid tests a quadratic
with widely varying curvature. Ackley adds many local minima.

<CompetitorFigure solver="cmaes" problem="rotated_ellipsoid" />

<CompetitorFigure solver="cmaes" problem="ackley" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

`param()` and `cost()` describe the evaluated mean. Use `selected_record()`
to retrieve the best evaluated point, which may come from the population.
Keep the solver through `run_with_solver` to inspect `distribution()`.

<References :entries='["hansen-2016"]' />
