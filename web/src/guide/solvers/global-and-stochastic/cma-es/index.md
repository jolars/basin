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

Suppose the best points in a population tend to lie in the same
direction from the center. We can move the next population that way,
and we can also spread it out in that direction to explore farther.
CMA-ES does both. At generation $k$ it samples from a Gaussian with
mean $m_k$ and covariance $\sigma_k^2 C_k$. If $x_{(i)}$ is the
sample with the $i$th-lowest objective, the new mean averages the
best $\mu$ points using positive weights $w_i$ that sum to one.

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

Choose the initial scale $\sigma$ for the distance worth exploring
around your starting point. If one parameter varies over tens of units
and another only over tenths, use `with_stds` to give them different
initial scales. With factor $s_i$ for coordinate $i$, its initial
standard deviation is $\sigma s_i$.

A larger population explores more points before changing the
distribution. When evaluations are expensive, count the whole
population and the extra evaluation at its mean when planning the
budget.

## Benchmarks

In these benchmarks, we compare Basin and the `cmaes` crate on a
rotated ellipsoid and the Ackley function. The ellipsoid has very
different curvatures along its principal axes, and those axes are
rotated away from the coordinates. Ackley gives the search several
local minima to explore. Both libraries use active covariance adaptation
and start with the same mean and scale.

<CompetitorFigure solver="cmaes" problem="rotated_ellipsoid" />

<CompetitorFigure solver="cmaes" problem="ackley" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

`param()` and `cost()` describe the evaluated mean. Use `selected_record()`
to retrieve the best evaluated point, which may come from the population.
Keep the solver through `run_with_solver` to inspect `distribution()`.

<References :entries='["hansen-2016"]' />
