<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Bounded CMA-ES

Bounded CMA-ES learns a Gaussian distribution as in [CMA-ES](../cma-es/),
but evaluates samples after clipping them to a box. A penalty tells the
search how far a sample had to move to become feasible.

[API
reference](https://docs.rs/basin/latest/basin/solver/bounded_cma_es/struct.BoundedCmaEs.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function of continuous parameters |
| Evaluations | `CostFunction` and a complete box-only `Constraints` declaration |
| Search | Stochastic population search from an initial mean |
| Constraints | Box bounds, including unbounded coordinate sides |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Near a box face, many different samples can project to the same point.
The penalty gives those samples different rankings, helping the covariance
adapt while keeping every objective call inside the box.

## How it works

Several Gaussian draws can land beyond the same face and all get
clipped to the same point. Using only their objective values would
give the search no reason to favor the draw closest to the box.
Basin therefore adds a penalty when ranking the original draw
$x\sim\mathcal N(m,\sigma^2 C)$. It evaluates the objective only at
$\bar x=P_B(x)$, the projection onto the box $B$.

$$
f(\bar x)+\frac{1}{n}\sum_{i=1}^n\gamma_i(x_i-\bar x_i)^2.
$$

The unrepaired sample $x$ enters the mean and covariance updates. Basin
adapts the penalty weights $\gamma_i$ using recent objective spreads, the
coordinate variances, and violations of the bounds by the mean. See
[Hansen et al. (2009)](#ref-hansen-niederberger-guzzella-koumoutsakos-2009) and
[Hansen (2016)](#ref-hansen-2016).

## Example

The first coordinate is capped at $1$, moving the minimum from $(2,-1)$
to $(1,-1)$. The objective checks that each evaluation stays in the box.

<<< ../../../../../../crates/basin/examples/solver_guides/bounded_cma_es.rs

[View `bounded_cma_es.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/bounded_cma_es.rs)

## Practical considerations

Supply both bound vectors, using a signed infinity for an unbounded
side. Compare the initial spread with the width of each interval. If
an interval is one unit wide and the initial standard deviation is
ten units, many draws will land on an endpoint after clipping.
Use `with_stds` to bring the initial spread on that coordinate closer
to its useful range.

## Implementation

Published costs are the raw objective at the clipped points. Population
order follows penalized fitness, so the costs can appear out of order.
Use `genotypes()` and `penalized_costs()` on the retained solver to inspect
the unrepaired samples and their ranking.

<References
    :entries='["hansen-2016", "hansen-niederberger-guzzella-koumoutsakos-2009"]'
/>
