<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Brent with derivatives

This variant of Brent's minimizer uses the first derivative to propose a
step toward a stationary point. The objective values still determine how
to narrow the interval.

[API
reference](https://docs.rs/basin/latest/basin/solver/brent_derivative/struct.BrentDerivative.html)

| Property | Requirement |
| --- | --- |
| Objective | A differentiable, deterministic scalar function |
| Evaluations | `CostFunction` and `Gradient` with a scalar derivative |
| Search | Local interval reduction, ideally on a unimodal function |
| Constraints | Scalar box bounds with finite `lower < upper` |
| Parameters | Scalar `f32` or `f64`, without optional features |

## When to use it

When the derivative is cheap, its sign and magnitude can guide trial
steps more directly than the sampled costs. If computing it would
dominate the cost of solving, use [Brent minimization](../brent/).

## How it works

A derivative tells us whether to look to the left or right of
a point for a lower value. With two derivatives we can do more.
Draw a line through $f'(x)$ and $f'(w)$, where $x$ is the best point
so far and $w$ is another sampled point. Its crossing of zero
gives a proposal for where the objective will level out.

$$
x_\mathrm{trial}=x-f'(x)\frac{x-w}{f'(x)-f'(w)}.
$$

Basin tries derivative interpolants from its recent samples. A step
must lie inside the interval, point downhill, and pass a size check.
If none passes, Basin takes a step halfway toward the endpoint indicated
by the sign of $-f'(x)$. The trial value then updates the interval.
This is the derivative-using companion to
[Brent (1973)](#ref-brent-1973) described in
[Press et al. (1992), Section 10.3](#ref-press-etal-1992).

## Example

The minimum of $x^3-3x$ on $[0,2]$ is at $1$. Supply the objective and
its scalar derivative $3x^2-3$.

<<< ../../../../../../crates/basin/examples/solver_guides/brent_derivative.rs

[View `brent_derivative.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/brent_derivative.rs)

## Practical considerations

Pick an interval that isolates the minimum you want. If you are
minimizing over a closed interval and the objective keeps
decreasing as you approach the upper bound, the best point is at
the bound even though the derivative there can be negative.
The interval search can narrow in on that point.

## Implementation

Basin requests the cost and derivative together. Override
`Gradient::cost_and_gradient` when the computations can share work.
`FirstOrderState` reports the most recent probe and its derivative.
The best evaluated point is available through `selected_record()`.

<References :entries='["brent-1973", "press-etal-1992"]' />
