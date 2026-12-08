<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Brent minimization

Brent's minimizer uses a parabola to choose promising trial points.
It can fall back to a golden-section step when the interpolation is
poorly determined or would go too far.

[API
reference](https://docs.rs/basin/latest/basin/solver/brent/struct.Brent.html)

| Property | Requirement |
| --- | --- |
| Objective | A deterministic scalar function |
| Evaluations | `CostFunction` |
| Search | Local interval reduction, ideally on a unimodal function |
| Constraints | Scalar box bounds with finite `lower < upper` |
| Parameters | Scalar `f32` or `f64`, without optional features |

## When to use it

Use Brent when you can give it a finite interval around a minimum and
have only objective values. If an inexpensive first derivative is
available, try [Brent with derivatives](../brent-derivative/).

## How it works

Basin retains the best point and two other samples. Given three useful
points, it fits a quadratic $q(t)=At^2+Bt+C$ to the sampled values.
If $A>0$ and the minimizer $t=-B/(2A)$ gives a suitable step inside
the interval, the solver tries it. Otherwise, it takes a
[golden-section step](../golden-section/) toward the larger side of the
interval. The new objective value updates the interval and sample history.
See [Brent (1973), Chapter 5](#ref-brent-1973) and
[Press et al. (1992), Section 10.2](#ref-press-etal-1992).

## Example

Use `MinimumBracketer` to find an interval around the minimum of
$(x-2)^2$. Declare the two outer points as bounds and use the middle
point to start Brent's method.

<<< ../../../../../../crates/basin/examples/solver_guides/brent.rs

[View `brent.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/brent.rs)

## Practical considerations

If you already know the interval, declare its bounds on the problem and
pass an interior seed in `PointState`. You can also supply a monotone
interval directly when the minimum is on its boundary.

## Benchmarks

Basin and argmin minimize the quadratic $(x-2)^2$ and the quartic
$d^2(1+d+d^2)$ with $d=x-1.25$. Both use Brent's method with the same
search intervals and starting points.

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#scalar-methods)
for details on the comparison.

## Implementation

The solver evaluates one initial point, then one new probe per completed
step. `PointState` reports the latest probe. Use `selected_record()`
to retrieve the lowest objective value and its point.

<References :entries='["brent-1973", "press-etal-1992"]' />
