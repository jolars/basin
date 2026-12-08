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

Suppose you know the objective at three points near a minimum.
If the function looks roughly parabolic there, the bottom of the
parabola gives you a promising next trial. Basin fits
$q(t)=At^2+Bt+C$ to the sampled values. If the parabola opens
upward and its minimum $t=-B/(2A)$ gives a suitable move within
the interval, Basin tries that point. Otherwise it takes a
[golden-section step](../golden-section/) toward the larger side
of the interval. The new objective value tells it how to update
the interval and which samples to keep.
[Brent (1973), Chapter 5](#ref-brent-1973) and
[Press et al. (1992), Section 10.2](#ref-press-etal-1992)

## Example

Use `MinimumBracketer` to find an interval around the minimum of
$(x-2)^2$. Declare the two outer points as bounds and use the middle
point to start Brent's method.

<<< ../../../../../../crates/basin/examples/solver_guides/brent.rs

[View `brent.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/brent.rs)

## Practical considerations

If you already know the interval, declare its bounds on the
problem and pass a starting point inside it through `PointState`.
For example, if you know the objective decreases up to an upper
domain limit, supply that limit as the upper bound. Brent will
approach the boundary from inside the interval.

## Benchmarks

Here we compare Brent minimization in Basin and argmin on two
one-dimensional functions. We use $(x-2)^2$ for a quadratic and
$d^2(1+d+d^2)$, with $d=x-1.25$, for a quartic with a different
shape on either side of the minimum. The intervals and starting
points are the same in both libraries.

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#scalar-methods)
for details on the comparison.

## Implementation

The solver evaluates one initial point, then one new probe per completed
step. `PointState` reports the latest probe. Use `selected_record()`
to retrieve the lowest objective value and its point.

<References :entries='["brent-1973", "press-etal-1992"]' />
