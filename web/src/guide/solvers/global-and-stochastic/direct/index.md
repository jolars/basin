<script setup lang="ts">
    import DirectFigure from "#lib/benchmarks/DirectFigure.vue";
    import References from "#lib/docs/References.vue";
</script>

# DIRECT

DIRECT searches a finite box by dividing it into rectangles and evaluating
their centers. It refines promising rectangles while continuing to sample
large unexplored ones.

[API
reference](https://docs.rs/basin/latest/basin/solver/direct/struct.Direct.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function on a finite box |
| Evaluations | `CostFunction` |
| Search | Deterministic global partitioning |
| Constraints | A box-only declaration through `Constraints` |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Use DIRECT for a deterministic search when you know reasonable bounds and
want to explore more than one region. Partitions can grow quickly in many
dimensions. The method is due to
[Jones, Perttunen, and Stuckman (1993)](#ref-jones-perttunen-stuckman-1993).

## How it works

Suppose one rectangle is small but has a good value at its center,
while another is large and mostly unexplored. DIRECT can explore
both because it compares them across a range of possible slopes.
Basin first normalizes the free intervals to $[0,1]$. For rectangle
$j$ in that space, $f_j$ is the objective at the center and $d_j$ is
the distance from the center to a corner. A rectangle is a candidate
for subdivision if there is a slope $K>0$ for which

$$
f_j-Kd_j\le f_i-Kd_i\quad\text{for every }i,\qquad
f_j-Kd_j\le f_{\min}-\varepsilon |f_{\min}|.
$$

Small $K$ favors good observed values, and large $K$ favors bigger
rectangles. The lower convex hull of $(d_j,f_j)$ identifies candidates
across these slopes. For each selected rectangle, Basin samples along the
longest axes and trisects them, starting with the axis whose samples give
the best value.

## Example

Search a quartic with several local minima on $[-5,5]^2$. The initial point
provides the parameter shape. DIRECT starts at the midpoint of the box.

<<< ../../../../../../crates/basin/examples/solver_guides/direct.rs

[View `direct.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/direct.rs)

## Practical considerations

A wide interval gives the search a lot of physical ground to cover
on that coordinate, even though normalization initially treats all
intervals alike. For instance, if all plausible values are between
$0$ and $10$, using an upper bound of $1{,}000$ spends subdivisions on
a much larger region. Use the tightest bounds you can justify.

The executor checks an evaluation limit between subdivision sweeps.
A sweep can split several rectangles and spend several calls.

## Benchmarks

Here we compare Basin and NLopt on two six-dimensional problems,
Styblinski–Tang and a shifted Ackley function. Both have multiple
minima. We start each solver at the center of the same box, and the
shift puts the Ackley minimizer away from that center.

<DirectFigure />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#direct)
for details on the comparison.

## Implementation

`PointState` reports the best sampled center. Keep the solver with
`run_with_solver` to read `best_rectangle()`, which gives the incumbent's
normalized position, half-diagonal, and subdivision depths. Equal bounds
remove that coordinate from the partition.

<References :entries='["jones-perttunen-stuckman-1993"]' />
