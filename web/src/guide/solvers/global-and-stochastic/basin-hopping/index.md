<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Basin-hopping

Basin-hopping runs a local minimization after each random perturbation.
The outer search compares the minima reached by those solves, which lets
it move between basins without tracing the path in between.

[API
reference](https://docs.rs/basin/latest/basin/solver/basin_hopping/struct.BasinHopping.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function with useful local minimizations |
| Evaluations | `CostFunction`, plus the chosen inner solver's requirements |
| Search | A stochastic walk between locally minimized points |
| Constraints | Determined by the inner solver and perturbation strategy |
| Parameters | Intersection of inner-solver and step-strategy support |

## When to use it

Use basin-hopping when a local solver is effective within a basin but
different starting points lead to different minima. A hop costs a local
solve, so it helps if that inner problem is affordable.
[Wales and Doye (1997)](#ref-wales-doye-1997)

## How it works

Let $L(z)$ be the point returned by the local solver started at $z$.
Basin first sets $x=L(x_0)$. A hop draws a displacement $e$ and runs
another local solve to get $y=L(x+e)$. With temperature $T$, the default
probability of moving from $x$ to $y$ is

$$
\min\left(1,\exp\left(-\frac{f(y)-f(x)}{T}\right)\right).
$$

The default displacement samples each coordinate uniformly from an
interval centered at zero. Basin adapts the width using the fraction of
hops accepted so far. The temperature stays fixed.

## Example

Use Nelder–Mead for the inner solves on a two-dimensional Ackley function.
The outer perturbations start new local searches in other regions.

<<< ../../../../../../crates/basin/examples/solver_guides/basin_hopping.rs

[View `basin_hopping.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/basin_hopping.rs)

## Practical considerations

Match the displacement to the distance between basins and the temperature
to differences between minimized costs. For a bounded problem, use a
perturbation or an inner solver that handles the box. The acceptance test
runs after the local solve.

## Implementation

Initialization uses one local solve, and each outer iteration can use
another full inner segment before evaluation limits are checked. The
executor counts the work done by the inner solver. Read
`selected_record()` for the best point across the walk, which can differ
from the current accepted point.

<References :entries='["wales-doye-1997"]' />
