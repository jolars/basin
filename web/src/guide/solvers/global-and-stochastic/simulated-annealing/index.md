<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Simulated annealing

Simulated annealing starts from a point and proposes random changes.
It can accept uphill moves, with a temperature that controls how often
it does so.

[API
reference](https://docs.rs/basin/latest/basin/solver/simulated_annealing/struct.SimulatedAnnealing.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function |
| Evaluations | `CostFunction` and a `Neighbor` proposal |
| Search | One seeded chain with uphill acceptance |
| Constraints | Unconstrained |
| Parameters | Any cloneable type, including all four dense backends |

## When to use it

Use annealing when you can define useful neighbor moves, especially for
discrete parameters or objectives with barriers between good solutions.
The same solver can work with vectors, permutations, or other cloneable
parameter types. [Kirkpatrick, Gelatt, and Vecchi (1983)](#ref-kirkpatrick-gelatt-vecchi-1983)

## How it works

From the current $x$, propose a neighbor $y$. At temperature $T$,
the Metropolis rule accepts the move with probability

$$
\min\left(1,\exp\left(-\frac{f(y)-f(x)}{T}\right)\right).
$$

Decreasing $T$ makes uphill moves less likely. For geometric cooling,
$T_j=T_0\alpha^j$ with $0<\alpha<1$. Basin also offers reciprocal and
logarithmic schedules. Each temperature can be held for several proposals,
and reannealing can restart the schedule at $T_0$.
[Metropolis et al. (1953)](#ref-metropolis-1953) ·
[Hajek (1988)](#ref-hajek-1988)

## Example

Minimize a sphere from $(3,-4)$ using symmetric uniform perturbations.
The size of the perturbations shrinks with the square root of the temperature.

<<< ../../../../../../crates/basin/examples/solver_guides/simulated_annealing.rs

[View `simulated_annealing.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/simulated_annealing.rs)

## Practical considerations

Choose a neighbor with symmetric forward and reverse probabilities for
the Metropolis rule. For example, choose a pair of positions uniformly
and swap them. Set the temperature relative to the objective changes made
by typical proposals. Multiplying the objective by a positive constant
calls for the same rescaling of the temperature if you want to keep those
acceptance probabilities.

## Implementation

`ProposalState` tracks the current position and the best accepted point
separately. Read `selected_record()` when you want the best point.
If you capture mutable state in a custom neighbor, cloning the neighbor
should give each fresh chain its own state.

<References
    :entries='[
        "metropolis-1953",
        "kirkpatrick-gelatt-vecchi-1983",
        "hajek-1988",
    ]'
/>
