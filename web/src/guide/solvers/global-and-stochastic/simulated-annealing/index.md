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

Think of a search that has reached a local minimum. If it only takes
downhill moves, a proposal that offers a way out can be rejected
because its first step goes uphill. Annealing sometimes accepts
those steps. From the current point $x$, propose a neighbor $y$.
The temperature $T$ sets the scale of the objective differences
the Metropolis rule is willing to accept.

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

Start with a proposal you can reverse just as easily as you can
make it. For a permutation, for instance, a uniformly chosen swap
has the same probability in both directions. This is the proposal
symmetry the Metropolis rule uses here.

Choose the initial temperature relative to the changes in objective
your proposals tend to make. At temperature $T$, a proposal that
raises the objective by $T$ is accepted about 37% of the time.
That gives you a scale for interpreting $T$ in the units of the
objective.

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
