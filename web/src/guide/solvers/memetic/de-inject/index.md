<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Differential evolution with local search

Differential evolution with local search refines selected population
members using a second solver. It keeps a refinement if the resulting
point improves on the original member.

[API reference](https://docs.rs/basin/latest/basin/solver/de_inject/struct.DeInject.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function with useful local refinement |
| Evaluations | `CostFunction`, plus the inner operator's requirements |
| Search | Population search with fresh local polishing |
| Constraints | A box-only Constraints declaration |
| Parameters | All four dense backends with a compatible inner |

## When to use it

Use this wrapper when differential evolution finds useful basins but
progress inside them is expensive. Local search can make better use of
the remaining evaluations once a promising point is available.

## How it works

After a generation of [differential evolution](../../global-and-stochastic/de/),
Basin runs a fresh local solve from each of the best $k$ members. Let $x_i$
be one of these members and $z_i$ the point returned by the inner solver.
For the box $B$, the replacement rule is

$$
x_i \leftarrow P_B(z_i)
\qquad\text{if}\qquad f(P_B(z_i))< f(x_i).
$$

The next generation uses the revised population. Basin refines every
generation by default, or at the interval set by `with_refine_every`.
[Noman and Iba (2008)](#ref-noman-iba-2008)

## Example

Search a bounded sphere with differential evolution and use Nelder–Mead
to refine the best candidates.

<<< ../../../../../../crates/basin/examples/solver_guides/de_inject.rs

[View `de_inject.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/de_inject.rs)

## Practical considerations

Use a bounded inner solver if local evaluations must stay inside the box.
`RelaxedInner` allows an unconstrained inner solver on objectives that can
also be evaluated outside. Adjust `with_refine_every` or
`with_ls_intensity` if you want to reserve more of the budget for the
population search.

## Implementation

Basin reevaluates each projected refinement before comparing it with its
source. The local solver's work and the reevaluation both count toward the
executor's evaluation budget, which is checked after the outer iteration.

<References :entries='["noman-iba-2008"]' />
