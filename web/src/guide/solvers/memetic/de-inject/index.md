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

Once a differential evolution generation is over, some members may
be close enough to a good solution for a local solver to help.
Basin starts fresh local searches from the best $k$ members. If
one of them starts at $x_i$ and returns $z_i$, Basin projects $z_i$
onto the box $B$ and evaluates it there. It replaces the original
member only when the projected result improves its objective.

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

Choose a bounded local solver if the objective requires feasible
inputs. If it is also defined outside the box, `RelaxedInner` lets
you use an unconstrained solver and Basin projects the result before
it compares costs.

If the refinements use most of your evaluation budget, increase
`with_refine_every` to run them less often or reduce `with_ls_intensity`
to make each one shorter. That leaves more calls for the population
to explore.

## Implementation

Basin reevaluates each projected refinement before comparing it with its
source. The local solver's work and the reevaluation both count toward the
executor's evaluation budget, which is checked after the outer iteration.

<References :entries='["noman-iba-2008"]' />
