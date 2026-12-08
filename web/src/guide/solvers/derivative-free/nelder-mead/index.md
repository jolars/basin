<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
</script>

# Nelder–Mead

Nelder–Mead moves a simplex through parameter space using objective values
at its vertices. Its basic move sends the worst vertex through the center of
the others.

[API
reference](https://docs.rs/basin/latest/basin/solver/nelder_mead/struct.NelderMead.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function |
| Evaluations | `CostFunction` |
| Search | Local, from an initial simplex or one starting point |
| Constraints | Unconstrained by default, with a projected variant for box bounds |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Use Nelder–Mead for small problems where derivatives are hard to obtain. The
simplex uses $n+1$ vertices in $n$ dimensions, so storage grows quadratically.
For a smooth objective with expensive evaluations, compare the interpolation
model in [NEWUOA](../newuoa/).

## How it works

Order the vertices by objective value, let $x_w$ be the worst, and let $c$
be the centroid of the other $n$ vertices. The first trial is the reflection

$$
x_r=c+\alpha(c-x_w).
$$

An especially good reflection can lead to an expansion farther along the
same line. A poor reflection leads to a contraction toward $c$. If
contraction fails, the solver shrinks the simplex toward its best vertex.
[Nelder and Mead (1965)](#ref-nelder-mead-1965)

Basin tracks both the width of the simplex and the spread of its objective
values. See [Lagarias et al. (1998)](#ref-lagarias-et-al-1998) for an analysis
of the method in low dimensions.

## Example

Start from a simplex built around one point and minimize a quadratic whose
solution is $(1,-2)$.

<<< ../../../../../../crates/basin/examples/solver_guides/nelder_mead_quadratic.rs

[View `nelder_mead_quadratic.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/nelder_mead_quadratic.rs)

## Practical considerations

`Executor::from_start` builds the simplex one coordinate at a time. It
perturbs a nonzero coordinate by $5\%$ and replaces a zero coordinate with
$0.00025$. For parameters whose units make those displacements too small or
large, construct the vertices with `SimplexProgress::from_simplex`.
`NelderMead::adaptive()` chooses coefficients based on the dimension.
[Gao and Han (2012)](#ref-gao-han-2012)

## Benchmarks

Basin, argmin, gomez, and NLopt run Nelder–Mead on chained Rosenbrock.
Basin and argmin start with the same simplex. Gomez and NLopt build
theirs around the same starting point.

<CompetitorFigure solver="nm" problem="rosenbrock" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

`NelderMead::new().projected()` clamps all evaluated vertices to the
declared box. This can put several vertices on the same face and flatten the
simplex. Use `SimplexProgress::evaluated_vertices()` to inspect its shape and
the associated values.

<References :entries='["nelder-mead-1965", "lagarias-et-al-1998", "gao-han-2012"]' />
