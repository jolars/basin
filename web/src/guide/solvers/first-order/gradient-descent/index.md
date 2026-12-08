<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
</script>

# Gradient descent

Gradient descent takes a step in the direction in which the objective decreases
fastest. Each step needs a gradient and a choice of step length.

[API
reference](https://docs.rs/basin/latest/basin/solver/gradient_descent/struct.GradientDescent.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth scalar function |
| Evaluations | `CostFunction` and `Gradient` |
| Search | Local, from one starting point |
| Constraints | Unconstrained. See [projected gradient descent](../projected-gradient-descent/) for boxes |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

A fixed step works well if you already know a useful scale. On a
long, narrow valley, the gradient can send you back and forth across
the valley while you make little progress along it. Directions from
[nonlinear conjugate gradient](../nonlinear-cg/) or
[L-BFGS](../../quasi-newton/l-bfgs/) can help in that case.

## How it works

Write $g_k = \nabla f(x_k)$ for the gradient at the current iterate. The
steepest descent direction in the Euclidean norm is $-g_k$, so the update is

$$
x_{k+1} = x_k - \alpha_k g_k.
$$

Basin can take a fixed $\alpha_k = \alpha$ or choose one by line search.
Backtracking, for example, reduces $\alpha_k$ until the objective decrease is
proportional to the step length and the squared gradient norm.
[Nocedal and Wright (2006)](#ref-nocedal-wright-2006) discuss both the direction
and the choice of step length.

With heavy-ball momentum, the next displacement also includes a fraction
$\beta$ of the previous one,

$$
v_{k+1} = \beta v_k - \alpha_k g_k, \qquad
x_{k+1} = x_k + v_{k+1}, \qquad v_0 = 0.
$$

This is [Polyak's method (1964)](#ref-polyak-1964) when the step length is fixed.

## Example

The quadratic below has its minimum at $(1,-2)$. A fixed step of $0.1$ works
well at this scale.

<<< ../../../../../../crates/basin/examples/solver_guides/gradient_descent.rs

[View `gradient_descent.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/gradient_descent.rs)

## Practical considerations

A line search is useful when one step size is hard to choose. Pass
`Backtracking::new()` to `GradientDescent::with_line_search` to start with
backtracking. With momentum and a line search, the search tests the step along
$-g_k$. Basin then adds the momentum term and evaluates the resulting point.

## Benchmarks

Basin and argmin use gradient descent with a Moré–Thuente line search
on chained Rosenbrock. Both start with alternating coordinates
$(-1.2,1,-1.2,1,\ldots)$.

<CompetitorFigure solver="gd" problem="rosenbrock" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

The objective and gradient in `FirstOrderState` belong to the same iterate.
For plain descent, Basin reuses both values when the line search has already
computed them for the accepted point.

<References :entries='["nocedal-wright-2006", "polyak-1964"]' />
