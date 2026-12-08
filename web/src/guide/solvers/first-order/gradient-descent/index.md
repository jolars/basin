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

Think of standing on a hillside and looking for the steepest way down.
At $x_k$, the gradient $g_k=\nabla f(x_k)$ points the other way, toward
the steepest increase. The solver reverses that direction and moves a
distance controlled by the step length $\alpha_k$.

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

If a fixed step makes the objective rise or sends the iterates back
and forth, try a line search. For example, pass `Backtracking::new()`
to `GradientDescent::with_line_search`. Backtracking tries a shorter
step when the decrease is too small for the distance traveled. This
costs extra objective evaluations but saves you from having to pick a
single step length that works everywhere.

If you also enable momentum, Basin tests the move along $-g_k$
before adding the momentum term. The point it evaluates after adding
momentum can differ from the point the search accepted.

## Benchmarks

In this benchmark, we compare Basin and argmin on chained Rosenbrock.
The function couples neighboring coordinates, creating a narrow valley
that makes the step length important. We start both solvers at
$(-1.2,1,-1.2,1,\ldots)$ and use a Moré–Thuente line search for both.

<CompetitorFigure solver="gd" problem="rosenbrock" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

The objective and gradient in `FirstOrderState` belong to the same iterate.
For plain descent, Basin reuses both values when the line search has already
computed them for the accepted point.

<References :entries='["nocedal-wright-2006", "polyak-1964"]' />
