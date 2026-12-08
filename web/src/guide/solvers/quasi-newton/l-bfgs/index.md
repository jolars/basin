<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
</script>

# L-BFGS

L-BFGS uses recent changes in the gradient to choose a search direction. This
helps when a steepest descent step would mostly move across a narrow valley in
the objective, leaving little progress along the valley itself.

[API
reference](https://docs.rs/basin/latest/basin/solver/lbfgs/struct.LimitedMemoryBfgs.html)

  | Property    | Requirement                                                        |
  | ----------- | ------------------------------------------------------------------ |
  | Objective   | A smooth scalar function                                           |
  | Evaluations | `CostFunction` and `Gradient`                                      |
  | Search      | Local, from one starting point                                     |
  | Constraints | Unconstrained. See [L-BFGS-B](../l-bfgs-b/) for boxes              |
  | Parameters  | Contiguous vectors on all four dense backends, with `f32` or `f64` |

## When to use it

[BFGS](../bfgs/) keeps a dense matrix that approximates the inverse Hessian.
With 10,000 parameters, that matrix alone has 100 million entries. L-BFGS
gets a search direction from a short history of vectors, which makes it a
good starting point for large, smooth problems when gradients are available.
If you also have box bounds, use [L-BFGS-B](../l-bfgs-b/).
[Liu and Nocedal (1989)](#ref-liu-nocedal-1989)

## How it works

Suppose the solver has just moved from $x_k$ to $x_{k+1}$. It records
the step $s_k$ and the change in gradient $y_k$.

$$
  s_k = x_{k+1} - x_k,\qquad y_k = \nabla f(x_{k+1}) - \nabla f(x_k).
$$

Together, these two vectors tell the solver how much the gradient changed
in response to a move. L-BFGS uses the most recent $m$ pairs to approximate
the inverse Hessian $H_k$ and search along $-H_k\nabla f(x_k)$. A pass
backward and then forward through the pairs applies the approximation
directly to the gradient without constructing the matrix.
[Nocedal and Wright (2006), Algorithm 7.4](#ref-nocedal-wright-2006)

Basin uses a Moré–Thuente line search to choose the step along this direction.
The search combines sufficient decrease with a strong Wolfe curvature condition.
[Moré and Thuente (1994)](#ref-more-thuente-1994)

## Example

L-BFGS needs the objective and its gradient. Here both are analytic, and the
minimum is at $(1,-2)$.

<<< ../../../../../../crates/basin/examples/solver_guides/lbfgs.rs

[View `lbfgs.rs` on
GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/lbfgs.rs)

## Practical considerations

Start with the default history of ten pairs. Each pair stores two vectors
the size of the parameter vector, and the solver works through the history
to compute every search direction. If memory is tight, try
`Lbfgs::new().with_m_capacity(5)`. That halves the storage for the history.

A longer history gives the direction more information about how the
objective curves. If you try increasing the capacity, compare the time
to reach the accuracy you need. The extra work of building each direction
can offset a reduction in the number of steps.

## Benchmarks

In these benchmarks, we compare Basin, argmin, and NLopt on the 100-variable
chained Rosenbrock function. The function couples neighboring coordinates
and has a narrow, curved valley leading to its minimum at $(1,\ldots,1)$.
We start all three solvers at $(-1.2,1,-1.2,1,\ldots)$ and give each room
to store ten curvature pairs.

<CompetitorFigure solver="lbfgs" problem="rosenbrock" />

See the [benchmark
README](https://github.com/jolars/basin/blob/main/web/README.md#competitors) for
details on the comparison.

## Implementation

Basin uses the Moré–Thuente search from MINPACK-2. You can pass another
line search to `Lbfgs::with_line_search` if you want to change how Basin
chooses the step length while keeping the L-BFGS direction.

<References
:entries='["liu-nocedal-1989", "nocedal-wright-2006", "more-thuente-1994"]' />
