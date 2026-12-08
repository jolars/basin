<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
</script>

# L-BFGS

L-BFGS uses a few recent steps to estimate how the gradient varies with the
parameters. This gives it a quasi-Newton direction with memory that grows
linearly in the number of parameters.

[API
reference](https://docs.rs/basin/latest/basin/solver/lbfgs/struct.LimitedMemoryBfgs.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth scalar function |
| Evaluations | `CostFunction` and `Gradient` |
| Search | Local, from one starting point |
| Constraints | Unconstrained. See [L-BFGS-B](../l-bfgs-b/) for boxes |
| Parameters | Contiguous vectors on all four dense backends, with `f32` or `f64` |

## When to use it

For large problems, the inverse-Hessian approximation used by
[BFGS](../bfgs/) can be too large to store. The limited-memory form
keeps only a few recent steps. With box bounds, use
[L-BFGS-B](../l-bfgs-b/). [Liu and Nocedal (1989)](#ref-liu-nocedal-1989)

## How it works

After an accepted step, the solver forms a curvature pair

$$
s_k=x_{k+1}-x_k,\qquad
y_k=\nabla f(x_{k+1})-\nabla f(x_k).
$$

To compute $-H_k\nabla f(x_k)$, L-BFGS starts from a scaled identity and
applies the inverse BFGS updates implied by the most recent $m$ pairs. A
backward and a forward pass through the history give the matrix-vector
product without forming $H_k$.
See [Nocedal and Wright (2006), Algorithm 7.4](#ref-nocedal-wright-2006).

Basin uses a Moré–Thuente line search to choose the step along this direction.
The search combines sufficient decrease with a strong Wolfe curvature
condition. [Moré and Thuente (1994)](#ref-more-thuente-1994)

## Example

L-BFGS needs the objective and its gradient. Here both are analytic, and the
minimum is at $(1,-2)$.

<<< ../../../../../../crates/basin/examples/solver_guides/lbfgs.rs

[View `lbfgs.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/lbfgs.rs)

## Practical considerations

The default history holds ten pairs. `with_m_capacity` changes the memory
and work per step, both of which grow as $O(mn)$ for $n$ parameters.

## Benchmarks

Basin, argmin, and NLopt run L-BFGS on chained Rosenbrock from
$(-1.2,1,-1.2,1,\ldots)$. All three use a history of ten curvature pairs.

<CompetitorFigure solver="lbfgs" problem="rosenbrock" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

The default line search ports the MINPACK-2 routines `dcsrch` and `dcstep`.
To supply a different search, use `Lbfgs::with_line_search`.

<References
:entries='["liu-nocedal-1989", "nocedal-wright-2006", "more-thuente-1994"]' />
