<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import DoglegFigure from "#lib/benchmarks/DoglegFigure.vue";
</script>

# Trust-region Newton

A trust-region step uses the gradient and curvature to predict how much the
objective will decrease. When the prediction is poor, the solver shrinks the
region and tries a smaller step.

[API
reference](https://docs.rs/basin/latest/basin/solver/trust_region/struct.TrustRegion.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth scalar function or a nonlinear least-squares fit |
| Evaluations | `CostFunction`, `Gradient`, and `Hessian` or `HessianProduct` for Newton. `Residual` and `Jacobian` for Gauss–Newton. |
| Search | Local, from one starting point |
| Constraints | Unconstrained |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Use trust-region Newton when you can compute a Hessian or apply it to a
vector. The second option is useful when forming the matrix would be
expensive. For residual problems, the same driver can use a
[Gauss–Newton model](#least-squares-dogleg).

## How it works

A quadratic model can predict the effect of a small move well
and still give poor advice about a large one. The trust radius
$\Delta_k$ limits how far the solver will go on that prediction.
At $x_k$, let $g_k$ be the gradient and $B_k$ the curvature
matrix. We use both to predict the change in objective for a
step $p$ inside the radius.

$$
m_k(p)=g_k^\top p+\tfrac12 p^\top B_kp,\qquad
\|p\|_2\le\Delta_k.
$$

It compares the decrease in $f$ with the one predicted by the model,

$$
\rho_k=\frac{f(x_k)-f(x_k+p)}{-m_k(p)}.
$$

A poor ratio shrinks the radius. A good ratio can expand it when the step
reaches the boundary. Rejected trials reuse the model with a smaller radius.
See [Nocedal and Wright (2006), Chapter 4](#ref-nocedal-wright-2006).

| Strategy | Subproblem step |
| --- | --- |
| `Steihaug` | Truncated conjugate gradient. Stops at the boundary or follows a direction of nonpositive curvature to it. |
| `CauchyPoint` | Minimizes the model along the negative gradient within the radius. |
| `Dogleg` | Follows a piecewise linear path through the Cauchy and Newton steps. Uses the Cauchy step if Cholesky fails. |
| `MoreSorensen` | Uses an eigendecomposition and a secular solve, including the hard case where the gradient is orthogonal to the eigenspace of the smallest eigenvalue. |

See [Moré and Sorensen (1983)](#ref-more-sorensen-1983) for the last strategy.

## Example

This quadratic implements Hessian-vector products. `TrustRegion::matrix_free()`
uses them directly in Steihaug's method.

<<< ../../../../../../crates/basin/examples/solver_guides/trust_region_newton.rs

[View `trust_region_newton.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/trust_region_newton.rs)

## Practical considerations

If it is cheap to form and store the Hessian, start with
`TrustRegion::new()`, which uses Steihaug's method. If you can
apply the Hessian to a vector much more cheaply than you can build it,
use the matrix-free constructor. Both Steihaug and the Cauchy point
can find a step using only those products. Use `with_subproblem`
to choose a different strategy for the full-matrix case.

The radius measures ordinary Euclidean distance. If moving one
coordinate by $1$ is a much bigger change than moving another by
$1$, scale them before using a common radius.

### Least-squares dogleg

`TrustRegion::least_squares_with(Dogleg)` takes a residual problem. The
model is $\tfrac12\|r+Jp\|_2^2$, with curvature $J^\top J$. Dogleg takes a
Cauchy step if a rank-deficient Jacobian causes Cholesky to fail.
[Constructor example](https://docs.rs/basin/latest/basin/solver/trust_region/struct.TrustRegion.html#method.least_squares_with)

## Benchmarks

We compare Basin's trust-region methods with other implementations
on two kinds of problems. On Rosenbrock we use the exact Hessian.
For nonlinear regression we build the model from the residuals
and their Jacobian.

### Steihaug against argmin

We compare Basin and argmin on two- and 32-variable Rosenbrock
problems. Both use truncated conjugate gradient to find a step
inside the trust region.

### Dogleg against argmin

We use the same Rosenbrock problems to compare the Newton dogleg
implementations in Basin and argmin.

### Powell dogleg

We compare Basin and the dogleg crate on the NIST BoxBOD model,
using its first published starting point. The model describes a response approaching
an asymptote, $a(1-e^{-bt})$.

<DoglegFigure />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#steihaug-and-dogleg)
for the Rosenbrock comparisons and its
[Powell dogleg section](https://github.com/jolars/basin/blob/main/web/README.md#powell-dogleg)
for the BoxBOD fit.

## Implementation

In matrix-free mode, each retry can use more Hessian-vector products even
though the current point stays the same. Those calls have their own
`EvaluationKind::HessianProduct` counter. Use `run_with_solver` and
`radius()` to inspect the final radius.

<References :entries='["nocedal-wright-2006", "more-sorensen-1983"]' />
