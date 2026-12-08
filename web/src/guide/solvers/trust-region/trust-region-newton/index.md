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

At $x_k$ with gradient $g_k$ and curvature matrix $B_k$, the solver
approximately minimizes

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

`TrustRegion::new()` uses Steihaug with a full Hessian. Use
`with_subproblem` to choose another full-matrix strategy. The matrix-free
constructors accept Steihaug and the Cauchy point, since both need only
products with $B_k$. Scale parameters so that a Euclidean radius gives
meaningful steps on all coordinates.

### Least-squares dogleg

`TrustRegion::least_squares_with(Dogleg)` takes a residual problem. The
model is $\tfrac12\|r+Jp\|_2^2$, with curvature $J^\top J$. Dogleg takes a
Cauchy step if a rank-deficient Jacobian causes Cholesky to fail.
[Constructor example](https://docs.rs/basin/latest/basin/solver/trust_region/struct.TrustRegion.html#method.least_squares_with)

## Benchmarks

These comparisons use exact Hessians for Rosenbrock and a Gauss–Newton
model for a nonlinear regression problem.

### Steihaug against argmin

Basin and argmin use truncated conjugate gradient on two- and
32-variable Rosenbrock problems, with analytic gradients and Hessians.

### Dogleg against argmin

The two implementations use Newton dogleg on the same pair of
Rosenbrock problems.

### Powell dogleg

Basin and the dogleg crate fit the NIST BoxBOD model from its first
published starting point. The model describes a response approaching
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
