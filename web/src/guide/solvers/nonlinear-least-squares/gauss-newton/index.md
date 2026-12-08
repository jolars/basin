<script setup lang="ts">
    import GaussNewtonFigure from "#lib/benchmarks/GaussNewtonFigure.vue";
    import References from "#lib/docs/References.vue";
</script>

# Gauss–Newton

Gauss–Newton fits a linear approximation to the residuals and takes the
resulting least-squares step.

[API
reference](https://docs.rs/basin/latest/basin/solver/gauss_newton/struct.GaussNewton.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth sum of squared residuals, or an adapted robust loss |
| Evaluations | `Residual` and `Jacobian` |
| Search | Local, from one starting point |
| Constraints | Unconstrained |
| Parameters | All four dense backends, plus nalgebra-sparse and faer-sparse |

## When to use it

Gauss–Newton is a natural choice when the residuals are nearly linear around
your starting point and the Jacobian has full column rank. If the full step
can take you too far, try [Levenberg–Marquardt](../levenberg-marquardt/) or
[least-squares dogleg](../../trust-region/trust-region-newton/#least-squares-dogleg).
[Madsen, Nielsen, and Tingleff (2004), Section 3.1](#ref-madsen-nielsen-tingleff-2004)

## How it works

A nonlinear fit is often easier to think about as a succession of
linear fits. Around $x_k$, the Jacobian $J=J(x_k)$ tells you how a
small change $p$ affects each residual. Write $r=r(x_k)$ for the
current residuals, and approximate the new residuals by $r+Jp$.
This gives a linear least-squares problem for the step.

$$
\min_p \tfrac12\|r+Jp\|_2^2.
$$

Basin solves the normal equations $(J^\top J)p=-J^\top r$ by Cholesky and
takes the full step $x_{k+1}=x_k+p$. The Hessian approximation $J^\top J$
leaves out the second derivatives of the residuals.

## Example

These residuals are affine, so the linear model is exact. One full
Gauss–Newton step reaches the solution $(1,2)$.

<<< ../../../../../../crates/basin/examples/solver_guides/gauss_newton.rs

[View `gauss_newton.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/gauss_newton.rs)

## Practical considerations

Imagine two parameters whose effects on the residuals are almost
the same. Their Jacobian columns are nearly parallel, so the data
provide little information about which parameter should move.
Forming the normal equations squares the condition number of the
Jacobian and can make it harder to compute that step accurately.
Try [pivoted QR with damping](../levenberg-marquardt-qr/) when
this is a problem for a dense fit.

## Benchmarks

We compare full-step Gauss–Newton in Basin and argmin on two
least-squares problems. Rosenbrock gives us a synthetic problem
whose solution we know. The NIST Gauss1 regression problem is a
larger fit, and we use both of its published starting points.

<GaussNewtonFigure />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#gaussnewton)
for details on the comparison.

## Implementation

Basin supports nalgebra-sparse and faer-sparse Jacobians as well as dense
ones. The cost in `PointState` is half the residual sum of squares. Wrap the
problem in `RobustLeastSquares` to fit a robust loss.
[RobustLeastSquares API](https://docs.rs/basin/latest/basin/core/least_squares/struct.RobustLeastSquares.html)

<References :entries='["madsen-nielsen-tingleff-2004"]' />
