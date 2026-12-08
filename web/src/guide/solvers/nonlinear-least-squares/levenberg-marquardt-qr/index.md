<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Levenberg–Marquardt QR

This variant of Levenberg–Marquardt uses column-pivoted QR to solve the
damped least-squares problem directly.

[API
reference](https://docs.rs/basin/latest/basin/solver/levenberg_marquardt/struct.LevenbergMarquardtQr.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth sum of squared residuals, or an adapted robust loss |
| Evaluations | `Residual` and `Jacobian` |
| Search | Local, from one starting point |
| Constraints | Unconstrained |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Use pivoted QR for dense fits in which the columns of the Jacobian are nearly
dependent. It avoids the loss of accuracy from forming normal equations.
For sparse Jacobians, use [Cholesky LM](../levenberg-marquardt/).

## How it works

The step is the same damped least-squares problem as in
[Levenberg–Marquardt](../levenberg-marquardt/). The difference is
how we solve it. If $r$ is the residual vector and $J$ its Jacobian,
the first group of rows below predicts the new residuals.
The second group penalizes the size of the step according to the
diagonal scaling $D$ and damping parameter $\mu$.

$$
\min_p\left\|
\begin{bmatrix} J \\ \sqrt{\mu}\,D^{1/2}\end{bmatrix}p
+
\begin{bmatrix} r \\ 0 \end{bmatrix}
\right\|_2^2.
$$

Basin factors $J$ with column pivoting, then incorporates the diagonal
regularization into the triangular solve. This lets it reuse the Jacobian
factorization when it changes $\mu$ at the same iterate. The default damping
strategy fits the step to a scaled trust radius. See
[Moré (1978)](#ref-more-1978) and
[Madsen, Nielsen, and Tingleff (2004), Section 3.2](#ref-madsen-nielsen-tingleff-2004).

## Example

Reuse the same residual problem as for Cholesky LM and select
`with_pivoted_qr()` on the solver.

<<< ../../../../../../crates/basin/examples/solver_guides/levenberg_marquardt_qr.rs

[View `levenberg_marquardt_qr.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/levenberg_marquardt_qr.rs)

## Implementation

The rank check is applied to the regularized, column-scaled system. When
that system is numerically singular, the damping strategy tries a larger
regularization. The QR factorization and diagonal update use the approach of
[MINPACK's `qrfac`](https://netlib.org/minpack/qrfac.f) and
[`qrsolv`](https://netlib.org/minpack/qrsolv.f).

<References :entries='["madsen-nielsen-tingleff-2004", "more-1978"]' />
