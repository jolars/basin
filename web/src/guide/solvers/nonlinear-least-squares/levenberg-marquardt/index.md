<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
</script>

# Levenberg–Marquardt

Levenberg–Marquardt (LM) damps the Gauss–Newton step when the linearized
residuals suggest a step larger than the local model can support.

[API
reference](https://docs.rs/basin/latest/basin/solver/levenberg_marquardt/struct.LevenbergMarquardt.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth sum of squared residuals, or an adapted robust loss |
| Evaluations | `Residual` and `Jacobian` |
| Search | Local, from one starting point |
| Constraints | Unconstrained |
| Parameters | All four dense backends, plus nalgebra-sparse and faer-sparse |

## When to use it

Start here for an unconstrained nonlinear least-squares fit with a Jacobian.
Use [the pivoted QR variant](../levenberg-marquardt-qr/) when a dense Jacobian
has nearly dependent columns. For box bounds, see
[bounded LM](../bounded-levenberg-marquardt/) or
[trust-region reflective](../trust-region-reflective/).

## How it works

A Gauss–Newton step can look good in the linear model and still
travel too far for that model to be reliable. LM adds a penalty
for a large step. With residuals $r$ and Jacobian $J$ at the current
point, it balances the predicted residual sum of squares against
the size of the move $p$.

$$
\min_p \left\{
\tfrac12\|r+Jp\|_2^2 + \tfrac{\mu}{2}p^\top Dp
\right\},
$$

where $D$ is a diagonal scaling based on the squared column norms of $J$.
Basin retains the largest value seen for each column. The solution satisfies
$(J^\top J+\mu D)p=-J^\top r$. A larger $\mu$ makes the step shorter in the
scaled coordinates. [Marquardt (1963)](#ref-marquardt-1963)

By default Basin chooses $\mu$ so that $\sqrt{p^\top Dp}$ fits within a
trust-region radius. If the undamped step fits, Basin uses it. The ratio of
actual to predicted reduction determines whether to accept the trial and how
to update the radius. Basin reuses the linear model when it retries a step.
[Moré (1978)](#ref-more-1978)

## Example

Define the residuals and Jacobian for an affine fit. The solver derives the
objective from the residuals.

<<< ../../../../../../crates/basin/examples/solver_guides/levenberg_marquardt.rs

[View `levenberg_marquardt.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/levenberg_marquardt.rs)

## Practical considerations

Start with the default trust-region damping. If the first trials
move much farther than seems useful for your fit, you can reduce
the initial radius factor with `with_initial_step_bound`. The
solver still adapts the radius as it learns how well its model
predicts improvement.

`LmDamping::Nielsen` adjusts the damping parameter directly as
trials succeed or fail. If you choose this strategy, tune its
initial damping with `with_tau`.
[Nielsen (1999)](#ref-nielsen-1999) and
[Madsen, Nielsen, and Tingleff (2004), Section 3.2](#ref-madsen-nielsen-tingleff-2004)

## Benchmarks

Here we compare Basin and the `levenberg-marquardt` crate on a
joint fit of 16 exponential curves. Each curve has its own
amplitude and decay rate, so the solver estimates 32 parameters
in one fit. Both implementations use a dense Jacobian and solve
the damped least-squares problem with pivoted QR.

<CompetitorFigure solver="lm" problem="exp_fit" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

The default variant solves the damped system by Cholesky. With
nalgebra-sparse or faer-sparse Jacobians, the sparsity pattern of $J^\top J$
must contain every diagonal entry so Basin can add the damping. Use
`RobustLeastSquares` when you want to fit a robust loss.
[RobustLeastSquares API](https://docs.rs/basin/latest/basin/core/least_squares/struct.RobustLeastSquares.html)

<References
:entries='["marquardt-1963", "more-1978", "nielsen-1999", "madsen-nielsen-tingleff-2004"]'
/>
