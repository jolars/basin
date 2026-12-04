<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
    import { COMPETITOR_BENCHMARKS as data } from "#lib/data/competitors.ts";
</script>

# BFGS

BFGS is a local optimizer for smooth functions when you can compute a gradient.
It builds a dense approximation to the inverse Hessian from changes in the
gradient, using that model to scale and combine search directions. You do not
need to supply a Hessian, but storing the model requires memory proportional to
the square of the number of parameters.

[API
reference](https://docs.rs/basin/latest/basin/solver/bfgs/struct.Bfgs.html)

  | Property    | Requirement                                              |
  | ----------- | -------------------------------------------------------- |
  | Objective   | A smooth scalar function                                 |
  | Evaluations | `CostFunction` and `Gradient`                            |
  | Search      | Local, from one starting point                           |
  | Constraints | Unconstrained; use [L-BFGS-B](../l-bfgs-b/) for box bounds |
  | Parameters  | All four dense backends, with `f32` or `f64`             |

## When to use it

Consider BFGS when gradients are available and a dense inverse-Hessian
approximation fits comfortably in memory. It can use curvature information to
make more progress per iteration than steepest descent. The method and its
line-search requirements are described in [Nocedal and Wright
(2006)](#ref-nocedal-wright-2006), Chapter 6.

For a larger problem, [L-BFGS](../l-bfgs/) retains a short history of curvature
pairs instead of a dense matrix. If you can supply useful Hessian-vector
products, compare [trust-region Newton](../../trust-region/trust-region-newton/).
For objectives expressed through residuals and a Jacobian, consider the methods
in the [nonlinear least-squares benchmarks](../../../benchmarks/least-squares/).

BFGS follows local descent directions, so its starting point matters. Noisy or
nonsmooth gradients can also make its curvature model unreliable. Compare
the methods in the [derivative-free
benchmarks](../../../benchmarks/derivative-free-and-global/) when a reliable
gradient is unavailable.

## How it works

Each iteration multiplies the negative gradient by the current inverse-Hessian
approximation to obtain a search direction. A line search then chooses how far
to move along it. Basin uses a
[strong Wolfe line search](https://docs.rs/basin/latest/basin/line_search/wolfe/struct.Wolfe.html)
by default, seeking sufficient decrease and a curvature condition. One solver
iteration can therefore require several objective and gradient evaluations.

After an accepted step, BFGS compares the change in parameters with the change
in gradient. A rank-two update adjusts the model to match this new curvature
information while preserving symmetry. With positive curvature and a positive
definite initial model, the update preserves positive definiteness, making the
next direction a descent direction in exact arithmetic.

Basin starts with the identity matrix and rescales it immediately before the
first accepted curvature update. Updates that fail the curvature safeguard are
skipped, leaving the current model in place.

## Example

This quadratic has its minimum at `[1.0, -2.0]`. The example supplies an
analytic gradient, sets a gradient tolerance on the solver, and limits
iterations through the executor.

<<< ../../../../../../crates/basin/examples/solver_guides/bfgs.rs

[View `bfgs.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/bfgs.rs)

## Practical considerations

### Allow for dense storage

The inverse-Hessian model needs `O(n²)` storage and work per update for `n`
parameters. Check this cost before choosing BFGS for a large problem. L-BFGS
lets you limit the stored curvature history instead.

### Scale the parameters and the initial model

Rescaling parameters can improve the model's starting scale and make gradient
tolerances easier to interpret. If you already have a useful approximation,
`with_initial_inverse_hessian(matrix)` supplies a fixed seed, while
`with_initial_inverse_hessian_initializer(initializer)` constructs one from
the initial point and gradient. Custom seeds skip the default first-update
rescaling so their scaling survives.

### Configure a stopping test

BFGS checks the gradient infinity norm before each line search. The default
threshold is `1e-8` for `f64` and `1e-6` for `f32`. Use
`with_absolute_gradient_infinity_tolerance` to set the threshold or pass
`None` to disable the check. The absolute and relative Euclidean gradient
tolerance setters replace the default. Choose the threshold for your
parameter units, precision, and derivative accuracy. Optional step and
cost-change checks can also stop a run.

`with_relative_curvature_tolerance` controls whether the model accepts an
update. It is an algorithm safeguard, not a convergence tolerance. Keep
iteration and evaluation budgets on the executor, then inspect the termination
report to distinguish convergence from a budget limit or a line-search failure.

## Benchmarks

Basin and [argmin's BFGS](https://docs.rs/argmin/0.11.0/argmin/solver/quasinewton/struct.BFGS.html)
{{ data.versions.argmin }} solve the same 100-variable chained Rosenbrock problem
from the alternating start $(-1.2, 1, -1.2, 1, \ldots)$. Both use `Vec<f64>`,
analytic gradients, and an identity initial inverse Hessian. The harness
disables Basin's default first-update rescaling to match argmin's unscaled
identity seed.

Both use a Moré–Thuente line search with sufficient-decrease coefficient
$10^{-4}$, curvature coefficient $0.9$, relative bracket tolerance $10^{-10}$,
an initial trial step of 1, and step bounds $[\sqrt{\epsilon},10^{10}]$, where
$\epsilon$ is `f64` machine epsilon. Basin caps each search at 20 evaluations;
argmin exposes no equivalent cap. Both seek $f \le 10^{-10}$ with a
{{ data.iterations }}-iteration safety cap. Argmin's optional gradient and
cost-change stops are zeroed, and Basin's gradient stop is disabled.

<CompetitorFigure solver="bfgs" problem="rosenbrock" />

Basin applies the inverse-BFGS update through in-place rank-one operations,
requiring quadratic work in the dimension. Argmin 0.11 evaluates the factored
update with dense matrix products, requiring cubic work. Curvature safeguards,
line-search details, and rounding can also change trajectories. The curves show
effectiveness at this dimension, including those implementation differences.

Samples follow initialization and accepted iterates, with an endpoint after
solver teardown. The run details report objective and gradient callback counts,
including repeated evaluations at line-search endpoints. Independent checks
recompute the returned point's objective and require the common target outside
the timer. A failed or budget-limited run remains in the data.

[Benchmark methodology and reproduction](https://github.com/jolars/basin/blob/main/web/README.md#competitors)

[Backend benchmark](../../../benchmarks/backends/#bfgs)

## Implementation

BFGS publishes the current point, objective, and gradient through
`FirstOrderState`; the solver owns the inverse-Hessian model. Its matrix type
is inferred from the parameter backend through `DenseBackend`. Fresh solves
rebuild the model and reset the line search; exact solver-and-state checkpoints
retain both. Use `Executor::run_with_solver` to retain the final solver and
inspect `inverse_hessian()`.

You can supply another strategy through `Bfgs::with_line_search(search)`.
Choose a strategy that provides the curvature conditions the update needs.

Custom parameter vectors require `NormInfinity<F>` for the stationarity
check. Use `Bfgs::<V, F, M, _>::with_matrix_and_line_search(search)` to
choose the matrix type directly.

Supported parameter types are `[F; N]` (with `[[F; N]; N]` inverse Hessians),
`Vec<F>`, `nalgebra::DVector<F>`, `nalgebra::SVector<F, N>`,
`ndarray::Array1<F>`, and `faer::Col<F>`, with `F = f32` or `f64`. The default
model uses matrix-vector products and rank-one updates without a factorization
or a BLAS/LAPACK provider. Fixed initial matrices additionally require cloning
and entry access; closure initializers require entry access. Basin checks these
seeds for matching dimensions, finiteness, exact symmetry, and positive
definiteness, using a pure-Rust Cholesky check. Invalid seeds panic at
initialization. Named initializers enforce their own seed contracts. See the
API's [Backends
section](https://docs.rs/basin/latest/basin/solver/bfgs/struct.Bfgs.html#backends)
for the exact capability requirements.

<References :entries='["nocedal-wright-2006"]' />
