<script setup lang="ts">
    import SolverFinder from "#lib/docs/SolverFinder.vue";
</script>

# Choosing a solver

Start with what you know about the problem. Can you compute a
gradient? Does each parameter have its own bounds, or do the
constraints involve several parameters at once? These answers
help narrow down the choice. Use the selector below to find a
starting point, or browse the guides by solver family.

<SolverFinder />

## Backend requirements

Most methods work with Vec, nalgebra, ndarray, and faer. The API reference
for each solver lists its requirements for custom types. For example, BFGS
uses `NormInfinity` on the parameter vector and can infer the matrix type
from `DenseBackend`.
[BFGS backends](https://docs.rs/basin/latest/basin/solver/bfgs/struct.Bfgs.html#backends)

For ndarray fits, trust-region reflective can use LAPACK SVD with
`ndarray-blas` and a linked LP64 BLAS/LAPACK provider.
[TrustRegionReflective API reference](https://docs.rs/basin/latest/basin/solver/trust_region_reflective/struct.TrustRegionReflective.html)

## Constraints and derivatives

Match the solver to all the constraints you declare. A box solver works
with independent bounds on the coordinates. General linear or nonlinear
constraints need a method that handles those blocks.

If derivatives are unavailable, use a derivative-free solver or approximate
them with finite differences. A numerical gradient takes additional
objective evaluations at each point.
[FiniteDiff API](https://docs.rs/basin/latest/basin/core/numdiff/struct.FiniteDiff.html)

Find comparisons on shared problems in the [benchmark index](../benchmarks/).

## Scalar equations

For a scalar equation with an initial guess, see
[unbracketed Newton](root-finding/newton/#solving-from-a-guess). If you only
have function values, see
[unbracketed secant](root-finding/secant/#solving-from-two-guesses). Both
support `f32` and `f64` and validate the absolute residual.

- [`UnbracketedNewtonRoot`](https://docs.rs/basin/latest/basin/root/unbracketed/struct.UnbracketedNewtonRoot.html).
  [SciPy 1.16.3, `scipy.optimize.newton`](https://github.com/scipy/scipy/blob/v1.16.3/scipy/optimize/_zeros_py.py#L109)
  describes the Newton update.
- [`UnbracketedSecantRoot`](https://docs.rs/basin/latest/basin/root/unbracketed/struct.UnbracketedSecantRoot.html).
  [SciPy 1.16.3, `scipy.optimize.newton`](https://github.com/scipy/scipy/blob/v1.16.3/scipy/optimize/_zeros_py.py#L109)
  describes the secant update.

- [`cubic_roots`](https://docs.rs/basin/latest/basin/root/polynomial/fn.cubic_roots.html)
  takes real coefficients and returns every root, including complex pairs.
  Exactly zero leading coefficients reduce the degree. It supports `f32` and
  `f64` and uses the iteration and deflation described in
  [Kahan's *To Solve a Real Cubic Equation*](https://people.eecs.berkeley.edu/~wkahan/Math128/Cubic.pdf).
