---
title: 'Backend benchmarks – Basin'
titleTemplate: false
description: 'Choose a Basin linear-algebra backend using measured solve times for vector methods, dense matrix methods, and sparse least squares, with explanations of scaling and benchmark coverage.'
---

<script setup lang="ts">
    import BackendFigure from "#lib/benchmarks/BackendFigure.vue";
    import { BACKEND_BENCHMARKS as data, TRF_BACKEND_BENCHMARKS as trf } from "#lib/data/benchmarks.ts";
</script>

# Backends

Backend choice changes how Basin stores parameters and performs linear algebra.
These comparisons keep each solver and problem fixed, vary the backend, and
measure the time for a complete solve as the number of parameters $n$ grows.

The cases below progress from vector operations to dense matrices and sparse
factorizations. Read the spread between backends within each figure. Different
figures use different algorithms and problems, so their times do not compare
solver quality.

The Trust Region Reflective comparison gives its measurement date below. The
other results were measured on {{ data.generatedAt }} using an {{ data.env.cpu }}.
The OpenBLAS thread setting was <code>{{ data.env.openBlasThreadSettings }}</code>.

## Vector methods

These methods operate on vectors without a dense Hessian or covariance matrix.
Each comparison includes `Vec<f64>`, nalgebra, ndarray, and faer.

### Gradient descent

Gradient descent on Rosenbrock uses the Moré–Thuente line search. The benchmark
includes the vector operations and objective and gradient evaluations needed
for each solve.

<BackendFigure solver="gd" problem="rosenbrock" />

### Nelder–Mead

Nelder–Mead maintains and updates a simplex on the multimodal Ackley problem.

<BackendFigure solver="nm" problem="ackley" />

### L-BFGS

L-BFGS uses a short history of vector pairs to represent curvature without a
dense inverse-Hessian matrix. This case uses the Styblinski–Tang function.

<BackendFigure solver="lbfgs" problem="styblinski" />

## Dense matrix methods

Dense matrix updates and decompositions change the balance of work. The
smallest problem can favor a different backend from the largest one, so inspect
the scaling curve as well as a single timing.

### BFGS

BFGS maintains a dense inverse-Hessian approximation and updates it after each
step on the Levy function.

<BackendFigure solver="bfgs" problem="levy" />

### CMA-ES

CMA-ES adapts a covariance matrix and periodically computes a symmetric
eigendecomposition. The Rastrigin case uses the same seed across backends and
includes nalgebra's LAPACK eigensolver. Pure-Rust nalgebra has a lower measured
solve time than the LAPACK configuration at each size in this snapshot.

<BackendFigure solver="cmaes" problem="rastrigin" />

### SLSQP

SLSQP runs on unconstrained Rosenbrock with accuracy $10^{-10}$ and a
{{ data.iterations }}-iteration cap. All four backends use the same internal
least-squares kernel.

<BackendFigure solver="slsqp" problem="rosenbrock" />

This is an unconstrained test of SLSQP's optimization path. It does not measure
the cost of evaluating or enforcing constraints.

### Levenberg–Marquardt and Gauss–Newton

Both solvers fit the same linear model with a full-rank Jacobian and a known
zero-residual solution. A solve starts at zero. Levenberg–Marquardt can take
multiple damped steps, while Gauss–Newton reaches the solution in one step.
Each chart includes four pure-Rust backends and nalgebra with LAPACK Cholesky.
At 200 parameters in this snapshot, LAPACK lowers nalgebra's mean solve time
by 17% for Levenberg–Marquardt and 10% for Gauss–Newton.

<BackendFigure solver="lm" problem="denselsq" />

<BackendFigure solver="gn" problem="denselsq" />

### Trust Region Reflective

TRF solves a dense linear least-squares problem in `f64`, with 16 residuals
per parameter, an analytic Jacobian, and a known solution. Each run starts
at zero and must meet the same accuracy targets for the parameters and
residuals. TRF enables Rayon for the faer SVD and for the portable SVD used
by Vec and ndarray. The 192-parameter fit is large enough for the portable
SVD to use multiple threads after QR compression. Pure-Rust nalgebra's SVD
runs serially. The two LAPACK configurations delegate the factorization to
OpenBLAS once the model meets their size thresholds.

<BackendFigure solver="trf" problem="denselsq" />

Measured on {{ trf.generatedAt }} using an {{ trf.env.cpu }}. The Rayon
thread setting was <code>{{ trf.env.rayonThreads }}</code>. The OpenBLAS
thread settings were <code>{{ trf.env.openBlasThreadSettings }}</code>.

## Sparse least squares

The same linear model uses sparse Jacobians and sparse Cholesky factorizations
in nalgebra and faer. The Jacobian has $3n - 2$ nonzero entries.

### Levenberg–Marquardt

Levenberg–Marquardt solves damped normal equations built from the sparse
Jacobian $J$.

<BackendFigure solver="lm" problem="sparselsq" />

### Gauss–Newton

Gauss–Newton uses the same sparse, zero-residual design without damping. The
Jacobian has full column rank, so the normal-equation matrix $J^\mathsf{T}J$
is positive definite.

<BackendFigure solver="gn" problem="sparselsq" />

This favorable least-squares design does not exercise rank deficiency or the
cases where damping helps. Use it to compare the measured sparse paths, and
choose the solver based on your problem's numerical properties.

[Benchmark methodology and reproduction](https://github.com/jolars/basin/blob/main/web/README.md#backends)
