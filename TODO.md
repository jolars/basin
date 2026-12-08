# TODO

## Solvers and integrations

These priorities come from comparing Basin with the [SciPy optimization
catalog](https://docs.scipy.org/doc/scipy/reference/optimize.html). Favor
capabilities that help downstream integrations. Preserve Basin 1.x APIs and
behavior, the default WASM build, and honest backend support. Validate new
numerical work against analytic cases and reference implementations.

### Follow-up candidates

- [ ] **Define support for changing analytic residual rows.**
  [Eunoia](https://github.com/jolars/eunoia/blob/4349ad18e1dbd5a9f7c5069feaa0ac35c4b15303/crates/eunoia/src/fitter/final_layout.rs#L1461-L1506)
  omits structurally zero rows as geometry changes to avoid enumerating
  `2^n` regions. A toy problem with changing rows and matching analytic
  Jacobians converges under bounded LM and panics in reflective TRF's shape
  assertion. Document and test which analytic solvers support variable rows
  before tightening the current fixed-length contract or recommending a
  solver migration. Preserve stable row identities for finite differences
  and other algorithms that compare rows across points. See
  [Residual](crates/basin/src/core/problem.rs) and [reflective
  TRF](crates/basin/src/solver/trust_region_reflective.rs).
- [ ] **Support bounded callback domains and feasible-trial observation for
  COBYLA integrations.**
  [EGObox](https://github.com/relf/EGObox/blob/ea7f1b2d738dc8e45e8e78b40273184cf3941301/crates/gp/src/basin_optimizer.rs#L124-L193)
  clamps callbacks when the objective is defined only inside the box and
  records feasible trials separately from Basin's filter-selected record.
  [GlobalSearch](https://github.com/GermanHeim/globalsearch-rs/blob/af327caa807f334a9e0bead8b0c2d0dc8c429cde/src/local_solver/runner.rs#L125-L159)
  also clamps callbacks. Evaluate an explicit domain adapter or a
  feasible-trial observation API, preserving COBYLA's folded-constraint
  behavior by default. Test a boxed problem that rejects out-of-domain
  evaluations and a radius stop where the filter selection differs from the
  best feasible trial. The scoped line-search cap and owned radius hook
  already cover the separate workarounds listed under 4.0.
- [ ] **Allow a validated pre-evaluated restart seed.**
  [lme-rs](https://github.com/x4g4p3x/lme-rs/blob/8b8502d2c9fc84b10562f2c679278dfe66419be5/src/optimizer/basin_backend.rs#L197-L261)
  uses a one-shot cached objective for an already evaluated Nelder–Mead
  restart vertex. Prototype an opt-in seed that carries the point and its
  evaluation. Define how seed provenance affects validation, raw counts, and
  fresh-run behavior. Verify that restarting can reuse the evaluation while
  retaining the application's sample-standard-deviation rule.
- [ ] **Support structured solves in reflective least squares.** Use Vic3
  Analyzer's block-arrowhead pricing problem to check that a structured
  solve can retain reflection. Verify the near-box case and joint toy
  economy against Vic3's existing Basin fork.
- [x] **Add a backend benchmark for dense TRF.** Use the same dense
  least-squares problems and accuracy targets to compare solve times for
  `Vec` with `DenseMatrix`, nalgebra, ndarray, and faer. Publish the results
  on the [backend benchmarks
  page](web/src/guide/benchmarks/backends/index.md).
- [ ] **Evaluate backend-specific SVDs for dense TRF.** Share the rank cutoff
  and trust-region step calculation across factorizations. Keep the portable
  path available for native arrays, custom Jacobians, and default WASM
  builds. Compare time and solution quality on well-conditioned and
  rank-deficient fits in `f32` and `f64`.
  - [x] **`Vec` with `DenseMatrix`.** Benchmarked and adopted contiguous column
    storage and cached, safely scaled norms in the portable Jacobi SVD.
  - [x] **`nalgebra`.** Benchmarked nalgebra's pure-Rust thin SVD and enabled it
    for augmented models with at least six free coordinates.
  - [x] **`nalgebra-lapack`.** Benchmarked economy-size LAPACK `xGESDD` and
    enabled it for augmented models with at least 32 free coordinates and at
    least five rows per column.
  - [x] **ndarray.** Benchmarked economy-size LAPACK `xGESDD` and enabled it
    with the matching BLAS feature for augmented models with at least 16
    columns, or at least eight columns and six rows per column.
  - [x] **faer.** Benchmarked `Mat::thin_svd` and enabled it for augmented
    models with at least four free coordinates.
- [x] **Benchmark QR compression for tall dense TRF models.** The portable path
  tries Householder QR when the augmented matrix has at least 12 columns and
  four rows per column. It applies the reflectors to the residual, factors
  the triangular matrix with Jacobi SVD, and bases the rank cutoff on the
  original dimensions. Full-solve comparisons covered tall, nearly square,
  and rank-deficient fits in both scalar precisions.
- [x] **Parallelize Jacobi sweeps for dense TRF.** With the native `parallel`
  feature, `with_parallel(true)` enables round-robin sweeps for portable
  `f32` and `f64` factorizations with at least 64 columns and 32,768 entries
  after any QR compression. On a Ryzen 7 8700G with eight Rayon workers,
  dense and rank-deficient fits that used the parallel path ran 2.3–4.0×
  faster at the same accuracy targets and evaluation counts. The
  already-orthogonal fits gained up to 5%.
- [x] **Evaluate MossA's reflective least-squares optimizations.** The measured
  mixtures favored QR compression. The velocity-calibration and mixed
  ordinary/distribution fits informed the cutoff for the direct path.
  Reusing the gradient buffer changed fit times by at most about 0.5%.
- [x] **Expand Moré–Thuente trials that round to the starting point.** The line
  search grows the initial step within both step bounds and skips callbacks
  for trials that leave the parameter unchanged. BFGS now reaches the `1e-8`
  objective target on `f(x) = 0.5 * 1e-19 * x^2` from `x = 1e12`.
- [x] **Reuse the accepted line-search evaluation in BFGS.** BFGS consumes the
  point, objective, and gradient retained by the line search when available
  and evaluates the point itself for step-only searches. On
  `f(x) = 0.5 * x^2` from `x = 1`, both paths reach the minimum with one
  objective call and one gradient call at each point.
- [x] **Investigate central-difference Jacobian overhead.** Compared matched
  stencils against Navette's Jacobian builder, following the [integration
  review](https://github.com/opticsWolf/Navette/pull/3#issuecomment-6431966233).
  Unbounded central Jacobians now avoid the base-residual evaluation, and
  fused finite-difference Jacobians reuse the base residual for forward and
  bounded stencils. Regression tests verify callback counts and numerical
  results across the dense backends, with checks for feasible probes and
  empty shapes.
- [ ] **Add iterative sparse least squares and Jacobian coloring.** Extend the
  full TRF work with Jacobian and transpose-Jacobian products, an LSMR
  solve, and the two-dimensional subspace method. Add sparsity-pattern-based
  finite-difference coloring to reduce residual evaluations. Existing sparse
  storage and direct solves do not provide this large-scale algorithm. The
  [iterative-TRF API prototype](#iterative-trf-api-prototype) establishes an
  operator-only capability path; the numerical algorithm remains deferred.
- [x] **Expand differential evolution's core algorithms.** Added six mutation
  rules, independently selectable binomial and exponential crossover, and
  generation-wise mutation dithering. The default `DE/rand/1/bin` trajectory
  is preserved, and every combination supports exact resume and `DeInject`
  composition. All dense backends support `f32` and `f64`; mutation formulas
  and solutions are checked against [SciPy 1.16.2 differential
  evolution](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.optimize.differential_evolution.html).
- [ ] **Add differential-evolution sampling policies.** Basin 2.0 now honors
  explicit members supplied through `PopulationProgress::from_population`.
  Add Latin hypercube sampling, then assess Sobol or Halton sampling,
  including sequence quality, population-size requirements, and dependency
  costs. Backports need explicit opt-ins: Basin 1.x clears supplied members
  on fresh initialization, and its default behavior must remain compatible.
- [ ] **Add nonlinear constraints to differential evolution.** Reuse the
  problem-side constraint interfaces and assess Lampinen's feasibility-based
  selection. This needs population feasibility records and selection-aware
  incumbent reporting, since the preferred feasible candidate need not have
  the lowest objective. Keep objective-based execution controls honest. The
  [constrained-DE API prototype](#constrained-de-api-prototype) demonstrates
  an additive state and composition path; the numerical algorithm remains
  unimplemented.
- [ ] **Add integer variables to differential evolution.** Define a problem-side
  domain contract, validate that each integer interval contains an integer,
  and preserve integrality through sampling, mutation repair, and local
  refinement. The [integer-domain API
  prototype](#integer-domain-api-prototype) establishes the declaration,
  rejection, and fixed-integer refinement contracts. Production sampling,
  mutation repair, and mixed-integer injection remain unimplemented.
- [ ] **Add dedicated linear least-squares solvers.** Implement nonnegative
  least squares and general box-bounded linear least squares. Reuse suitable
  factorizations and test rank deficiency, active bounds, and optimality
  against analytic solutions and [SciPy bounded linear least
  squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.lsq_linear.html).
- [ ] **Add curve-fitting helpers.** Provide residual construction, weighting or
  whitening, and optional local covariance estimates around existing
  least-squares solvers. Document the approximation and behavior under rank
  deficiency, active bounds, and robust losses. Use [SciPy
  curve_fit](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.curve_fit.html)
  as a comparison for convenience and reporting.
- [x] **Expand scalar roots and bracketing.** Added automatic root and minimum
  bracketing, bisection, safeguarded secant, Newton, and Halley methods, and
  TOMS 748 (`k = 2`). Root solvers retain direct fallible callbacks, signed
  function values, and bracket-based convergence. Bracketing is an explicit
  first stage.
- [ ] **Evaluate ITP for bracketed scalar roots.** Implement the Interpolate,
  Truncate, Project method of Oliveira and Takahashi (2021),
  [doi:10.1145/3423597](https://doi.org/10.1145/3423597), and benchmark it
  against Brent and TOMS 748. Verify its bisection-based worst-case
  iteration bound, including the zero-slack configuration, under the
  documented tolerance and floating-point safeguards.
- [ ] **Add Ridder's scalar root method.** Keep the direct fallible callback,
  signed-value, and bracket-preservation contracts. Use analytic cases and
  [SciPy's Ridder
  implementation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.ridder.html)
  as references, and cover extreme function scales and non-finite
  arithmetic.
- [ ] **Add unbracketed Newton and secant root solving.** Accept initial guesses
  without requiring a sign-changing interval, including for
  even-multiplicity roots such as `(x - 1)^2 = 0`. Require explicit residual
  validation rather than accepting small steps alone. Keep these convergence
  and result contracts distinct from bracketed solves, and test zero
  derivatives, stagnation, divergence, and non-finite evaluations. See
  [SciPy's Newton
  API](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.newton.html).
- [ ] **Add batched independent scalar solves when a consumer needs them.**
  Build on the direct scalar root and bracketing APIs, preserving separate
  root and minimization convergence semantics. See [elementwise
  optimization](https://docs.scipy.org/doc/scipy/reference/optimize.elementwise.html).
- [ ] **Add multivariate root solving when an integration needs it.** Start with
  Powell's hybrid method or damped Newton, followed by Broyden, then assess
  Anderson acceleration and Newton-Krylov. Require residual-based root
  validation: convergence of a least-squares objective can leave a nonzero
  residual. Promote this work if a downstream consumer needs it, including
  access to the final Jacobian for sensitivities. See [SciPy nonlinear
  roots](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.root.html).
- [ ] **Evaluate COBYQA.** Add a quadratic-model method for nonlinear
  constraints if benchmarks justify it alongside COBYLA, BOBYQA, and LINCOA.
  Those existing methods cover different model or constraint classes.

### Longer-term candidates

- [ ] **Evaluate a trust-constr-style solver.** After SLSQP establishes
  constraint derivatives and native nonlinear equalities, assess a general
  constrained trust-region method with sparse derivatives, suitable
  factorizations, and feasibility and stationarity diagnostics. This is a
  larger project than the current barrier and augmented-Lagrangian adapters.
- [ ] **Assess remaining local methods.** Consider Powell's direction-set
  method, line-search Newton-CG, GLTR/`trust-krylov`, and SR1 Hessian
  updates when a workload demonstrates value. Powell's direction-set method
  is distinct from NEWUOA and BOBYQA; GLTR is distinct from Steihaug CG.
  Compare against [SciPy's local
  methods](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html).
- [ ] **Evaluate dogbox after strengthening TRF.** Add rectangular trust-region
  least squares if small bounded fitting problems benefit.
- [ ] **Assess complex-step differentiation.** Design an opt-in callback and
  scalar interface for complex perturbations without broadening every real
  solver's requirements. Document the analyticity requirement and operations
  that invalidate the approximation.
- [ ] **Evaluate SHGO and dual annealing after DIRECT.** Require evidence of
  useful coverage beyond the existing global methods. Treat dual annealing
  as a distinct algorithm from the current simulated annealing solver.

## General design

### Backend kernels

- [x] **Audit solver hot paths for bypassed backend kernels.** The largest
  measured costs were scalar loops inside ndarray's existing Gram, rank-one
  update, and matrix-vector traits. Nalgebra already uses native dense
  matrix-vector and Gram column products. Faer also uses native rank-one
  updates, and its BFGS profile reached vectorized kernels. Keep fused or
  masked loops where a generic operation would change their semantics or
  require extra passes.
- [x] **Use ndarray's native multiplication for Gram matrices.** Keep the row
  loop for narrow or small matrices. Native multiplication sped up the
  200-variable Gauss–Newton and Levenberg–Marquardt fits by about 7× with the
  same iteration and evaluation counts. Tests cover strided and singular
  matrices in both precisions across all supported ndarray versions.
- [x] **Speed up ndarray matrix-vector products and BFGS rank-one updates.**
  On 100-variable Rosenbrock, the allocation-free update cut solve time
  from about 9.3 to 5.0 ms with identical evaluation counts. Adding native
  matrix-vector products brought it to about 2.9 ms at the same accuracy
  target, with three more objective and gradient evaluations each.
- [x] **Benchmark the opt-in BLAS and LAPACK builds.** Single-threaded
  OpenBLAS sped up large ndarray transpose products and the 192-parameter
  TRF fits. LAPACK modestly improved the largest nalgebra Gauss–Newton and
  Levenberg–Marquardt fits and slowed CMA-ES at its shared objective target.
  See the [dispatch checks, timings, and profiles](crates/basin/benches/blas_lapack.md).
- [x] **Benchmark BLAS `SYRK` for dense Gram matrices.** With mirroring
  included, the 399 × 200 Gram product was 3.8× faster than nalgebra's
  column dot products and 1.7× faster than ndarray's `GEMM`. Both
  200-parameter nalgebra least-squares solves sped up with identical
  evaluation counts. The smallest solves slowed on both backends.
  See the [SYRK comparison](crates/basin/benches/blas_lapack.md#syrk-for-gram-matrices).
- [x] **Benchmark LAPACK Cholesky solves for ndarray.** `ndarray-blas` uses
  `POTRF` and `POTRS` for `f32` and `f64` systems with at least 32 rows.
  At 200 parameters, Gauss–Newton and Levenberg–Marquardt ran 2.4× and 3.4×
  faster with identical evaluation counts. See the
  [layout and solver timings](crates/basin/benches/blas_lapack.md#lapack-cholesky-solves-for-ndarray).
- [x] **Benchmark BLAS matrix-vector and rank-one updates for nalgebra.**
  The LAPACK features use `GEMV` for larger dynamic products in both
  precisions and `GER` for `f64` updates at order 128 and above.
  At the same objective target, 384-variable BFGS went from 166 to 124 ms.
  See the [kernel and solver timings](crates/basin/benches/blas_lapack.md#gemv-and-ger-for-nalgebra).
- [x] **Reuse the initial line-search slope in unbounded L-BFGS.** Share one
  backend dot product between the line search and the curvature check.
  Each dense backend matched its own 100-variable Rosenbrock baseline
  for accepted steps, objective values, and evaluation counts.
- [x] **Benchmark nalgebra and faer dot products.** Contiguous `f32` and
  `f64` inputs use native kernels above the measured crossover. Short inputs,
  strided nalgebra views, and other scalars use the existing reductions.
  At the same objective target on 100-variable Rosenbrock, L-BFGS took
  0.65 ms with nalgebra and 0.59 ms with faer, down from 1.12 and 1.15 ms.
- [x] **Profile in-place products for dense linear constraints.** Traverse
  contiguous coefficients for products and finiteness checks in ndarray,
  nalgebra, and faer. Median log-barrier solve times on a 1,024-by-256
  linear block fell from 12.7 to 7.2 ms for ndarray, 39.3 to 4.7 ms for
  nalgebra, and 71.7 to 4.5 ms for faer, with the same iteration and
  evaluation counts. Keep SLSQP's row-packed storage. In its 256-by-64
  case, the QP solve accounted for about 97% of CPU samples and constraint
  value evaluation for under 1%.
- [x] **Profile TNC's preconditioner.** The two-loop recursion accounted
  for 38–58% of sampled CPU time, and history updates accounted for under
  4%. Use independent dot-product accumulators in the recursion and keep
  chronological history for checkpoints. On 4,096-variable Rosenbrock,
  median solve time fell from 4.17 to 3.04 ms with analytic Hessian-vector
  products and from 4.77 to 3.59 ms with gradient differences. Both modes
  matched their own baseline iteration and evaluation counts.

### Fixed-size backends

Follow up on `1072fb0` and `20f7d9a`. Small native `f64` probes with nalgebra
0.35 showed the largest end-to-end savings for BFGS and nonlinear CG, with
smaller gains for Nelder–Mead and both LM routes. The rectangular least-squares
tests already cover fixed parameter and residual lengths.

- [x] **Keep fixed-size Cholesky scratch inline.** The `SMatrix` SPD solve
  factors an inline matrix copy and reuses an inline copy of the right-hand
  side for both triangular solves. It preserves the generic scalar bound,
  lower-triangle semantics, and pivot test. Matched `f64` probes with
  nalgebra 0.35 measured zero allocation requests at dimensions 2, 6, and 16.
  Gauss–Newton, normal-equation LM, bounded LM, Dogleg, and More–Sorensen
  converged with the same parameters and evaluation counts on the fixed
  rectangular test problem.
- [x] **Support runtime-length residuals with fixed nalgebra parameters.**
  Fixed-column Jacobians support transpose products and pivoted QR with
  `DVector<F>` residuals, while parameters and Gram matrices stay fixed. Use
  `MatVecInto` for runtime-length forward products. Both in-place products
  support linear constraints. Tests cover analytic and numerical Jacobians
  across all supported nalgebra versions and precisions.
- [x] **Allow square fixed-size finite-difference Hessians.**
  `FiniteDiff::with_square_hessian` selects an `SMatrix` for fixed nalgebra
  parameters while preserving the default Hessian and Jacobian types.
- [x] **Extend unbounded finite differences to `f32`.** `FiniteDiff` shares
  gradient evaluation and step-size calculations with `BoundedFiniteDiff`
  where their stencils agree. Tests verify scalar precision defaults, probe
  counts, and derivatives across the dense backends.
- [x] **Support native arrays in the vector math tier.** The vector traits
  support `[F; N]`. Tests exercise vector-only solvers with `f32` and `f64`
  without an optional linear algebra backend.
- [x] **Support native arrays in the dense matrix tier.** Use row-major nested
  arrays with BFGS, Cholesky and pivoted-QR least squares, trust-region
  methods, and CMA-ES without optional features. QR and eigendecomposition
  use heap scratch.
- [x] **Build finite-difference Jacobians for native arrays.**
  `FiniteDiff::with_array_jacobian::<M>()` builds a `[[F; N]; M]` Jacobian
  from a residual function with `[F; N]` parameters.
- [x] **Add matrix entry access for native arrays.** Implement `MatrixIndex` for
  nested arrays so trust-region reflective can accept array Jacobians and
  BFGS can accept array-backed initial inverse Hessians.
- [x] **Profile the remaining small dense solver workspaces.** The [profiling
  report](crates/basin/benches/small_dense/README.md) measures fixed-size
  pivoted QR and reflective trust-region phases, compares CMA-ES eigen
  kernels on identical covariances, and separates the effect of parameter
  storage from internal work in SLSQP and the Powell solvers.
- [x] **Try the small interior step before SVD in two-column nalgebra TRF.** The
  [wide- and tight-radius
  comparison](crates/basin/benches/small_dense/README.md#two-column-trf-follow-up)
  measures the shortcut and SVD fallback at the same solution quality and
  evaluation counts.
- [x] **Evaluate nalgebra's native fixed eigensolver for CMA-ES.** Adopt it for
  `8 × 8` and `16 × 16` matrices in both precisions. The [paired-seed
  comparisons](crates/basin/benches/small_dense/README.md#fixed-size-nalgebra-cma-es-follow-up)
  measure solve time and evaluation counts at the same objective target.
- [x] **Reduce allocation in fixed-size pivoted QR.** Pre-size nalgebra's
  row-packing buffer and reuse scratch across damping retries. The
  [benchmark](crates/basin/benches/small_dense/README.md#fixed-size-pivoted-qr-follow-up)
  measures factorization and damping separately.
- [x] **Reuse least-squares scratch in SLSQP's QP solve.** The [paired
  benchmark](crates/basin/benches/small_dense/README.md#slsqp-least-squares-scratch-follow-up)
  measures allocation and timing changes across box and linear inequality
  constraints and unconstrained problems.
- [x] **Reuse geometry and model-update buffers in the Powell solvers.** The
  [paired
  benchmark](crates/basin/benches/small_dense/README.md#powell-buffer-reuse-follow-up)
  compares allocations and time at fixed interpolation sizes with matching
  objective evaluation and BOBYQA rescue counts.

### Finite-difference performance

Source review of `core/numdiff.rs` and its child modules on 2026-10-27. These
are optimization candidates; speedups have not been measured. Preserve stencils,
step rules, feasible probes, error propagation, and request-count semantics.
Keep each entry's arithmetic order unchanged to preserve bitwise results for
deterministic callbacks. Verify changed kernels across supported backends and
scalar types.

- [ ] **Tune multi-worker Rayon task and scratch granularity.** The parallel map
  helpers use `map_init`, which initializes scratch per job rather than
  guaranteeing one buffer per worker. Count probe-buffer clones and compare
  minimum job lengths or chunked tasks for gradients, Jacobians, and
  Hessians. Measure small cheap cases as well as expensive callbacks before
  choosing a serial fallback or exposing a granularity control. An initial
  minimum-job-length policy reduced probe clones but had mixed timings,
  including slower expensive Jacobian workloads, and was discarded. The
  helper documentation now describes scratch as per-job rather than
  per-thread.
- [ ] **Overlap base evaluations with derivative probes.** Evaluate `f(x)` or
  `r(x)` concurrently with the independent probes for forward gradients and
  Jacobians, then form differences once the base is available. Apply the
  same assessment to the central Hessian's base cost. Preserve residual
  shape checks, empty-input behavior, base reuse, and hard-error
  propagation.
- [ ] **Overlap independent work in fused derivative calls.** Compare concurrent
  cost and central-gradient evaluations, overlapping gradient and Hessian
  probe sets, and concurrent base-residual and central-Jacobian evaluations.
  Reuse shared base values in forward stencils first. Measure the benefit
  when inner derivative loops already use the Rayon pool, and account for
  any additional vector or matrix thread-safety bounds.
- [ ] **Parallelize independent HVP gradient evaluations.** Compare a
  feature-gated `rayon::join` for the two gradient calls in both forward and
  central HVPs. Include expensive analytic gradients and synthesized
  gradients to expose nested overhead. Explicitly address compatibility
  before adding `Send` or `Sync` bounds to the currently unrestricted HVP
  free functions, and retain the zero-direction shortcut. The [downstream
  fixture](crates/basin/tests/fixtures/evaluation_unification) verifies
  overlap and nested finite-difference dispatch for both stencils. Use the
  timing comparison to decide whether to adopt the threaded path.
- [ ] **Evaluate parallelism within central stencils.** Expose the positive and
  negative gradient and Jacobian probes, and the four off-diagonal Hessian
  probes, as separate tasks when the existing column or entry tasks cannot
  occupy the pool. Compare flattened probe batches with selective joins,
  including extra scratch memory, cloning, and scheduling costs. Keep all
  new threading behind `parallel` and preserve the sequential WASM path.

## Deferred design

- [ ] **Add opt-in internal evaluation accounting when a consumer needs it.**
  Report underlying cost and residual probes separately from existing
  callback-request counters, including any savings from Jacobian coloring.
  Define accounting for failed and submitted probes, parallel evaluation,
  fused callbacks, and composed adapters without double counting. Preserve
  the existing meanings of `EvalCounts`, `total_work`, and evaluation
  budgets.
