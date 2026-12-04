# TODO

## Solvers and integrations

These priorities come from comparing Basin with the [SciPy optimization
catalog](https://docs.scipy.org/doc/scipy/reference/optimize.html). Favor
capabilities that help downstream integrations. Preserve Basin 1.x APIs and
behavior, the default WASM build, and honest backend support. Validate new
numerical work against analytic cases and reference implementations.

### Priority additions

- [x] **Implement SLSQP.** Add a dense, pure-Rust solver for smooth objectives
  with box bounds, nonlinear equalities, and nonlinear inequalities. Add
  compatible problem-side interfaces for nonlinear equalities and constraint
  Jacobians, with analytic derivatives and finite-difference adapters.
  Preserve the default WASM build and validate every supported backend
  against analytic cases and SciPy/NLopt reference results, including
  feasibility, stationarity, rank-deficient constraints, and failure
  handling.
- [x] **Make finite differences respect box bounds.** Add an opt-in path that
  adjusts probe directions and step sizes near bounds, including fixed
  coordinates and narrow intervals. Forwarding bounds alone does not keep
  the current probes feasible. Cover gradients and Jacobians first, with
  tests for objectives defined only inside their bounds.
- [x] **Add gradient and Jacobian checkers.** Compare analytic derivatives with
  finite differences using scale-aware error reports and optional
  directional checks. Reuse the bound-aware probe machinery when bounds are
  supplied, and distinguish non-finite evaluations from derivative
  mismatches.
- [x] **Add robust nonlinear least squares.** Added `RobustLeastSquares` with
  squared, Huber, soft-L1, Cauchy, arctangent, and custom losses and a
  residual scale. All five NLLS solvers use the robust objective, gradient,
  and safeguarded local model, with `f32` and `f64` support on their
  existing backends. Outlier-contaminated fits agree with [SciPy's
  least-squares
  API](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html).
- [x] **Support rectangular least squares with fixed-size nalgebra types.** The
  backend can multiply and factor a rectangular `SMatrix`. Generalize the
  shared evaluation code and solver workspaces so `SVector<F, N>` parameters
  can pair with `SVector<F, M>` residuals, an `SMatrix<F, M, N>` Jacobian,
  and an `SMatrix<F, N, N>` Gram matrix. Cover Gauss–Newton, both LM routes,
  bounded LM, trust-region reflective, and the trust-region Gauss–Newton
  model, including robust loss. Preserve existing constructors, type
  inference, custom matrix implementations, evaluation counts, and
  checkpoint continuation.
- [x] **Integrate fixed-size types with finite-difference Jacobians.** Let
  `FiniteDiff` and `BoundedFiniteDiff` accept distinct parameter and
  residual types. For fixed-size nalgebra parameters, use a matrix with
  dynamic rows and fixed columns. Verify that the least-squares drivers
  consume those Jacobians with fixed-size parameters. Test analytic and
  numerical rectangular fits for `f32` and `f64` where supported, and check
  all four nalgebra releases individually and with their features enabled
  together.
- [x] **Add full trust-region-reflective least squares.** Added
  `TrustRegionReflective` with Coleman-Li scaling, an explicit radius,
  reflected-step selection, a rank-aware dense SVD solve, and
  fixed-coordinate elimination. All four dense backends support `f32` and
  `f64`; active bounds and rank deficiency are covered by analytic and SciPy
  1.16.2 comparisons. The bounded-LM solver is named
  `BoundedLevenbergMarquardt` in Basin 2.0 and `Trf` in Basin 1.x. The
  large-scale path remains a follow-up below.
- [x] **Improve full TRF termination at the floating-point cost floor.** Found
  during the [Navette
  integration](https://github.com/opticsWolf/Navette/issues/2) and
  reproduced directly in Basin 1.14.0 with the `Vec<f64>` backend, using
  both an analytic Jacobian and central `BoundedFiniteDiff`. Minimize
  `r(x) = [x[0] - 0.3, x[1] - 0.7, 2]` from `[0, 1]` in the unit box, with
  absolute scaled gradient tolerance `1e-10`, relative cost-change tolerance
  `1e-12`, relative step tolerance `1e-12`, and 200 iterations. TRF returned
  `SolverFailed` after four completed iterations at approximately
  `[0.2999999969867295, 0.7000000030132705]`, with objective
  `0.5 * ||r||^2 = 2`. Further cost reductions round to zero, and the
  observed stopping checks cannot inspect the rejected trials inside the
  solver's loop. SciPy 1.18.1 TRF stops on `xtol` on the same problem.
  Removing the constant residual or loosening the gradient tolerance to
  `1e-8` lets Basin converge. TRF now reports `NumericalNoProgress` when a
  finite equal-cost rejection is followed by a contracted trial that changes
  no parameter. It retains the last accepted point without claiming
  stationarity. Regression tests cover analytic and central
  finite-difference Jacobians, both controls, all dense backends with `f32`
  and `f64`, and genuine failures.
- [x] **Implement nonlinear conjugate gradient.** Added `NonlinearCg` with
  selectable Hager–Zhang (default) and Polak–Ribière+ updates, pluggable
  line searches, and optional periodic restarts. All four dense backends
  support `f32` and `f64`; tests cover analytic PR+ updates, descent
  safeguards, ill-conditioned problems, and Hager–Zhang's CG_DESCENT C 1.2
  reference results. This is distinct from Steihaug's linear trust-region
  CG.
- [x] **Implement DIRECT.** Added original `Direct` for deterministic global
  optimization over finite box bounds, with fixed-coordinate elimination,
  documented rectangle selection and trisection, and exact checkpoint
  support. All four dense backends support `f32` and `f64`. Solution quality
  and evaluation counts are checked against SciPy 1.16.2's original DIRECT
  on Styblinski–Tang 2D and 6D and translated Ackley 6D.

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
- [ ] **Defer LP/MILP, assignment, and isotonic regression.** Revisit these
  separate problem families only with concrete downstream demand. Assess
  optional integrations before expanding the core or adding heavy solver
  dependencies, preserving the default pure-Rust WASM build.

## Competitor benchmarks

Investigation dated 2026-10-22. Scope: Rust solver packages, with C libraries
considered when they already have Rust bindings. Keep every comparison in a Rust
harness. A C interface to a Fortran or C++ implementation does not by itself put
that implementation in scope.

The site's competitor page currently covers gradient descent, Nelder-Mead,
L-BFGS, NEWUOA, and unconstrained SLSQP. Four cases use Rosenbrock at `n = 2`;
NEWUOA uses Styblinski-Tang at `n = 5`. LM and COBYLA comparisons, all 27 NIST
regression datasets with two starts, and constrained SLSQP workloads already
exist in `crates/competitor-bench`, but are not exposed on the competitor page.
Prioritize those assets and uncovered algorithm families before adding more
libraries to the same cases. New packages below are research candidates; build
compatibility and numerical behavior still need verification.

### Measurement and publication prerequisites

### First additions

- [ ] **Expand comparisons using existing argmin and NLopt dependencies.** Use
  [argmin](https://docs.rs/argmin/0.11.0/argmin/solver/index.html) and the C
  implementations exposed through the existing [`nlopt` Rust
  bindings](https://docs.rs/nlopt/0.8.1/nlopt/). Start with bounded BOBYQA
  and constrained SLSQP. For constrained comparisons, check feasibility,
  stationarity, and complementarity where available.

  - [ ] **Compare bounded BOBYQA against NLopt.**
  - [ ] **Compare trust-region Steihaug against argmin.**
  - [ ] **Compare trust-region dogleg against argmin.**
  - [ ] **Compare particle swarm against argmin.** Reuse the existing PSO
    reference fixture, checking initialization, topology, and boundary
    handling before claiming a matched comparison.
  - [ ] **Compare Gauss-Newton against argmin.**
  - [ ] **Compare scalar methods against argmin.**
  - [ ] **Compare DIRECT against NLopt.** Distinguish the DIRECT variants.
  - [ ] **Compare augmented Lagrangian methods against NLopt.** Match inner
    solvers and account for all nested evaluation work.
  - [ ] **Add the `slsqp` crate as another Rust reference.** Record its shared
    NLopt lineage.

### Additional Rust packages

- [ ] **Compare constrained optimization with `optimization_engine`.**
  [`optimization_engine`
  0.12.0](https://docs.rs/optimization_engine/0.12.0/optimization_engine/)
  implements PANOC and augmented Lagrangian methods in Rust. Compare its
  rectangle-constrained solves with Basin's projected gradient and L-BFGS-B,
  and its outer constrained solves with Basin's augmented Lagrangian method.
  Match problem definitions, feasibility targets, and all inner work, while
  labeling different inner algorithms. This would cover practical
  constrained performance beyond the current unconstrained SLSQP example.
- [ ] **Evaluate Rust differential-evolution competitors.**
  [`math-differential-evolution`
  0.3.3](https://docs.rs/math-differential-evolution/0.3.3/math_audio_differential_evolution/)
  exposes classical strategies, binomial and exponential crossover, seeded
  runs, deferred updates, and SHADE/L-SHADE variants. Start with matched
  `rand/1/bin`, fixed mutation and crossover settings, population sizes, and
  no local polishing. Check initialization and bound repair in source. Its
  released manifest enables ndarray BLAS and Rayon, so establish the link
  provider and serial thread settings during preflight. Treat adaptive DE
  and population reduction as separate effectiveness comparisons. The older
  [`differential-evolution`
  crate](https://docs.rs/differential-evolution/0.2.2/differential_evolution/)
  is another self-adaptive candidate if its seed and precision controls fit
  reproducible comparisons.

### Algorithm gaps to revisit after comparisons

Most immediate gaps are in benchmark coverage. Within this shortlist, no
matching reference has been verified for Basin's full TRF, LINCOA, or MADS;
comparisons with other algorithms should be labeled as solver effectiveness.
Keep existing correctness fixtures separate from the in-scope benchmark
contestants. The existing solver backlog already tracks sparse iterative TRF,
Jacobian coloring, COBYQA, general sparse constrained optimization, and dogbox.
Potential additions motivated by Rust competitors are CMA-ES restart policies,
adaptive DE, PANOC, least-squares-specific dogleg, and OWL-QN. Promote these
only when workloads show useful coverage beyond existing methods. These are
investigation leads, not measured performance findings or commitments to new
production solvers.

- [ ] **Revisit automatic CMA-ES eigen refresh.** Compare a deterministic
  cadence against period 1 using the known failure case and fresh workloads
  across seeds, conditioning, dimensions, populations, backends, precisions,
  and solver variants. Set target attainment, evaluation limits, and timing
  criteria before the comparison. If adopted, retain the explicit period
  override and exact continuation, and document how lagged sampling axes
  affect seeded trajectories, TolX, and diagnostics.

## General design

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
- [ ] **Profile the remaining small dense solver workspaces.** Fixed-size
  pivoted QR and symmetric eigen still use heap scratch with both native
  arrays and nalgebra, and trust-region reflective builds a dynamic SVD
  workspace. Measure phase by phase before changing storage. For CMA-ES,
  compare eigen kernels on identical covariances because the eigensolver can
  change the seeded trajectory. Profile internal work separately from
  parameter storage in SLSQP and the Powell solvers, where active sets and
  model sizes can vary at runtime.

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
