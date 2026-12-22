# TODO

## Solvers and integrations

These priorities come from comparing Basin with the [SciPy optimization
catalog](https://docs.scipy.org/doc/scipy/reference/optimize.html). Favor
capabilities that help downstream integrations. Preserve Basin 1.x APIs and
behavior, the default WASM build, and honest backend support. Validate new
numerical work against analytic cases and reference implementations.

### Follow-up candidates

- [x] **Define support for changing analytic residual rows.**
  [Eunoia](https://github.com/jolars/eunoia/blob/4349ad18e1dbd5a9f7c5069feaa0ac35c4b15303/crates/eunoia/src/fitter/final_layout.rs#L1461-L1506)
  omits structurally zero rows as geometry changes to avoid enumerating
  `2^n` regions. [Reflective TRF](crates/basin/src/solver/trust_region_reflective.rs)
  accepts changing row counts with matching analytic Jacobians. The
  [residual contract](crates/basin/src/core/problem.rs) lists solver support
  and where row identities must stay stable.
- [x] **Track feasible trials for COBYLA integrations.**
  [`Cobyla::best_feasible_trial`](crates/basin/src/solver/cobyla.rs) reports the
  lowest-cost evaluated trial within the constraint tolerance set by
  `with_feasible_trial_tolerance`. Applications can enable tracking and read the
  record alongside `rho()` at a radius stop.
- [ ] **Support bounded callback domains for COBYLA integrations.**
  [EGObox](https://github.com/relf/EGObox/blob/ea7f1b2d738dc8e45e8e78b40273184cf3941301/crates/gp/src/basin_optimizer.rs#L124-L193)
  clamps callbacks when the objective is defined only inside the box.
  [GlobalSearch](https://github.com/GermanHeim/globalsearch-rs/blob/af327caa807f334a9e0bead8b0c2d0dc8c429cde/src/local_solver/runner.rs#L125-L159)
  also clamps callbacks. Prototype an opt-in mode that generates in-box trials
  from the declared bounds and keeps folded constraints as the default. Test
  objective and nonlinear constraint callbacks that reject out-of-box inputs
  when the run starts at a box corner with a radius wider than the box.
- [x] **Allow a validated pre-evaluated restart seed.**
  [`EvaluatedCost`](crates/basin/src/core/solver/initial_evaluation.rs) lets
  Nelder–Mead and Solis–Wets reuse a matching cost on one fresh initialization.
  Projected Nelder–Mead matches the point after projection. Reuse saves one
  callback in the new run.
  [lme-rs](https://github.com/x4g4p3x/lme-rs/blob/8b8502d2c9fc84b10562f2c679278dfe66419be5/src/optimizer/basin_backend.rs#L197-L261)
  can supply its recovery probe without changing its strict
  sample-standard-deviation rule.
- [ ] **Support structured solves in reflective least squares.** Use Vic3
  Analyzer's block-arrowhead pricing problem to check that a structured
  solve can retain reflection. Verify the near-box case and joint toy
  economy against Vic3's existing Basin fork.
- [x] **Add a backend benchmark for dense TRF.** Use the same dense
  least-squares problems and accuracy targets to compare solve times for
  `Vec` with `DenseMatrix`, nalgebra, ndarray, and faer. Publish the results
  on the [backend benchmarks
  page](web/src/guide/benchmarks/backends/index.md).
- [ ] **Add iterative sparse least squares and Jacobian coloring.** Extend the
  full TRF work with Jacobian and transpose-Jacobian products, an LSMR
  solve, and the two-dimensional subspace method. Add sparsity-pattern-based
  finite-difference coloring to reduce residual evaluations. Existing sparse
  storage and direct solves do not provide this large-scale algorithm. The
  [iterative-TRF API prototype](#iterative-trf-api-prototype) establishes an
  operator-only capability path; the numerical algorithm remains deferred.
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
- [x] **Add unbracketed Newton and secant root solving.** Accept initial guesses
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

### Eunoia placement experiments

- [ ] **Refine set-label angles with Brent.** Refine several promising arcs
  from a coarse sweep. Preserve container fit, obstacle clearance, and the
  outward tie-break when choosing the winner. Compare with the default
  180-angle sweep at the same geometry evaluation budget. Measure browser
  runtime and check final clearance and container fit after collision cleanup.
  See [Eunoia's angle search](https://github.com/jolars/eunoia/blob/10ef03c0c9ad56f0f091df099023d84d123b2937/crates/eunoia/src/plotting/set_labels.rs#L444).
- [ ] **Refine straight callouts with MADS.** Start from the best sampled
  anchor and refine its two coordinates within a bounded neighborhood. Compare
  leader length and traversal through foreign regions at the same evaluation
  budget. Validate candidates with the existing collision and crossing checks.
  See [Eunoia's leader refinement](https://github.com/jolars/eunoia/blob/10ef03c0c9ad56f0f091df099023d84d123b2937/crates/eunoia/src/plotting/placement/routing.rs#L24).
- [ ] **Refine small glyph packings with COBYLA.** Start from a complete disc
  packing and test whether moving the centers permits a larger shared radius.
  Enforce boundary and label clearance and minimum center-to-center spacing.
  At fixed radius, test whether refinement improves Eunoia's score for the
  least-covered tenth of the sampled area. Compare packing quality and runtime
  with [Eunoia's existing packer](https://github.com/jolars/eunoia/blob/10ef03c0c9ad56f0f091df099023d84d123b2937/crates/eunoia/src/plotting/glyphs/discs.rs#L238).

### Basin capabilities for placement

- [ ] **Evaluate low-dimensional branch-and-bound with caller-supplied cell
  bounds.** Use Eunoia's interior label search as the first benchmark. Signed
  clearance at a cell center plus the cell's half-diagonal bounds the maximum
  clearance in the cell. Let Basin manage subdivision and report the incumbent
  and remaining optimality gap at an evaluation limit. Use
  [Eunoia's pole search](https://github.com/jolars/eunoia/blob/10ef03c0c9ad56f0f091df099023d84d123b2937/crates/eunoia/src/plotting/regions.rs#L637)
  to compare evaluation counts on regions with holes and narrow components.
- [ ] **Support bisection over a monotone feasibility predicate.** Return the
  last verified feasible endpoint and optionally retain the placement that
  established feasibility. Use
  [fixed-center rectangle sizing](https://github.com/jolars/eunoia/blob/10ef03c0c9ad56f0f091df099023d84d123b2937/crates/eunoia/src/plotting/inscribed.rs#L84)
  as the first use case. Glyph radius and box scale searches can retain verified
  packings, but a failed heuristic packing probe does not establish infeasibility.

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

### SIMD and backend math

- [x] **Accelerate `DenseMatrix` matrix-vector products.** Interleave forward
  row sums and reuse ndarray's blocked transpose kernel for indexed output.
  A `Vec<f64>` barrier-method solve with 1,024 linear inequalities and 256
  variables took 98.0 ms instead of 235.5 ms on a Ryzen 7 8700G, with the
  same 11 outer iterations, 212 cost calls, and 222 gradient calls.
- [x] **Accelerate the Householder dot products in portable TRF.** Interleave
  four independent column dots to preserve each column's addition order.
  On a Ryzen 7 8700G, 512-by-32 and 1,024-by-64 least-squares solves took
  21–24% less time in `f32` and 18–20% less time in `f64`. Bounded,
  unbounded, and near-rank-deficient fits matched the original objective,
  stationarity, and evaluation counts.
- [x] **Accelerate the stable Euclidean norm for `Vec`.** Use a grouped sum
  of squares in the ordinary range and fall back to scaling for extreme
  values. On a Ryzen 7 8700G, a 4,096-variable nonlinear CG quadratic took
  19% less time in `f32` and 22% less time in `f64`, with the same final
  accuracy and evaluation counts.
- [x] **Accelerate stable Euclidean norms on the other dense backends.**
  Use the shared grouped reduction for contiguous inputs in nalgebra,
  ndarray, and faer. In a generic x86-64 build on a Ryzen 7 8700G,
  4,096-variable nonlinear CG quadratics took 6–20% less time with the same
  stopping and evaluation counts. Strided ndarray inputs retain the same
  addition order when restored from a checkpoint and took 6.5–10.3% less
  time on those solves.
- [x] **Accelerate matrix finiteness scans for contiguous storage.** Scan
  64 coefficients per block and stop at the first nonfinite block.
  On a Ryzen 7 8700G, 1,024-by-256 ndarray scans took about 84% less time
  in `f32` and 70% less in `f64` in both layouts. Full log-barrier solves
  took 48–66% less time in `f32` and 21–49% less in `f64` across the four
  dense backends in a generic x86-64 build, with the same evaluation counts.
- [ ] **Investigate portable Gram and Cholesky kernels.** Together these
  operations accounted for about 90% of sampled cycles in a 200-parameter
  `Vec` Gauss–Newton solve. Simple tiling and column packing slowed wide
  Gram products in the sweep. Compare a symmetric rank-k kernel that keeps
  several output accumulators in registers, then measure the complete solve.
- [ ] **Evaluate sparse SIMD on consecutive index runs.** Compare grouped
  products for contiguous runs with the existing CSC loops on structured and
  irregular matrices. Check both nalgebra and faer, including faer's
  uncompressed storage and mixed vector backends.
- [ ] **Benchmark batched CMA-ES transforms and covariance updates.** Reuse
  the sampling basis across population members and measure batched rank
  updates, including negative covariance weights. Compare seeded runs at
  the same accuracy and record evaluation counts and eigen refreshes.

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

## Basin 5

- [ ] **Persist COBYLA's feasible-trial tracker in serialized checkpoints.**
  Store whether tracking is enabled, the configured tolerance, and the optional
  best trial's point, raw cost, and violation report. Bump the format version
  and document the upgrade path for Basin 4 files and application-managed Serde
  payloads. Test that restoring a checkpoint preserves a custom tolerance and
  reports the same best feasible trial at a radius stop as in-memory continuation.
- [ ] **Revisit the default CMA-ES output policy.** Consider publishing the best
  sampled member as the current point by default, with an opt-in to evaluate and
  publish the distribution mean as in Basin 4. Verify evaluation counts,
  incumbent selection, stopping rules, and checkpoint continuation for plain,
  bounded, and composed CMA-ES. Document how to retain the Basin 4 behavior.
- [ ] **Review the SLSQP diagnostic API.** If the getters need to change, consider
  accepting a published point for stationarity or making diagnostic snapshots
  opt-in. Document the replacement for Basin 4's always-available diagnostics
  after a QP supplies multipliers.
- [ ] **Revisit the Levenberg–Marquardt QR API.** Consider replacing the dedicated
  `LevenbergMarquardtQr` type with a linear solver strategy on
  `LevenbergMarquardt`. Keep `with_pivoted_qr()` as the entry point and preserve
  compile-time backend checks. Document how callers that name the QR type
  should migrate.
