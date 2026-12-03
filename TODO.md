# TODO

Ordered by recommended sequence.

## Basin 3.x

Keep the public APIs and defaults compatible while testing the changes proposed
for 4.0.0.

- [x] **Test progress before the first feasible objective evaluation.** Extend
  the [constrained-DE prototype](#constrained-de-api-prototype) with an
  objective that errors at infeasible points. Test publication of a point
  and its violation with zero objective calls, including when execution
  stops before feasibility. Exercise observers, budgets, inner runs, and
  exact resume. Cover a selection change during a partial step and a
  higher-cost feasible replacement. Migrate result consumers to checked
  incumbent access where available, including composed solvers that may
  receive no inner incumbent.
- [x] **Exercise Jacobian products through the executor.** The [iterative-TRF
  prototype](#iterative-trf-api-prototype) charges attempted products
  through `Problem` and checks budgets, state mirrors, nested counts, and
  exact checkpoints. Finite-difference probes stay outside request counts.
  Tests cover typed scratch reuse with residual-only and operator-only
  robust problems, a custom Jacobian, and overlapping callbacks.
- [x] **Prototype explicit serial and threaded evaluation.** The [downstream
  fixture](crates/basin/tests/fixtures/evaluation_unification) runs local
  finite differences and population evaluation after feature unification
  enables `parallel`. A configured factory crosses threads before creating
  the executor and its local hooks. Forward and central Hessian-vector
  products exercise overlapping gradient calls.
- [x] **Test line searches with objectives defined only inside their bounds.**
  The [line-search API prototype](#line-search-api-prototype) exercises
  custom bounded strategies and projected Armijo through the executor.
- [x] **Prepare the square Hessian default.** `FiniteDiff::with_square_hessian`
  supports reusable output on dynamic backends. Tests cover owned and
  in-place Hessians, `f32` constructor inference, and rectangular Jacobians.
  Custom backends can select the Hessian supplied by `DenseMatrixFromFn`
  with `FiniteDiff::with_dense_hessian`.
- [x] **Test CMA-ES refresh policies.** Add a fixed refresh-period option to
  bounded CMA-ES and its wrappers. Extend the [CMA-ES comparison
  harness](crates/competitor-bench/src/bin/verify_cmaes.rs) to compare fixed
  and automatic periods by time and evaluations to common objective and
  feasibility targets. Vary problems, dimensions, population sizes, seeds,
  and conditioning. Include bounded and injected runs, both precisions, and
  all four dense backends.
- [x] **Prepare the checkpoint migration.** Add `checkpoint-postcard` as a
  compatibility feature while keeping the native file APIs available under
  `serde`. Deprecate state-only `Executor::resume` and document migration to
  `resume_from_checkpoint`.
- [x] **Measure in-place stepping and borrowed stop reports.** The
  [step-overhead experiment](crates/basin/benches/step_overhead/README.md)
  compares both changes separately against `main` on the small
  Levenberg–Marquardt and unbounded L-BFGS workloads from
  [#140](https://github.com/jolars/basin/issues/140). It checks standalone
  and composed runs, initialization stops, continuing partial steps, exact
  resume, incumbent counts, and LM's numerical safeguards. The driver keeps
  attempted counts when a callback fails and discards the partial state
  before publication or checkpointing.
- [x] **Use competitor comparisons to test diagnostics.** The [diagnostics
  audit](crates/basin/benches/benchmarking.md#constrained-and-least-squares-diagnostics)
  compares native and reconstructed feasibility, stationarity, and
  complementarity. It checks when callers can capture the Jacobian at the
  accepted fit or need to reevaluate it.

## Basin 4.0.0

Document the migration for each breaking change. Use the 3.x results to decide
whether to adopt the conditional changes below.

- [x] **Make checked records the progress API.** Current and selected records
  can carry a point and constraint violation before objective evaluation.
  Selection notifications identify how the point was chosen and preserve the
  raw counts at publication. Objective targets and stalls use an eligible
  objective incumbent. See the [Basin 4.0 migration
  guide](web/src/guide/migrating-to-v4/index.md#checked-progress-records).
- [x] **Define which inner results composed solvers can consume.** The
  constrained-DE prototype repairs and reevaluates selected inner points,
  including selections made before the first objective evaluation.
- [x] **Make threaded evaluation opt-in at the call site.** Have `parallel`
  enable threaded execution and keep serial APIs usable when a dependency
  enables the feature. Apply thread-safety bounds to the threaded path.
  Validate the migration on Basin's built-in finite-difference adapters and
  population solvers with the downstream feature-unification fixture.
- [x] **Support moving configured executors to a worker.** Executors and inner
  run controls accept transferable hooks by default. Use `.into_local()`
  before registering thread-local hooks. See the [Basin 4.0 migration
  guide](web/src/guide/migrating-to-v4/index.md#moving-configured-runs-between-threads).
- [x] **Consolidate the line-search contract.** Searches return a step, an
  accepted trial with its point and cost and optional gradient, or a soft
  failure. Bounded ray searches check trial points before evaluation.
  Projected gradient descent offers explicit projected Armijo. See the
  [Basin 4.0 migration
  guide](web/src/guide/migrating-to-v4/index.md#line-searches).
- [x] **Let line-search wrappers narrow the step interval.** Use
  `LineSearchContext::with_restricted_bounds` to delegate with a tighter cap
  while sharing box checks and evaluation counts. The capped Moré–Thuente
  adapters from EGObox and Stochastic RS matched their existing steps,
  retained evaluations, and counts.
- [x] **Expose COBYLA radius changes to stopping policies.** GlobalSearch can
  use `Executor::stop_when_solver` with a plain `Cobyla` solver and keep the
  previous `rho` in its stopping closure. On the constrained quadratic, the
  hook matched the wrapper's selected point, objective, violation, and
  counts. The relative tolerance stopped at iteration 30 with 39 objective
  calls. Setting the absolute tolerance to 10 stopped at iteration 6 with 10
  objective calls in both versions.
- [x] **Use authoritative counts for raw budgets.** Drive raw budgets from the
  problem wrapper's authoritative counts and make numeric inner budgets
  serializable. Document how legacy budget callers migrate. Retire
  state-only `Executor::resume` and `ExactResumeState` in favor of
  `resume_from_checkpoint`. See the [Basin 4.0 migration
  guide](web/src/guide/migrating-to-v4/index.md#evaluation-budgets).
- [x] **Split Serde support from Postcard checkpoint files.** Make `serde`
  enable serialization traits so callers can choose their codec. Make
  `checkpoint-postcard` enable `serde` and expose both built-in native file
  APIs for state-only and exact checkpoints. Keep `ExactCheckpoint`,
  `CheckpointSink`, and in-memory resumption available without serialization
  features. Document the feature migration and exact-version checks. Verify
  that a run resumed from Postcard matches an uninterrupted run and that the
  default WASM build still works.
- [x] **Validate the checkpoint representation with another codec.** Use the
  existing checkpoint types to compare Postcard, MessagePack via `rmp-serde`
  in tuple and named-field modes, and bincode-next through Serde. Save BFGS
  on ndarray after inverse Hessian updates and seeded CMA-ES after several
  generations. Decode and resume in a fresh executor. Compare the remaining
  trajectory, final state, termination, and cumulative evaluation counts
  with uninterrupted runs. Check signed zero, infinities, and NaN bits for
  `f32` and `f64`. Measure in-memory encode time, decode time, and payload
  size across representative dimensions. Use the [Rust serialization
  benchmark](https://github.com/djkoloski/rust_serialization_benchmark) for
  measurement ideas. Keep the prototype in tests and benchmarks. Prototype
  native bincode-next fingerprinting on a live checkpoint and record what
  support it needs beyond the Serde path. Document which compatibility
  checks callers own when serializing directly. See the [checkpoint codec
  fixture and
  results](crates/basin/tests/fixtures/checkpoint_codecs/README.md).
- [x] **Use `Checkpoint` for exact continuation.** Rename `ExactCheckpoint` to
  `Checkpoint`, `ExactCheckpointWriter` to `CheckpointWriter`, and
  `read_exact_checkpoint` to `read_checkpoint`. Keep one generic checkpoint
  containing the solver, progress state, and authoritative evaluation
  counts. Keep capture, `CheckpointSink`, and `resume_from_checkpoint`
  independent of codecs so callers can attach their own writer and choose
  their format, fingerprint, and compatibility policy. Document the 4.0 name
  changes together with the state-only API migration.
- [x] **Give state-only snapshots explicit names.** Rename the existing
  `CheckpointWriter` to `StateSnapshotWriter` and the existing
  `read_checkpoint` to `read_state_snapshot`. Document how to load a
  snapshot and start a fresh run with `Executor::new`.
- [x] **Evaluate wincode for 4.x checkpoints.** Wincode through Serde resumes
  ndarray BFGS exactly. The adapter cannot encode the `u128` RNG position in
  CMA-ES. Keep Postcard as the built-in opt-in codec. See the [checkpoint
  codec
  results](crates/basin/tests/fixtures/checkpoint_codecs/README.md#wincode-through-serde).
- [x] **Expose Jacobian-product accounting in 4.0.** Custom solvers can request
  both products through `Problem` and budget them independently. See the
  [migration
  guide](web/src/guide/migrating-to-v4/index.md#evaluation-budgets) for the
  checkpoint format change.
- [x] **Make square finite-difference Hessians the default.** Infer the square
  matrix from the parameter backend while keeping Jacobian rows tied to the
  residual or constraint count. See the [Basin 4.0 migration
  guide](web/src/guide/migrating-to-v4/index.md#finite-difference-hessian-matrices)
  for dynamic-row Hessians and custom matrix builders.
- [x] **Make evaluation buffer reuse automatic.** Retain typed evaluation
  buffers by default. Robust adapters support residual-only and matrix-free
  problems and release their scratch lock before calling the problem. See
  the [Basin 4.0 migration
  guide](web/src/guide/migrating-to-v4/index.md#evaluation-buffer-reuse) for
  the constructor, type, and checkpoint changes.
- [x] **Keep CMA-ES eigen refresh at period 1 for Basin 4.0.** The automatic
  candidate missed the objective target on a bounded ill-conditioned
  ellipsoid that period 1 solved. See the [refresh
  comparison](crates/basin/benches/benchmarking.md#cma-es-refresh-adoption).
- [x] **Adopt in-place solver steps.** The follow-up benchmarks met the timing
  thresholds and the port passed the lifecycle checks. Manual steps return
  owned stop reports. See the [Basin 4.0 adoption
  check](crates/basin/benches/step_overhead/README.md#basin-40-adoption-check)
  and the [migration
  guide](web/src/guide/migrating-to-v4/index.md#in-place-solver-steps).

### Fix before tagging

- [ ] **Return a usable line-search result on exhaustion.** On
  `f(x) = 0.5x² + 1000 min(x, 0)^4` from `x = 1`, Wolfe with
  `alpha_init(0.75)`, curvature coefficient `0.1`, and `max_iter(1)`
  evaluates cost `0.03125` at step `0.75`, then returns the untested step
  `1.5`. Gradient descent accepts it and raises the cost from `0.5` to
  `62.625`. Moré–Thuente with `maxfev(0)` can return `Step(0)`, which
  gradient descent counts as a completed iteration at the same point.
  Reserve `Step` for deliberate unevaluated proposals. Return an evaluated,
  usable fallback or `Failed` on exhaustion, and preserve the positive-step
  warning behavior needed for L-BFGS-B reference parity. Update the existing
  Wolfe exhaustion test and cover both exits through gradient descent. See
  [Wolfe](crates/basin/src/line_search/wolfe.rs),
  [Moré–Thuente](crates/basin/src/line_search/more_thuente.rs), and [the
  line-search
  migration](web/src/guide/migrating-to-v4/index.md#line-searches).
- [ ] **Preserve Moré–Sorensen's default curvature search.** From `[0, 0]` on
  `x⁴ - 2x² + y²`, the new trust-region gradient check stops at cost `0`
  with zero Hessian requests. Disabling the check with
  `with_absolute_gradient_infinity_tolerance(None)` lets Moré–Sorensen
  accept a step to `[1, 0]` at cost `-1`. Let this strategy examine the
  model before default convergence. Keep the early check for the other
  strategies and document the behavior of an explicit gradient tolerance.
  Test a saddle and a stationary minimum. See the [trust-region
  driver](crates/basin/src/solver/trust_region.rs) and [migration
  guidance](web/src/guide/migrating-to-v4/index.md#trust-region-default-stationarity).
- [ ] **Handle missing inner objectives in Basin hopping.** A custom `WarmStart`
  can publish a `SelectedState` via `replace_without_cost`, then return a
  clean numerical stop. Basin hopping unwraps the optional cost during
  initialization and again during refinement. Route the stop before
  inspecting the record. Define a coherent fallback or stop at
  initialization and decline a later candidate with no objective. Test both
  entry points with a custom inner solver. See [Basin
  hopping](crates/basin/src/solver/basin_hopping.rs) and [inner
  composition](crates/basin/src/core/inner.rs).
- [ ] **Check concrete state types when reading snapshots.** A Postcard snapshot
  of `PointState<[f32; 2], f64>` with parameter `[1.0, 2.0]` successfully
  decodes as `PointState<f64, f64>` with parameter `2.000000473111868`. Add
  type metadata while the snapshot format is changing, using the exact
  checkpoint reader as a reference. Test that the two types with compatible
  byte layouts are distinguished, bump the format version, and update the
  migration guide. See [state
  snapshots](crates/basin/src/core/observer/state_snapshot.rs) and [exact
  checkpoints](crates/basin/src/core/checkpoint.rs).

### Public API decisions

- [ ] **Let initialization report a clean stop.** `Solver::init` can return
  state or a hard error. Basin hopping saves an inner application stop and
  reports it from `terminate`, where the outer boundary checks can override
  it. Reproduce with an inner stop closure that always returns
  `ApplicationStop` and an outer `max_iter(0)`. Give initialization a
  structured outcome with an optional stop, define precedence explicitly,
  and test both owned and borrowed execution. Document changes for custom
  solvers and decide whether to consolidate the legacy `terminate` hook into
  `check_convergence` as part of the migration. See
  [Solver](crates/basin/src/core/solver.rs),
  [Executor](crates/basin/src/core/executor.rs), and [Basin
  hopping](crates/basin/src/solver/basin_hopping.rs).
- [ ] **Design opt-in callback limits that return usable progress.** Existing
  evaluation budgets check at boundaries and permit initialization to
  consume more than the limit.
  [EGObox](https://github.com/relf/EGObox/blob/ea7f1b2d738dc8e45e8e78b40273184cf3941301/crates/gp/src/basin_optimizer.rs#L156-L193)
  raises a callback error and saves feasible trials separately.
  [Rustima](https://github.com/zongseung/rustima/blob/be4cb2e7ac950d61d140946d0ca07c76fe8d5fc6/rustima/crates/rustima-core/src/optimizer/lbfgsb.rs#L225-L266)
  copies the accepted point before each L-BFGS-B step because a callback
  error discards the state. Isolated ports of both adapters passed their
  existing tests on the 4.0 draft with these workarounds intact. Design a
  clean stop through the evaluation and solver contracts with access to
  coherent published progress. Specify how it works during initialization,
  line search, and nested or batched work. Preserve boundary-budget behavior
  and distinguish Basin request counts from application-defined work. In a
  Rustima-style fused probe, one real callback plus a refused attempt
  produced two cost and two gradient requests. Offer an exact checkpoint
  only if the solver and state still describe the same boundary. See [run
  controls](crates/basin/src/core/run_control.rs) and the existing item on
  internal evaluation accounting in [Deferred design](#deferred-design).
- [ ] **Require one selection publication hook.** The default
  `publish_selection` calls the required `update_best` and returns `None`. A
  custom state can publish an improved record and silently miss both
  `NewBest` and `SelectionChanged` observers. Require
  `publish_selection() -> Option<SelectionChange>` and retire `update_best`.
  Document how to report an objective improvement, a solver-selected point,
  or no change. Test custom-state observers and checkpoint sinks, including
  publication on initialization and partial steps. See
  [State](crates/basin/src/core/state.rs) and
  [Executor](crates/basin/src/core/executor.rs).
- [ ] **Use authoritative counts in result getters.** A legal custom
  `CountsMirror` that maps cost to total work can report
  `result.cost_evals() == 3` and `result.counts.cost_evals == 2` for the
  same run. Return the raw category from result convenience getters or
  retire them. Keep mirroring for state storage, migrate aggregates to
  `EvalCounts::total_work()` or explicit application logic, and audit the
  convergence cache's use of the mapped count. See
  [Executor](crates/basin/src/core/executor.rs) and [shared
  convergence](crates/basin/src/core/convergence.rs).
- [ ] **Count nonlinear constraint work separately.** Nonlinear constraint
  values and Jacobians currently share `Residual` and `Jacobian` budgets
  with least-squares callbacks. Give each constraint family its own category
  so callers can budget each independently. Migrate users of residual
  budgets in constrained solvers and update count roll-up, checkpoint
  formats, and termination evidence. Check fused and failed callbacks and
  nested runs. See [evaluation kinds](crates/basin/src/core/problem.rs) and
  [constraint evaluation](crates/basin/src/core/constraint/evaluation.rs).
- [ ] **Make L-BFGS and L-BFGS-B constructors explicit.** Today `Lbfgs::new()`
  selects L-BFGS-B and callers add `.unbounded()` to get L-BFGS. Give the
  two modes separate public entry points, for example
  `Lbfgs::unconstrained()` and `Lbfgsb::new()`. Retire the ambiguous
  constructor spellings with a compile-time migration. A default flip would
  let existing bounded calls compile and silently ignore their constraints.
  Preserve the shared implementation and check both standard and custom
  line-search construction, the solver catalog, and the WASM consumer. See
  [L-BFGS constructors](crates/basin/src/solver/lbfgs.rs).
- [ ] **Hide trust-region scratch types from public annotations.** The fourth
  type argument currently describes internal storage.
  `TrustRegion<Steihaug, F, MatrixFree>` defaults to Hessian buffers and
  cannot solve, while the working spelling appends `()`. Exact and
  least-squares modes also expose their workspace types. Move storage behind
  the model mode, with annotations naming inputs such as `ExactHessian<M>`.
  Check inference, explicit annotations, and buffer reuse after checkpoint
  restoration. See [TrustRegion](crates/basin/src/solver/trust_region.rs)
  and [the documented
  annotations](web/src/guide/migrating-to-v4/index.md#evaluation-buffer-reuse).
- [ ] **Use the existing infinity-norm capability in BFGS.** A custom vector
  implementing `NormInfinity` can skip the 4.0 stationarity default because
  `DenseBackend::dense_norm_infinity` defaults to `None`. Require
  `NormInfinity` for solving and use `DenseBackend` for matrix inference. An
  explicitly supplied matrix should work with a vector that has no default
  matrix association. Test that a custom vector near stationarity stops at
  iteration zero. See [BFGS](crates/basin/src/solver/bfgs.rs) and
  [DenseBackend](crates/basin/src/core/math/linalg.rs).
- [ ] **Make borrowing a problem straightforward.** EGObox, Sojourn, Stochastic
  RS, and Basin's benchmark crate implement problem traits directly for
  references to reuse a problem. Calling
  `Executor::from_start(&problem, ...)` fails if only the owned type
  implements the traits. Choose blanket reference forwarding in 4.0 or an
  additive borrowing adapter. Blanket impls can overlap downstream impls for
  the owned type and its reference. Preserve fused, in-place, and constraint
  callbacks through whichever route is selected. See the [EGObox reference
  impls](https://github.com/relf/EGObox/blob/ea7f1b2d738dc8e45e8e78b40273184cf3941301/crates/gp/src/basin_optimizer.rs#L197-L235)
  and [Basin benchmark](crates/competitor-bench/src/lbfgsb.rs).
- [ ] **Support scoped hooks and solver-aware borrowed stops.** Even
  `LocalHooks` requires `'static`, so collecting a built-in history after a
  solve uses a shared wrapper. Support borrowing a local history or closure
  for the run's lifetime. Consider a scoped API if changing the existing
  hook mode types would widen the migration. The owned `stop_when_solver`
  gives access to COBYLA's radius. EGObox still uses a solver wrapper in the
  borrowed driver to stop on typed convergence at radius changes. Use that
  wrapper and a borrowed history as integration fixtures. See the [history
  test](crates/basin/tests/starter_observers.rs) and [EGObox stopping
  adapter](https://github.com/relf/EGObox/blob/ea7f1b2d738dc8e45e8e78b40273184cf3941301/crates/gp/src/basin_optimizer.rs#L499-L568).
- [ ] **Unify root-finding errors.** Brent alone returns `BrentRootError`, which
  duplicates four variants of `RootError`. Return the common error type and
  decide whether to keep the old name as a deprecated alias. Check matching
  on typed callback errors and invalid brackets. See
  [Brent](crates/basin/src/root/brent.rs) and
  [RootError](crates/basin/src/root/error.rs).
- [ ] **Name tolerance setters after their tests.** LM and Gauss–Newton use
  `with_absolute_gradient_tolerance` for the infinity norm, while the shared
  setter with that name uses the Euclidean norm. LM's
  `with_relative_step_tolerance` measures the attempted step, while the
  shared setter measures changes between published iterates. Use names that
  expose those distinctions and document the old-to-new mapping. See
  [LM](crates/basin/src/solver/levenberg_marquardt.rs) and [shared
  builders](crates/basin/src/core/convergence/builders.rs).
- [ ] **Document History's optional costs in the migration guide.** Both
  `records()` and `into_records()` now return `(u64, Option<F>, Option<F>)`
  entries. Show how callers handle a missing current or selected cost
  separately from an evaluated non-finite value. See
  [History](crates/basin/src/core/observer/history.rs) and [checked
  progress](web/src/guide/migrating-to-v4/index.md#checked-progress-records).

## Solvers and integrations

These priorities come from comparing Basin with the [SciPy optimization
catalog](https://docs.scipy.org/doc/scipy/reference/optimize.html). Favor
capabilities that help downstream integrations. Preserve Basin 1.x APIs and
behavior, the default WASM build, and honest backend support. Validate new
numerical work against analytic cases and reference implementations.

### Default stopping criteria for local solvers

Investigate each solver independently. Compare the current Basin default, the
three linked peer defaults applied to Basin, and both curated candidates. Use
the same starts, backend, and executor budgets. Compare termination reasons,
objective and solution error, stationarity, and evaluation counts in `f32` and
`f64`. Include exact and nearly stationary starts, ill-conditioned problems, and
rescaled objectives. Keep the chosen test configurable and document any change
to the default.

For the curated candidates, let `s` be the stationarity measure named in the
item, `s0` its value at the initial iterate, and `ε` the scalar type's machine
epsilon:

1. Absolute only. Stop at `s <= a`, where `a = max(1e-8, 32ε)`.
2. Absolute or relative to the initial iterate. Stop at
   `s <= max(a, 1e-6 * s0)`. Include a large initial gradient to check for
   premature convergence.

- [x] **Set a default stationarity test for `Bfgs`.** The adopted gradient
  infinity-norm thresholds are `1e-8` in `f64` and `1e-6` in `f32`. See the
  [benchmark
  results](crates/basin/benches/benchmarking.md#bfgs-stationarity). The
  check runs before the line search, including at the initial point.
  - SciPy BFGS uses a gradient infinity-norm tolerance of `1e-5`. [SciPy
    source](https://raw.githubusercontent.com/scipy/scipy/main/scipy/optimize/_optimize.py)
  - Optim.jl BFGS uses a gradient infinity-norm tolerance of `1e-8`. [Optim.jl
    options](https://julianlsolvers.github.io/Optim.jl/stable/user/config/#Termination)
  - R `optim(method = "BFGS")` uses an objective-improvement threshold of
    `reltol * (abs(f_prev) + reltol)`, with `reltol = sqrt(ε_f64)`. [R objective
    tolerance](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/optim.html)

- [x] **Set a default stationarity test for unbounded `Lbfgs`.** The adopted
  gradient infinity-norm thresholds are `1e-8` in `f64` and `1e-6` in `f32`.
  The check runs before the line search, including at the initial point. See
  the [benchmark
  results](crates/basin/benches/benchmarking.md#l-bfgs-stationarity).
  - Argmin L-BFGS stops when the Euclidean gradient norm is below `sqrt(ε)` or
    absolute accepted cost change is below `ε`. [Argmin
    source](https://docs.rs/argmin/latest/src/argmin/solver/quasinewton/lbfgs.rs.html)
  - libLBFGS scales its Euclidean gradient threshold by the parameter norm,
    using `1e-5 * max(1, norm2(x))`. [libLBFGS
    parameters](https://github.com/chokkan/liblbfgs/blob/master/include/lbfgs.h)
  - Optim.jl L-BFGS uses a gradient infinity-norm tolerance of `1e-8`. [Optim.jl
    options](https://julianlsolvers.github.io/Optim.jl/stable/user/config/#Termination)

- [x] **Set a positive default stationarity tolerance for `NonlinearCg`.** The
  adopted gradient infinity-norm thresholds are `1e-8` in `f64` and `1e-6`
  in `f32`. The check runs before the line search, including at the initial
  point.
  - SciPy CG uses a gradient infinity-norm tolerance of `1e-5`. [SciPy
    source](https://raw.githubusercontent.com/scipy/scipy/main/scipy/optimize/_optimize.py)
  - Optim.jl conjugate gradient uses a gradient infinity-norm tolerance of
    `1e-8`. [Optim.jl
    options](https://julianlsolvers.github.io/Optim.jl/stable/user/config/#Termination)
  - PETSc TAO CG tests the Euclidean gradient norm and the norm divided by
    `abs(f)` when the objective is nonzero. Both tolerances default to `1e-8` in
    double precision and `1e-5` in single precision. [TAO CG
    source](https://petsc.org/main/src/tao/unconstrained/impls/cg/taocg.c.html)
    [TAO convergence
    defaults](https://petsc.org/main/src/tao/interface/taosolver.c.html)

- [x] **Set a positive default stationarity tolerance for `TrustRegion`.**
  Exact-Hessian, matrix-free, and Gauss–Newton modes check the gradient
  infinity norm before solving a subproblem. The threshold is `1e-6` in
  `f32` and `1e-8` in `f64`. See the [benchmark
  results](crates/basin/benches/benchmarking.md#trust-region-stationarity).
  - SciPy's trust-region Newton driver uses a Euclidean gradient tolerance of
    `1e-4`. [SciPy
    source](https://raw.githubusercontent.com/scipy/scipy/main/scipy/optimize/_trustregion.py)
  - Optim.jl's trust-region Newton solver uses the common gradient infinity-norm
    tolerance of `1e-8`. [Optim.jl
    options](https://julianlsolvers.github.io/Optim.jl/stable/user/config/#Termination)
  - MATLAB `fminunc` trust-region uses an absolute gradient infinity-norm
    tolerance of `1e-6`. Compare that test in isolation. [MATLAB fminunc
    options](https://www.mathworks.com/help/optim/ug/fminunc.html) [MATLAB
    tolerance
    details](https://www.mathworks.com/help/optim/ug/tolerance-details.html)

- [x] **Set a default stationarity test for `GradientDescent`.** Check the full
  gradient infinity norm at the starting point and after each step,
  including with line searches and momentum. The threshold is `1e-8` in
  `f64` and `1e-6` in `f32`.
  - Optim.jl gradient descent uses a gradient infinity-norm tolerance of `1e-8`.
    [Optim.jl
    options](https://julianlsolvers.github.io/Optim.jl/stable/user/config/#Termination)
  - JAXopt gradient descent uses `1e-3` on its Euclidean update residual divided
    by the solver's reported step size. [JAXopt
    defaults](https://jaxopt.github.io/stable/_autosummary/jaxopt.GradientDescent.html)
    [Residual
    implementation](https://github.com/google/jaxopt/blob/main/jaxopt/_src/proximal_gradient.py)
  - Ceres's general gradient solver provides a related stationarity reference.
    For unconstrained Euclidean parameters its gradient infinity-norm tolerance
    is `1e-10`. Compare that test in isolation. [Ceres gradient solver
    options](https://ceres-solver.readthedocs.io/latest/gradient_solver.html)

- [x] **Set a default stationarity test for `ProjectedGradientDescent`.** Check
  `norm_inf(x - project(x - g))` before each step, including at the
  projected starting point. The threshold is `1e-8` in `f64` and `1e-6` in
  `f32`.
  - R BB's spectral projected gradient solver uses `1e-5` for the
    projected-gradient infinity norm and `1e-10` for absolute objective change.
    [BB package
    manual](https://stat.ethz.ch/CRAN/web/packages/BB/BB.pdf#page=20)
  - JAXopt projected gradient uses `1e-3` on its Euclidean projected update
    residual divided by the solver's reported step size. [JAXopt
    defaults](https://jaxopt.github.io/stable/_autosummary/jaxopt.ProjectedGradient.html)
    [Residual
    implementation](https://github.com/google/jaxopt/blob/main/jaxopt/_src/proximal_gradient.py)
  - Ceres's bound-constrained least-squares solver provides a related reference.
    Its unit-step projected-gradient infinity-norm tolerance is `1e-10`. Compare
    that test in isolation. [Ceres least-squares
    options](https://ceres-solver.readthedocs.io/latest/nnls_solving.html)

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
- [ ] **Evaluate MossA's reflective least-squares optimizations.** Benchmark QR
  compression for tall Jacobians and the other vendored optimizations
  against stock Basin. Use the measured mixture and velocity calibration
  fixtures to check runtime, fit quality, and the direct SVD fallback.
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

- [x] **Publish the existing LM and COBYLA comparisons.** The competitor page
  shows exponential-fit LM against `levenberg-marquardt` and a constrained
  quadratic against `cobyla`, using 11 repeated convergence traces. Exposed
  settings match where possible, with algorithm differences documented.
  COBYLA reports best feasible objective and trial violation separately.
  Broader aggregate reporting remains part of the publication prerequisites
  above.

- [ ] **Expand comparisons using existing argmin and NLopt dependencies.** Use
  [argmin](https://docs.rs/argmin/0.11.0/argmin/solver/index.html) and the C
  implementations exposed through the existing [`nlopt` Rust
  bindings](https://docs.rs/nlopt/0.8.1/nlopt/). Start with bounded BOBYQA
  and constrained SLSQP. For constrained comparisons, check feasibility,
  stationarity, and complementarity where available.

  - [ ] **Compare bounded BOBYQA against NLopt.**
  - [x] **Compare constrained SLSQP against NLopt.** The [HS71 and constrained
    quadratic
    comparison](crates/basin/benches/benchmarking.md#slsqp-against-nlopt)
    validates the returned points and compares KKT evidence.
  - [x] **Compare BFGS against argmin.** Published 100-variable Rosenbrock
    traces with matched identity seeds and Moré–Thuente settings, callback
    counts, and independent returned-objective checks.
  - [x] **Compare nonlinear CG against argmin with PR+.** Added local Criterion
    timings and published objective traces on 100-variable Rosenbrock.
  - [ ] **Compare trust-region Steihaug against argmin.**
  - [ ] **Compare trust-region dogleg against argmin.**
  - [ ] **Compare particle swarm against argmin.** Reuse the existing PSO
    reference fixture, checking initialization, topology, and boundary
    handling before claiming a matched comparison.
  - [ ] **Compare Gauss-Newton against argmin.**
  - [ ] **Compare scalar methods against argmin.**
  - [x] **Compare COBYLA against NLopt.** Added native NLopt to the migration
    workload timings and verification, plus the published 30-variable
    constrained quadratic traces. Match starts, objective budgets, and
    radii; report feasibility, callback counts, and termination separately.
  - [ ] **Compare DIRECT against NLopt.** Distinguish the DIRECT variants.
  - [ ] **Compare augmented Lagrangian methods against NLopt.** Match inner
    solvers and account for all nested evaluation work.
  - [ ] **Add the `slsqp` crate as another Rust reference.** Record its shared
    NLopt lineage.

- [x] **Add bounded least squares against `rmpfit`.** The [MPFIT
  comparison](crates/basin/benches/benchmarking.md#least-squares-against-mpfit)
  covers Basin's LM, bounded LM, and TRF on the NIST fits and uses analytic
  fits to test active bounds, fixed coordinates, and Jacobian recovery. It
  compares RSS and records the scaling and stopping tests for each method.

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
- [x] **Evaluate the Rust `dogleg` least-squares solver.** [`dogleg`
  0.1.1](https://docs.rs/dogleg/0.1.1/dogleg/) implements Powell's
  least-squares dogleg method with nalgebra and faer backends and an adapter
  for `levenberg-marquardt` problems. See the [NIST benchmark
  results](https://basin.rs/benchmarks/competitors/#powell-dogleg-on-nist-least-squares).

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

### Executor results

- [x] **Expose checked access to the incumbent.** A successful BFGS run with
  `max_iter(0)` can return without an incumbent when the starting objective
  is `+∞`. Calling `best_param()` on that result panics. Document the panic
  condition and add a checked accessor on executor results backed by
  `IncumbentState::incumbent_record()`. Add a regression test for a run that
  returns without an incumbent.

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

- [x] **Establish finite-difference benchmarks.** Add focused cases for
  gradients, rectangular Jacobians, Hessians, and Hessian-vector products,
  covering owned and `*_into` calls, cheap and expensive callbacks, and
  small and large dimensions. Compare sequential builds with `parallel` at
  one and multiple threads. Measure raw callback counts and allocations
  separately from uninstrumented timings, including repeated calls with
  reused outputs. See the [benchmark
  protocol](crates/competitor-bench/NUMDIFF.md).
- [x] **Reuse base costs in fused derivative calls.** Pass the cost already
  computed by `cost_and_gradient_into` into forward-gradient and bounded
  probe kernels. Share it with the Hessian in the three-output callback, and
  route owned fused methods through the same implementation. An unbounded
  forward cost-and-gradient request should use `n + 1` underlying cost calls
  instead of `n + 2`. Add callback-count and numerical regression tests for
  both wrappers, stencil choices, and empty parameter vectors.
- [x] **Remove redundant Hessian assembly storage.** Both Hessian kernels
  allocate explicit upper-triangle index pairs, packed values, and a full
  temporary matrix before filling the output. Generate indices implicitly or
  in row blocks, and fill the backend matrix from packed values directly.
  Compare allocation counts, requested bytes, and timings at larger `n`;
  preserve exact symmetry and each entry's arithmetic order.
- [x] **Use scalar probe results for bounded gradients.** Replace the `vec![f]`
  callback adapter and one-element column vectors with a scalar kernel that
  shares the bound-aware stencil rules. Cover `f32` and `f64`, fixed
  coordinates, adjacent-float bounds, and one-sided central stencils.
  Measure allocations with a cheap objective to expose the adapter overhead.
- [x] **Reduce gradient result staging.** Stage up to 32 scalar results on the
  stack and allocate larger buffers at their final size. Fill parallel
  staging slots directly instead of collecting per-task result vectors. Keep
  output publication after successful probes to preserve shape replacement
  and unchanged outputs on errors. Benchmarked repeated calls with sized
  outputs on all four backends, sequentially and with Rayon.
- [x] **Reduce sequential Jacobian column allocation and copying.** Unbounded
  forward and central Jacobians stage scalar columns in one padded buffer,
  reusing residual probe storage without per-column backend clones. Padding
  avoids the measured tall-matrix regression of an unpadded buffer. Tall and
  wide workloads cover all four backends, owned and reused outputs, and
  callbacks overriding `residual_into`. Regression tests cover probe counts,
  arithmetic order, shape checks, and output publication on errors. Parallel
  block staging regressed several workloads; retain its existing path and
  revisit result staging with the task-granularity work below.
- [x] **Reuse HVP probe and gradient scratch.** The HVP helpers clone `x` to
  construct directional probes and temporary gradients on every call.
  Measure repeated products at one point and assess reusing those buffers
  through caller-owned scratch where justified. Preserve zero-direction
  behavior, output resizing, thread safety, and the wrappers' existing
  `Clone` and `Copy` contracts.
- [x] **Avoid one-worker Jacobian and Hessian scheduling overhead.** Range maps
  use one scratch value and an ordinary loop when the current Rayon pool has
  one worker. Unbounded Jacobians reuse the padded sequential kernels in
  that case. Preserve stencil arithmetic, probe counts, error propagation,
  and output publication. The verifier now counts vector-clone requests
  separately from callback work, allocations, and timing. Keep gradient
  staging unchanged: a direct loop improved small cases but regressed an
  expensive large case.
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
- [x] **Remove forward-Hessian probe barriers.** Base, single-coordinate, and
  two-coordinate evaluations share one ordered batch, then form the
  differences. Fused calls reuse their base. Tests preserve exact probe
  sets, bitwise results, and output publication on errors. Low-dimensional
  cheap, expensive, and uneven callbacks were compared on 1, 2, 4, and 8
  workers with unchanged probe counts. Small multi-dimensional and costly 1D
  cases benefit; cheap 1D callbacks now pay pool overhead.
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

### Line-search API prototype

The [bounded L-BFGS-B tests](crates/basin/tests/lbfgsb_line_search_bounds.rs)
use custom strategies that probe the same feasible trial. Including
initialization, the step-only strategy uses three cost and two gradient
requests. The solver reevaluates the cost because the strategy returns only the
step. Returning either the trial cost or the full evaluation uses two cost and
two gradient requests. A soft failure after the trial cost uses two cost and one
gradient request, preserves the current and best records, and completes zero
iterations.

The [projected gradient descent
tests](crates/basin/src/solver/projected_gradient_descent/line_search_tests.rs)
exercise projected Armijo on a quadratic defined only inside the box. The search
skips duplicate projected trials, tests sufficient decrease using the actual
displacement, and publishes the accepted evaluation. Including initialization,
cost-first and fused modes each use four cost requests. They use two and four
gradient requests respectively. Exhaustion preserves the seed record and
publishes the attempted work. A callback error at a feasible trial reaches the
caller with its original type.

### Iterative-TRF API prototype

- [x] **Prove an operator-only reflective model and robust composition.** The
  [executable
  prototype](crates/basin/src/core/least_squares/iterative_trf_api_prototype.rs)
  is a test-only child of the robust least-squares module. It exercises
  Basin's public product callbacks and counters. Existing dense
  `TrustRegionReflective` keeps its constructor, bounds, and behavior.

Use separate `JacobianProduct: Residual` and
`TransposeJacobianProduct: Residual` capabilities. Their signatures are
`jacobian_product(&self, x: &Self::Param, v: &Self::Param) -> Result<Self::Output, Self::Error>`
and
`transpose_jacobian_product(&self, x: &Self::Param, v: &Self::Output) -> Result<Self::Param, Self::Error>`.
Neither extends `Jacobian` nor introduces a matrix associated type. Products
differentiate the raw residual at `x`; they are pure and linear in `v`. Residual
length stays fixed during a solve. Parameter and residual spaces may use
distinct vector types and lengths. Do not blanket-implement the capabilities for
every `Jacobian`: an explicit dense-product adapter can provide that convenience
without blocking custom analytic products on problems that also supply a dense
Jacobian.

The intended production entry is a separate
`IterativeTrustRegionReflective<F = f64>` with `PointState<V, F>` and the
existing box-problem declaration. It will require both product capabilities and
vector operations, without `Jacobian`, `MatrixIndex`, `ScaleRowsInPlace`, matrix
factorization, or matrix-entry access. This experiment implements model
preparation and operator consumption. A deterministic test driver exercises the
executor lifecycle. Production LSMR tolerances, iteration limits, and
regularization must be explicit algorithm controls. Automatic Jacobian-column
scaling would require a separate capability or explicit user scales; it must not
introduce a hidden matrix-entry requirement.

The prototype establishes these contracts:

- The model freezes the accepted parameter and robust row factors. A borrowed
  linearization ties them to one counted objective. Repeated products and trial
  residual evaluations retain that model; accepting another point rebuilds it.
  Production solver-owned workspace must preserve this rule across rejected
  trials and exact continuation.
- Raw and `RobustLeastSquares` evaluations use separate internal capability
  implementations, as the dense NLLS drivers do. The robust adapter continues to
  expose its true objective rather than implementing `Residual`. The prototype
  reuses its existing loss and scale calculations: with row factors `a` and
  model residual `r_tilde`, the actions are `diag(a) J v` and `J^T diag(a) u`.
  Thus their composition supplies safeguarded curvature, while applying the
  transpose to `r_tilde` gives the robust gradient. Trial reductions use the
  true robust cost, not the model residual norm.
- The reflective augmented operator has actions for
  `A = [diag(a) J diag(d); diag(sqrt(c))]` and its transpose. Its two output
  blocks occupy residual and parameter space. Fixed coordinates use `d = c = 0`.
  These actions provide the inputs needed by LSMR and a small subspace model
  using vector storage, with no materialized normal matrix. Tests supply the
  scaling diagonals; the production driver must compute Coleman–Li scaling,
  eliminate fixed coordinates, and select feasible steps.
- Count attempted raw residual, Jv, and transpose-Jacobian requests separately,
  before invoking callbacks, including failures. Robust weighting adds no
  evaluations. Do not charge matrix `jacobian_evals` for products. Internal
  probes stay excluded under the existing wrapper-boundary contract. The
  prototype exercises raw budgets, state mirrors, inner-run deltas and merges,
  and exact checkpoint resume.
- Typed scratch belongs to each test execution. An owned callback seeds each
  output, and later requests use the matching in-place callback. The dense
  custom-matrix probe preserves fused dispatch. Concurrent evaluations share an
  immutable robust problem and have independent scratch.
- Callback errors propagate unchanged. Invalid initial residuals or loss models
  cannot produce a linearization; non-finite trial residuals yield infinite cost
  without replacing the model. Shape and non-finite derivative guards are
  assertions in this model consumer. The production driver must map numerical
  failures to its structured failure reports.

Analytic checks cover rectangular nonlinear products, adjoints, augmented
curvature, fixed coordinates, all five built-in losses at nonunit scale,
rejected trial reuse, refreshed accepted points, and attempted-request counts.
Tests run both precisions on every enabled dense backend version and also use
distinct Rust types for parameter and residual space. Run
`cargo test -p basin --lib iterative_trf_api_prototype`, optionally adding
`--features nalgebra,ndarray,faer`.

The operator design follows [SciPy 1.16.2's TRF
implementation](https://github.com/scipy/scipy/blob/v1.16.2/scipy/optimize/_lsq/trf.py)
and [its operator and robust-scaling
helpers](https://github.com/scipy/scipy/blob/v1.16.2/scipy/optimize/_lsq/common.py).
LSMR, the two-dimensional subspace solve, reflective step selection, sparse
adapters, and coloring remain future work. Numerical convergence and large-scale
performance still need validation.

### Constrained-DE API prototype

- [x] **Prove selection-aware population storage and constrained injection.**
  The [executable
  prototype](crates/basin/tests/constrained_de_api_prototype.rs) uses the
  real executor, inner executor, canonical problem declarations, and
  evaluation counters. Its support types remain test-only. Scripted
  populations exercise selection without implementing mutation or sampling.

The additive production path is a separate `ConstrainedDe<F>` constructed with
`ConstrainedDe::new(de: De<F>)`, paired with `SelectedPopulationProgress<V, F>`.
A sibling
`ConstrainedDeInject::with_inner_solver(outer: ConstrainedDe<F>, inner: I)` can
compose local refinement. These are proposed signatures, not public exports.
Ordinary `De`, `DeInject`, and `PopulationProgress` retain their existing types
and behavior.

The prototype establishes these contracts:

- Member records pair parameters with componentwise violations and an optional
  objective. Checked replacement validates the entire population before changing
  it and retains member order. A separate population capability exposes these
  records without promising a cost for every member. Seeds have no evaluated
  records.
- Feasible members have evaluated objectives. Before feasibility, the selected
  member can publish its point and violations with zero objective calls. Checked
  objective records remain unavailable until their matching point has an
  evaluated objective. A test-only opt-in evaluates an infeasible representative
  to exercise callback errors and higher-cost feasible replacements.
- Feasible trials beat infeasible members. Feasible pairs compare objective
  values; infeasible pairs use componentwise non-worsening violations, following
  [SciPy 1.16.2's Lampinen-based
  selection](https://github.com/scipy/scipy/blob/v1.16.2/scipy/optimize/_differentialevolution.py).
  Representatives use the lowest feasible objective or, before feasibility, the
  smallest unscaled sum of violations. Exact ranking ties retain the historical
  incumbent. This sum is a prototype policy, not a common constraint-reporting
  norm.
- Explicit selection events retain independent point, objective, and violation
  snapshots. The executor stamps iteration and all raw counts at publication,
  including clean mid-step stops. Republishing a selection preserves its age.
  The state exposes checked selections. It has no objective-ordered selection or
  population capability, so objective targets and stalls cannot attach to it.
- An injection inner must accept the original constrained problem. Seeds follow
  the representative ranking. A consumable run can supply a selected point with
  or without an objective. The outer solver repairs it to the box, rechecks
  feasibility, evaluates the objective if feasible, and applies the same trial
  selection rule. With no selection, the existing member stays in place. The
  inner must honor the nonlinear blocks.
- Nonempty nonlinear callback attempts charge `residual_evals`, including
  failures and malformed output. Zero-count blocks skip callbacks. Objective and
  derivative calls preserve their existing categories. Same-problem inner
  execution shares the outer wrapper and never adds its counts twice.
- Fresh initialization reevaluates member seeds and resets script position and
  bookkeeping. Exact checkpoints preserve the script position, members,
  refinement schedule, inner solver, selection metadata, and counts. A
  checkpoint taken before the first objective call resumes with the same
  callback sequence and selection history as an uninterrupted run. Tests cover
  both precisions on all four dense backends and serialized `Vec` checkpoints.

The fixture exercises finite boxes and nonlinear inequalities. Other constraint
blocks, feasibility tolerances, production mutation and sampling, and nonlinear
relaxation adapters remain future work. The `De` configuration is retained as
opaque input to the wrapper; the script does not interpret its settings or
exercise its RNG. Run the experiment with
`cargo test -p basin --test constrained_de_api_prototype`, optionally adding
`--features nalgebra,ndarray,faer,serde,parallel`.

### Integer-domain API prototype

- [x] **Prove an additive domain declaration and safe local refinement.** The
  [executable
  prototype](crates/basin/src/core/constraint/model/integer_domain_api_prototype.rs)
  extends the sealed canonical declaration inside a test-only child module.
  It uses the real problem traits, adapters, executor, and inner executor.
  No prototype types or methods enter the public API.

Integrality belongs in the canonical problem-side declaration, alongside bounds
and constraint blocks. The proposed public spelling is
`ConstraintSet<B, L, N, D = ContinuousDomain>`, with an explicit builder that
changes the domain type. Existing declarations retain their continuous meaning.
Do not add a required `Domain` associated type to every problem.

The prototype wraps the existing constraint set in
`DomainConstraints<C, D = ContinuousDomain>` rather than changing the public
`ConstraintSet` type. This demonstrates a separate additive implementation path
through the sealed `ConstraintDescription` trait. It does not prove source or
serialization compatibility for the proposed fourth parameter. Production
integration must check generic builders, borrowed views, and serialization
before choosing that spelling. Existing continuous declarations and DE runs
remain unchanged in this experiment.

The prototype establishes these contracts:

- Bounds describe intervals; a separate coordinate mask declares integrality.
  The mask and bounds have the parameter's length and remain fixed during a
  solve. A borrowed declaration shares both the original bounds and mask.
  Replacing bounds preserves the domain block. Finite-difference and robust-loss
  adapters preserve the complete declaration and its type.
- Constraint-aware solvers reject unsupported integer declarations through their
  trait bounds. Compile-time checks cover continuous DE, projected Nelder-Mead,
  `DeInject`, and `RelaxedInner`, including relaxed injection. Ordinary
  unconstrained solvers ignore these declarations and may evaluate fractional
  coordinates. The box-relaxation adapter is not permission to discard an
  integer domain. Future constraint transformations must consume only blocks
  they support and retain any unconsumed domain declaration.
- Initialization validates finite, ordered bounds and requires
  `ceil(lower) <= floor(upper)` for every integer coordinate. The effective
  integer endpoints must lie in the consecutive exactly representable range:
  `[-2^24, 2^24]` for `f32` and `[-2^53, 2^53]` for `f64`. This deliberately
  conservative prototype policy rejects wider integer intervals, including
  singletons outside that range. Seeds must already satisfy bounds and
  integrality; validation never silently rounds them or evaluates the objective.
- Continuous local refinement requires an explicit adapter that fixes integer
  coordinates at the selected member's values. The prototype eliminates those
  coordinates and fixed continuous coordinates, runs projected Nelder-Mead on
  the remaining box, and reconstructs the full parameter before every callback.
  All-integer or otherwise fully fixed problems skip refinement without
  evaluations. Rounding only the returned point is insufficient because
  intermediate callbacks must also preserve integrality.
- The adapter preserves original callback errors and folds its evaluation counts
  into the outer problem exactly once, including failing attempts. Refinement
  returns its inner termination report with the matching point and cost. An
  iteration limit retains partial progress; production injection must apply the
  normal explicit inner-stop policy and outer selection rule.

Tests exercise both precisions on each enabled dense backend version. Run
`cargo test -p basin --lib integer_domain_api_prototype`, optionally adding
`--features nalgebra,ndarray,faer,parallel,serde`.

Production integer-aware DE, integer sampling and mutation repair, integer
checkpoint storage, nonlinear constrained refinement, and derivative-based
reduced problems remain future work. An explicit continuous relaxation that
allows fractional objective calls would require its own problem transformation
and callback-domain contract; `RelaxedInner` does not provide that contract.

### State API prototype

- [x] **Prototype shared progress states with solver-owned machinery.** Follow
  the [shared progress state
  contracts](crates/basin/src/core/state/progress.rs). Exercise BFGS and
  L-BFGS for ownership and backend inference, Nelder-Mead for observation,
  and simulated annealing for continuation. Preserve Basin 1.x public APIs
  and behavior while evaluating compatible additions.

#### Acceptance checks

Covered by the [executable prototype](crates/basin/tests/state_api_prototype.rs)
and its test-only support modules:

- [x] An external test solver updates shared first-order storage through public
  methods and obtains correct executor bookkeeping without custom state
  code.
- [x] Checked access distinguishes a seed, an evaluated rejected point, and an
  incumbent. Missing gradients cannot silently disable an attached check.
  Invalid structural updates preserve the previous record. Solver-owned
  memory capacity and explicit scale/simplex inputs have one construction
  path.
- [x] Nonmonotone iterations and complete population replacement preserve
  matching historical point/cost records. Equal costs retain metadata; NaN
  and positive infinity cannot poison incumbent selection; negative infinity
  does not establish unboundedness. CMA-ES considers mean and samples.
  Selection changes are explicit events, not inferred from iteration
  numbers.
- [x] A constrained transition to a higher-cost feasible incumbent preserves the
  solver's selection. Cost-only controls cannot treat an infeasible
  incumbent as a successful objective target.
- [x] Scalar, fused, batch, nested, and failing evaluations preserve raw counts.
  Mid-step publication stamps the final charged count without adding an
  iteration. Repeated boundary observation does not refresh incumbent age.
  Batches charge submitted work even on failure; fused calls charge each
  category. Shared-wrapper inner runs use deltas, and adapter counts merge
  once.
- [x] Reusing a solver for a fresh run agrees with fresh construction, including
  after a dimension change. Point warm starts reevaluate the point and reset
  momentum, model history, and convergence history. Independent chains use
  explicit seeds without consuming a prototype's live RNG.
- [x] Pausing and resuming BFGS/L-BFGS and deterministic seeded annealing
  reproduces uninterrupted evaluations and iterates, including
  iteration-zero checkpoints and stateful convergence checks. Hard errors do
  not publish partial state.
- [x] Nelder-Mead observation uses authoritative simplex storage without a
  second full copy. Final model access and checkpoint extraction consume
  ownership without imposing `Clone` or serialization on the solver.
- [x] Construction and the selected capability bounds work on every claimed
  backend, preserve `f32` round trips and the default WASM build, and keep
  matrix inference practical at ordinary BFGS call sites.

#### Findings and remaining design work

The ownership split works across the four backends and both scalar types. BFGS
infers its matrix through a backend association and accepts an explicit
override. Existing observers borrow the shared simplex, and owned checkpoints
preserve model, RNG, neighbor, and convergence history. Population updates
preserve member order so solver-owned per-member data stays aligned.

Before adding production APIs, settle the public home of the matrix association
and rank-update capability (currently a test-local adapter), factories for
resetting configured components, and integration with execution controls. The
algorithm adapters cover unbounded L-BFGS, classical Nelder-Mead, and annealing
without reannealing; serialization and performance remain migration work. Run
the prototype with `cargo test -p basin --test state_api_prototype` and the
desired backend features.

## Deferred design

- [ ] **Add opt-in internal evaluation accounting when a consumer needs it.**
  Report underlying cost and residual probes separately from existing
  callback-request counters, including any savings from Jacobian coloring.
  Define accounting for failed and submitted probes, parallel evaluation,
  fused callbacks, and composed adapters without double counting. Preserve
  the existing meanings of `EvalCounts`, `total_work`, and evaluation
  budgets.
