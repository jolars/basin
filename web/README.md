# Published benchmarks

## Competitors

How much progress does each implementation make, and how long does it take?
These comparisons follow individual solvers on shared problems. The curves show
the objective gap $f(\mathbf{x}) - f^\star$ against elapsed time. Compare the
time needed to reach a given accuracy as well as the accuracy ultimately
reached. The DIRECT, BOBYQA, Gauss–Newton, and Powell dogleg traces use
timestamps from one instrumented run per solver and case.

Sizes differ by solver: a useful workload for L-BFGS can be excessive for a
simplex method. We choose larger problems instead of repeating tiny solves or
continuing iterations after reaching the target.

Configurations match where the APIs allow it. Line searches, stopping rules, and
numerical safeguards can still produce different paths. These are comparisons of
solver effectiveness, including implementation costs, rather than measurements
of identical numerical work.

Choose a Basin backend from the dropdown. The chart uses the matching argmin
run where available and falls back to the Vec reference otherwise. Argmin BFGS
uses Vec or ndarray because the update requires vector outer products. Curve
labels identify the library and backend.

For the convergence traces, each case warms up once. Each timestamp is the
median at the corresponding sample across timing repetitions of the same
deterministic run. The harness checks that numerical traces agree across
repetitions before combining timestamps. Repetitions reduce timing noise by
repeating the same starting point.

Timings include initialization and trace instrumentation. Some driving loops
construct their executor before starting the clock. LM, COBYLA, BFGS, nonlinear CG, CMA-ES, and
L-BFGS-B also include solver teardown; NLopt curves include an explicit endpoint
after optimization.
Independent solution checks and constrained-trace reconstruction happen outside
the timer. Argmin uses an observer, Basin and gomez use driving loops, and NLopt
uses objective callbacks, so sampling and instrumentation costs differ.

The objective curves retain at most about 512 samples plus the endpoint from
each full recorded trace. The benchmark data also record trial violations
for COBYLA and SLSQP.
Objective gaps are floored at $10^{-16}$ for display, including small negative
gaps allowed by constrained feasibility tolerances. Absolute times depend on the
machine. The [committed results](src/lib/data/competitor-benchmarks.json) record
the source revision, whether the working tree had local changes, the machine,
compiler, dependency versions, thread settings, and repetition count. The
convergence trace harness runs its configurations serially.

From the repository root:

```sh
cargo build --locked -p competitor-bench --release --features lbfgsb-reference --bin trace
bash -c './target/release/trace > target/competitor-traces.json'
pnpm --dir web collect:competitors
```

The optional `lbfgsb-reference` feature requires a C compiler and libclang,
provided by the development environment. To verify just this case, run
`cargo run --locked --release -p competitor-bench --features lbfgsb-reference --bin verify_lbfgsb`.
Append `-- --calibrate` to remeasure untraced solves, starting at 20,000 variables
and doubling until both medians reach 20 ms. The published dimension remains
fixed between benchmark refreshes.

To verify both CMA-ES problems with the published seed and refresh period, run
`cargo run --locked --release -p competitor-bench --bin verify_cmaes`.
Append `-- --untraced` to disable intermediate trace recording. The verifier
reports timing ranges across repetitions, objective counts, and target checks.
To generate only the CMA-ES traces, pass `--cmaes` to the prebuilt `trace` binary.

Pass `--bfgs` or `--nonlinear-cg` to the prebuilt `trace` binary to generate
only that comparison.

To run the nonlinear conjugate gradient comparison with trace observers
disabled:

```sh
cargo bench --locked -p competitor-bench --bench nonlinear_cg
```

The [trace harness](../crates/competitor-bench/src/bin/trace.rs) and its shared
fixtures define the problems and settings. The
[collection script](scripts/collect-competitors.ts) validates the results and
adds machine and version metadata before updating the committed data.

### Powell dogleg

The Powell dogleg figure shows the best relative RSS gap against elapsed
time. From the repository root in the development shell, build a release
binary and choose an available CPU in place of 7:

```sh
cargo build --locked --release -p competitor-bench --bin verify_dogleg
taskset -c 7 target/release/verify_dogleg --trace > target/dogleg-convergence.json &&
  mv target/dogleg-convergence.json web/src/lib/data/dogleg-convergence.json
```

### Steihaug and dogleg

The verifiers compare Basin and argmin on two- and 32-variable Rosenbrock
problems with exact Hessians. Pass `--matched-cg` to the Steihaug verifier to
use argmin's relative inner residual tolerance in Basin.

```sh
cargo build --locked --release -p competitor-bench --bin verify_steihaug --bin verify_dogleg_argmin
target/release/verify_steihaug --verify-only
target/release/verify_dogleg_argmin --verify-only
taskset -c 7 target/release/verify_steihaug
taskset -c 7 target/release/verify_steihaug --matched-cg
taskset -c 7 target/release/verify_dogleg_argmin
```

### Projected gradient descent

The verifier compares fixed-step projected gradient descent with Optimization
Engine's forward-backward splitting solver on a box-constrained quadratic.

```sh
cargo build --locked --release -p competitor-bench \
  --features optimization-engine-reference --bin verify_projected_gradient
taskset -c 7 target/release/verify_projected_gradient
```

### Scalar methods

The verifier compares Brent minimization, golden-section search, and Brent root
finding with argmin. After warm-up, it alternates solver order across 25 paired
batches of 4,096 fresh solves per library.

```sh
cargo build --locked --release -p competitor-bench --bin verify_scalar
target/release/verify_scalar --verify-only
taskset -c 7 target/release/verify_scalar
```

### DIRECT

The native Rust harness compares Basin DIRECT with NLopt 2.9.1's normalized
`GN_DIRECT` implementation through `nlopt` 0.8.1. Both solvers use serial `f64`
evaluations, the same boxes, and a zero potential-improvement margin. Basin's
geometry checks are disabled. The workloads and gap thresholds come from the
[DIRECT reference fixtures](../crates/basin/tests/fixtures/direct_reference.tsv).

The harness checks the initial midpoint, feasibility and finiteness of every
trial, and the objective at the returned point. It also checks that Basin's
objective count agrees with the trace. Basin can finish a subdivision sweep
past the budget. The curves and calls to target use the common budget, and the
results retain the actual stop reason and total evaluation count.

From the repository root in the development shell, choose an available CPU
in place of 7:

```sh
cargo build --locked --release -p competitor-bench --bin verify_direct
taskset -c 7 target/release/verify_direct > target/direct-benchmarks.json &&
  mv target/direct-benchmarks.json web/src/lib/data/direct-benchmarks.json
```

### Particle swarm

The native Rust harness compares Basin global-best PSO and argmin 0.11.0 on
10-variable shifted Ackley and a rotated ellipsoid. Runs use serial `Vec<f64>`
evaluations and identical boxes, initial swarms, and motion coefficients.
Seeds 0 through 31 generate the paired starts, with positions sampled
uniformly in the box and each velocity set to half the displacement to an
independent uniform point. Seeds 32 through 63 drive the solvers' respective
random streams. Basin uses `PsoBoundaryHandling::Preserve` to match argmin.

The ellipsoid uses $Q = I - 2vv^T/(v^Tv)$, where $v = (1, \ldots, 10)$.
Its objective is the weighted sum of squared coordinates of $Qx$, with weights
$(1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)$.

The harness includes the 32 initial evaluations in the 20,000-call budget
for each solver, verifies all trials stay finite and feasible, and checks
each returned point against the lowest observed objective. Each solver warms
up once per seed, then runs nine times, alternating solver order for each
pair. Timing includes solver construction, initialization, objective calls,
trace recording, and teardown. Paired swarm generation and the independent
incumbent checks run outside the timer.

The harness checks that repeated runs agree on the objective trace and takes
the median timestamp for each completed swarm and the endpoint. At each
elapsed time, the plot shows the median of the best gaps observed across all
32 seeds. The curves begin once every initial swarm has been evaluated and
carry each finished run's final gap forward. Results also record the first
call reaching the target and the final gap for every seed.

Choose an available CPU in place of 7 for the timed run.

```sh
cargo build --locked --release -p competitor-bench --bin verify_pso
taskset -c 7 target/release/verify_pso > target/pso-benchmarks.json &&
  mv target/pso-benchmarks.json web/src/lib/data/pso-benchmarks.json
```

### Differential evolution

The harness compares Basin, optibo 0.2.0, and math-differential-evolution
0.3.3 with serial `f64` evaluations and deferred `DE/rand/1/bin` updates.
Each uses fixed `F = 0.8` and `CR = 0.9` without local polishing. Basin and
optibo use `Vec<f64>`, and math-differential-evolution uses `ndarray::Array1<f64>`.
The two cases are Rastrigin on `[-5.12, 5.12]^5` and Rosenbrock on `[-5, 5]^10`.

For seeds 0 through 31, the harness runs the math-differential-evolution
initializer with zero generations to obtain each uniform population of 40
candidates. Basin and optibo receive those same members and use seeds 32
through 63 for their trial proposals. The harness checks the coordinates and
evaluation order of all 40 initial members during each audited solve.

Basin sorts the population and resamples out-of-bounds donor coordinates
before crossover. Optibo keeps population order and resamples out-of-bounds
trial coordinates after crossover in normalized coordinates.
Math-differential-evolution clips trials to the box after crossover. The
comparison measures the performance of each library with its own trial
generation and repair rules.

The 40,000-call budget includes the initial population and up to 999
generations. Zero dispersion tolerances let either reference stop early if
the population costs become identical. The harness audits one solve per
seed and library and records the actual objective calls, the stop reason,
and the first call reaching an objective gap of `1e-2`. It checks that all
audited evaluations are finite and feasible and that each returned point
attains the lowest observed objective.

For each seed the harness times five additional solves, rotating the library
order. It checks the returned points, call counts, and generation traces.
Timing includes solver construction and initialization, including generating
or copying the starting population. Math-differential-evolution orders its
donors by iterating over a randomized `HashSet`, so runs with the same seed
can follow different trajectories. Starting after the first generation of
every timed run, the plot takes the median of the latest best gaps across
all 160 timed runs per library. It carries each finished run's final gap
forward.

The opt-in reference enables ndarray BLAS and uses Rayon to build trial
vectors even with parallel objective evaluation disabled. The harness
starts one Rayon worker. Use the development shell's LP64 OpenBLAS with one
BLAS thread and choose an available logical CPU in place of 7.

```sh
cargo rustc --locked --release -p competitor-bench --features math-de-reference \
  --bin verify_de -- -L "native=$OPENBLAS_LP64_LIB" -l dylib=openblas
OPENBLAS_NUM_THREADS=1 AUTOEQ_DE_TIMING=0 \
  LD_LIBRARY_PATH="$OPENBLAS_LP64_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  taskset -c 7 target/release/verify_de > target/de-benchmarks.json &&
  mv target/de-benchmarks.json web/src/lib/data/de-benchmarks.json
```

For a two-library run with Basin and optibo, build `verify_de` with the
default features and run it without OpenBLAS. This run uses populations
sampled by the harness.

### BOBYQA

The BOBYQA comparison uses the sum of five copies of Basin's Powell singular
objective on `[-5, 5]^20`, starting at `[3, -1, 0, 1]` in each block. The
rotated quadratic is `3(x - 2)^2 + 2(x + y - 1)^2`, starting at `(0, 1)`
with bounds `[-2, 1] × [-3, 2]`. Basin uses `Vec<f64>` and NLopt 2.9.1 runs
through the locked `nlopt` crate. Basin checks the objective target and call
budget at step boundaries. NLopt can check them during a step.

From the repository root in the development shell, build and verify both cases.
Choose an available CPU in place of 7 for the timed run.

```sh
cargo build --locked --release -p competitor-bench --bin verify_bobyqa
target/release/verify_bobyqa --verify-only
taskset -c 7 target/release/verify_bobyqa --out web/src/lib/data/bobyqa-benchmarks.json
```

The verifier checks that both implementations start at the supplied point,
reach the objective target within the budget, and stay within the boxes to
`1e-12` on all trials. Traced and untraced solves must return identical
results and evaluation counts. Timing includes solver construction,
callbacks, and teardown. Trace recording and accuracy checks are outside the
timed batches.

### Barrier method

The harness compares Basin's log-barrier method with BFGS and Armijo
backtracking against the primal-dual interior-point solver in POUNCE 0.20.0.
Both solve the same 64-variable weighted quadratic with 16 linear
inequalities, eight of them active at the known solution. Both receive
analytic gradients and the same strictly feasible and infeasible starts.
Basin uses an inner gradient threshold of `1e-6` and an outer duality-gap
threshold of `1e-7`. POUNCE uses the constant constraint Jacobian, its
limited-memory Hessian approximation, `tol = 1e-7`, and zero bound
relaxation so the solvers use the same inequalities.

A run passes if it converges with maximum constraint violation at most
`1e-8`, projected-gradient infinity norm at most `1e-6`, and absolute
objective gap at most `1e-7`. The harness checks these values against the
original problem. The convergence curves start at the supplied point and
track the best error among points sent to the original objective, including
trials the solver later rejects. At the end of the run they also include the
returned point. A point's score is the largest of the three errors after
dividing each by its corresponding tolerance. The benchmark scores all
points after the solve and reports median timestamps from 21 traced runs.
Elapsed time includes setup and Basin's Phase I. The JSON also includes
objective and gradient counts, final accuracy, and 21 total solve times with
tracing disabled.

From the repository root in the development shell, choose an available
CPU in place of 7.

```sh
cargo build --locked --release -p competitor-bench --features pounce-reference --bin verify_barrier_method
target/release/verify_barrier_method --verify-only
FERAL_PARALLEL=off RAYON_NUM_THREADS=1 taskset -c 7 target/release/verify_barrier_method > target/barrier-method-benchmarks.json &&
  mv target/barrier-method-benchmarks.json web/src/lib/data/barrier-method-benchmarks.json
```

### Augmented Lagrangian

The harness compares Basin and NLopt's augmented Lagrangian methods with
native L-BFGS inner solves on a 64-variable equality-constrained quadratic.
It counts objective, gradient, and equality work across the full solve. The
progress curves use the first 10,000 objective calls, and the totals include
any work past that budget. Each objective trial is timed from the start of
solver setup and uses the median timestamp from 11 runs after a warm-up.
Accuracy checks run after each solve. The published runs used logical CPU 7
on an AMD Ryzen 7 8700G.

From the repository root in the development shell, choose an available CPU
in place of 7:

```sh
cargo test --locked --release -p competitor-bench --bin verify_augmented_lagrangian
cargo build --locked --release -p competitor-bench --bin verify_augmented_lagrangian
taskset -c 7 target/release/verify_augmented_lagrangian > target/augmented-lagrangian-benchmarks.json &&
  mv target/augmented-lagrangian-benchmarks.json web/src/lib/data/augmented-lagrangian-benchmarks.json
```

### Gauss–Newton

The full-step comparison uses the same analytic residuals and Jacobians
for both libraries on Rosenbrock and both NIST Gauss1 starts. The
executors stop at the same RSS target, expressed as half RSS in Basin and
as residual norm in argmin. Basin's gradient stop is disabled.
Argmin's residual-norm change tolerance is set to the smallest positive
normal `f64`, so an unchanged residual norm can still stop the run.

Build from the repository root in the development shell. Choose an available
CPU in place of 7 for the timed run.

```sh
cargo build --locked --release -p competitor-bench --bin verify_gauss_newton
target/release/verify_gauss_newton --verify-only
taskset -c 7 target/release/verify_gauss_newton --out web/src/lib/data/gauss-newton-benchmarks.json
```

The [committed results](src/lib/data/gauss-newton-benchmarks.json) include
each iterate's timestamp and RSS, callback counts, independently checked
solution accuracy, stop reasons, and batch timings for verified pairs. The
batch timings include executor setup, solver initialization, callbacks, and
teardown. Trace recording and fit verification run separately from the batches.

### Trust-region reflective

The native Rust comparison runs Basin TRF and `rmpfit` on a bounded exponential
fit and a nonlinear fit with an active upper bound. Each solver uses the same
residuals, analytic Jacobian, and starting point for a given fit. The verifier
requires parameter error at most `1e-6`, absolute RSS error at most `1e-8`,
bound violation at most `1e-12`, and projected gradient infinity norm at most
`1e-6`. A fit has timing results when both solvers meet these targets.

From the repository root in the development shell, build the release binary,
verify the fits, and refresh the results. Choose an available CPU in place of
7 for the timed run.

```sh
cargo build --locked -p competitor-bench --release --bin verify_trf
target/release/verify_trf --verify-only
taskset -c 7 target/release/verify_trf --out web/src/lib/data/trf-competitor-benchmarks.json
```

The harness warms up both solvers and alternates their order over 25 paired
batches. Time per solve includes solver construction, callbacks, and teardown.
Fixture setup and independent accuracy checks run outside the timer. The
convergence plots use a separate instrumented solve per solver and fit, after
warm-up. Each curve tracks the lowest residual sum of squares observed at a
residual callback. This includes the residual calls made during rmpfit's
Jacobian evaluations. The
[committed results](src/lib/data/trf-competitor-benchmarks.json) include the
traces, reference RSS, evaluation counts, stop reasons, and run metadata.

## Backends

Each point is Criterion's mean time for a complete solve. The
[committed results](src/lib/data/backend-benchmarks.json) record the iteration
cap. Solvers can converge before that cap. The figures use a linear scale for solve
time and a logarithmic scale for problem size.

The committed results also record the machine and 95% confidence intervals on
the mean. The figures show the means. Small visual differences should be read with
that measurement uncertainty in mind. Absolute times are machine-specific.

From the development shell, run the benchmarks and collect the Criterion results:

```sh
task bench:backends
```

The task measures the four dense backends and the two sparse matrix backends.
Its second build measures nalgebra with single-threaded LP64 OpenBLAS for the
CMA-ES eigensolve and the dense least-squares Cholesky solves. The
[benchmark harness](../crates/basin/benches/solver_backends.rs) defines the
solver configurations and fixtures. The
[collection script](scripts/collect-benchmarks.ts) validates the timings from
both builds before writing the data used by the figures.

Refresh the dense Trust Region Reflective chart from the development shell:

```sh
task bench:trf
```

The task measures the pure-Rust and LP64 OpenBLAS configurations in one session
and lets Rayon and OpenBLAS choose their own thread counts by default. The
snapshot records the date, machine, and thread settings. For individual runs,
see the
[TRF benchmark commands](../crates/basin/benches/benchmarking.md#dense-trf-backends).
