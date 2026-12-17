# Benchmarking Basin

Run these commands from the Basin repository root.

## Reuse the existing harnesses

Inspect implementation and manifests before trusting benchmark comments; some
older comments still call `competitor-bench` by its former name, `lm-bench`.

  | Question                                      | Starting point                                                                     |
  | --------------------------------------------- | ---------------------------------------------------------------------------------- |
  | Gradient-descent step versus full run         | `crates/basin/benches/rosenbrock.rs` (custom timing loop, not Criterion)           |
  | Same solver across backends and sizes         | `crates/basin/benches/solver_backends.rs`                                          |
  | LM matrix kernels versus full solve           | `crates/basin/benches/lm_backends.rs`                                              |
  | Dense TRF full solve across backends          | `crates/basin/benches/trf_backends.rs`                                             |
  | LM versus `levenberg-marquardt`               | `crates/competitor-bench/benches/compare.rs` and `src/bin/verify.rs` in that crate |
  | GD or Nelder-Mead versus argmin               | `crates/competitor-bench/benches/gd_nm.rs` and `src/bin/verify_gd_nm.rs`           |
  | Private COBYLA driver and allocation guards   | `crates/competitor-bench/benches/cobyla.rs` and `tests/cobyla_allocations.rs`      |
  | Public COBYLA versus the `cobyla` crate       | `crates/competitor-bench/benches/gd_nm.rs` and `src/bin/verify_gd_nm.rs`           |
  | Barrier method versus POUNCE                 | `crates/competitor-bench/src/bin/verify_barrier_method.rs` with `pounce-reference` |
  | Convergence across libraries                  | `crates/competitor-bench/src/bin/trace.rs`                                         |
  | Population solver thread scaling              | `crates/competitor-bench/benches/population_scaling.rs`                            |
  | Active CMA-ES solver and eigen-kernel comparisons | `crates/competitor-bench/src/bin/verify_cmaes.rs` and `benches/cmaes.rs` in that crate |
  | Small dense workspace phases, allocations, and CPU stacks | [Small dense solver workspaces](small_dense/README.md) |
  | Finite-difference kernels, callback work, and allocations | `crates/competitor-bench/benches/numdiff.rs`, `src/bin/verify_numdiff.rs`, and `NUMDIFF.md` in that crate |

For example, verify and then list or run a focused comparison:

```sh
cargo run --release -p competitor-bench --bin verify_gd_nm
cargo bench -p competitor-bench --bench gd_nm -- --list
cargo bench -p competitor-bench --bench gd_nm -- 'gd_rosenbrock_n2/'
cargo run --release -p competitor-bench --bin verify
cargo bench -p competitor-bench --bench compare -- 'exp_fit/'
cargo bench -p basin --features nalgebra_v0_35,ndarray_v0_17,faer_v0_24,problems \
  --bench lm_backends -- 'lm_gram/'
```

Run only cases relevant to the question. Inspect timed boundaries: setup
exclusion in `iter_batched` does not prove contestants charge initialization,
allocation, conversion, and teardown symmetrically. Trace observers can add
cost, and sampling by evaluation versus iteration is not interchangeable.

The LM competitor harness normally matches nalgebra 0.34 on both sides;
`basin-latest` changes Basin's side. Avoid workspace-wide or `--all-features`
timings that silently change backends or enable parallelism. Record resolved
backend versions and features; moving `*_latest` aliases are not lasting pins.

COBYLA's public comparison is part of `gd_nm`; its private driver has a
separate benchmark and allocation tests. For LM, use `src/bin/verify.rs`,
`verify_lm_qr.rs`, and `verify_lm_stopping.rs` in `competitor-bench`.
Neither maintained comparison needs GlobalSearch.
Historical measurements are leads to remeasure, not current facts.

For CMA-ES, `verify_cmaes --untraced` checks the fixed published seed without trace
sampling. It also accepts `--dimension`, `--eigen-update-period`,
`--generations` (fixed work with the target disabled), and `--repetitions`.
The default retains the published settings, including eigen refresh every three
generations; changing the refresh period changes trajectories and must be
reported explicitly. The `cmaes` Criterion benchmark
isolates eigendecomposition on identical covariances, including a reference
with Basin's tolerance and iteration cap.
Use `verify_cmaes --ndarray --untraced` for Basin-only ndarray solves and filter
the Criterion benchmark to `cmaes_eigen/ndarray/` for the kernel comparison.
To measure the LAPACK eigensolver, build both harnesses with
`--features basin/ndarray-blas`, link an LP64 provider, and fix its thread count.

Run the Basin-only refresh comparison in release mode:

```sh
cargo run --locked --release -p competitor-bench --bin verify_cmaes -- --refresh-sweep
```

The CSV reports a median and range for three timed solves per case and period,
plus the actual objective calls, stop reason, and target attainment. Use
`--repetitions N` for a different positive odd sample count. A successful row
requires an independently checked objective and box violation within the common
limits. Compare timings within a matched workload, solver, backend, precision,
and seed. Identical resolved periods share one measurement.

Extend a nearby harness when needed. Keep native competitors and instrumentation
in `competitor-bench` or an isolated investigation workspace. Profile the actual
production implementation; avoid a copied kernel that can drift from it, and do
not expose private internals as new public API solely for a probe.

## Solver and Levenberg–Marquardt backends

Both harnesses cover `Vec<f64>`, nalgebra, ndarray, and faer on dense cases.
`solver_backends` also uses sparse nalgebra and faer matrices for the same
least-squares design. Its least-squares cases check the solution and report
iteration and evaluation counts before timing. Use `-- --test` with either
harness to run each registered case once.

The nalgebra LAPACK feature replaces the symmetric eigendecomposition used by
CMA-ES and the dense Cholesky solves used by Levenberg–Marquardt and
Gauss–Newton. The LM microbenchmarks exercise LAPACK in `lm_solve_spd` and
`lm_full_solve`. Do a second build with LP64 OpenBLAS to time those paths:

```sh
export OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$OPENBLAS_LP64_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-L $OPENBLAS_LP64_LIB -l openblas"
backend_features=nalgebra_v0_35-lapack,ndarray_v0_17,faer_v0_24,problems
cargo bench --locked -p basin --bench solver_backends --features "$backend_features" \
  -- '/nalgebra-lapack$'
cargo bench --locked -p basin --bench lm_backends --features "$backend_features" \
  -- '/nalgebra-lapack/'
```

`task bench:backends` runs both solver builds and collects the website data.
The [single-threaded BLAS and LAPACK comparison](blas_lapack.md) covers
ndarray dispatch thresholds, matched solver accuracy, and CPU profiles.

## Dense TRF backends

From the repository root in the development shell, run the pure-Rust comparison
with the locked backend versions. The `parallel` feature enables Rayon for
TRF's portable and faer SVDs where their size thresholds permit:

```sh
cargo bench --locked -p basin --bench trf_backends \
  --features nalgebra_v0_35,ndarray_v0_17,faer_v0_24,parallel
```

For the LAPACK comparison, link the LP64 OpenBLAS provided by the development
shell and enable both optional features:

```sh
RUSTFLAGS="-L $OPENBLAS_LP64_LIB -l openblas" \
LD_LIBRARY_PATH="$OPENBLAS_LP64_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
cargo bench --locked -p basin --bench trf_backends \
  --features nalgebra_v0_35,ndarray_v0_17,faer_v0_24,parallel,nalgebra-lapack,ndarray-blas \
  -- '/(nalgebra-lapack|ndarray-blas)$'
```

Use a Criterion filter such as `-- 'trf_denselsq_n32/'` to select one size, or
`-- --test` for one run per registered benchmark. The harness checks the
solution and reports iterations, evaluation counts, and errors before timing.
Timing includes solver construction and all evaluations. It excludes preparation
of the input data and start vectors.

`task bench:trf` runs both builds and refreshes the website's TRF data. The
task inherits the thread settings from the environment, so Rayon and OpenBLAS
choose their own thread counts by default. Set `TRF_BENCH_THREADS` to apply
the same explicit thread limit to both runtimes in a local experiment.
Pure-Rust nalgebra's SVD runs serially. The 192-parameter fit is large enough
for the portable SVD to parallelize its Jacobi sweeps after QR compression.

## BFGS stationarity

The comparison applies the SciPy and Optim.jl gradient thresholds, R's
objective-change threshold, and the two curated gradient thresholds to
Basin BFGS on `Vec<f32>` and `Vec<f64>`. It includes the current Basin default
and the previous behavior with no stationarity check.
Every run uses the default Wolfe search, analytic gradients, and matching
starts and budgets. The diagnostic pass verifies that each rule follows the
baseline trajectory until it stops.

```sh
cargo test --locked -p competitor-bench --bin verify_bfgs_stopping
cargo build --locked --release -p competitor-bench --bin verify_bfgs_stopping
target/release/verify_bfgs_stopping
target/release/verify_bfgs_stopping --timing
```

The diagnostic CSV records termination, objective and gradient counts, and
independent accuracy at the final point. The target allows relative parameter
error up to `2e-5` in `f32` and `1e-7` in `f64`, with an unscaled objective
gap up to the square of that limit times the larger of one and the initial
unscaled gap. Target counts refer to the first published point that meets
both limits. The timing CSV contains 21 batches per case and rule. Batches
rotate their order and time fresh executor runs without diagnostics. Batch
samples are in nanoseconds per solve. Ratios pair batches against Basin for
the same case and precision with the stationarity check disabled. The
`f64` epsilon-based absolute rule shares the Optim.jl measurement because
both use `1e-8`.

The [diagnostic results](../../competitor-bench/results/bfgs_stopping/diagnostics.csv)
and [timing samples](../../competitor-bench/results/bfgs_stopping/timing.csv)
use Basin at `8dafe9f` with the BFGS default change, the workspace lockfile,
and Rust 1.89.0 with the workspace release profile. Timing ran on an Intel
Core Ultra 7 155U pinned to logical CPU 7.

| Rule | `f32` targets met | `f64` targets met | Converged at exact seed |
| ---- | ----------------- | ----------------- | ----------------------- |
| Basin without a stationarity check | 9/9 | 9/9 | No |
| Basin default | 9/9 | 8/9 | Yes |
| SciPy | 8/9 | 5/9 | Yes |
| Optim.jl | 9/9 | 8/9 | Yes |
| R objective change | 8/9 | 8/9 | No |
| Epsilon-based absolute | 8/9 | 8/9 | Yes |
| Absolute or initial-relative | 7/9 | 3/9 | Yes |

The adopted infinity-norm thresholds are `1e-6` in `f32` and `1e-8` in `f64`.
On Rosenbrock scaled by `2^-10`, the `f32` threshold reached relative parameter
error `1.65e-5`, within the `2e-5` target. The `f64` threshold stopped one
objective and one gradient evaluation before the target, at relative
parameter error `5.69e-7`. The initial-relative rule stopped after one
iteration on the ill-conditioned quadratic, where the second coordinate
was still near one in both
precisions. The added constant on Rosenbrock caused the R rule to stop
outside the target in both precisions. Without a stationarity check, Basin
reported numerical no progress in all 18 runs and met all 18 targets.

On the 32-D diagonal quadratic, the new default passed
both targets. It reduced objective and gradient counts from 67 and 63 to
44 and 40 in `f32`, and from 161 and 157 to 49 and 45 in `f64`. Its median
paired time ratios to the previous behavior were 0.31 and 0.23,
respectively. On unscaled Rosenbrock it saved zero evaluations in `f32`
and two per kind in `f64`.

## L-BFGS stationarity

Every rule runs on Basin's unbounded L-BFGS with its default Moré–Thuente line
search and ten curvature pairs.

- Argmin 0.11 stops at a Euclidean gradient norm below `sqrt(ε)` or an
  absolute accepted cost change below `ε`, where `ε` is machine epsilon for
  the scalar type. [Argmin source](https://docs.rs/argmin/latest/src/argmin/solver/quasinewton/lbfgs.rs.html)
- libLBFGS stops at `‖g‖₂ / max(1, ‖x‖₂) <= 1e-5`.
  [libLBFGS source](https://github.com/chokkan/liblbfgs/blob/master/lib/lbfgs.c)
- Optim.jl uses an absolute gradient infinity-norm cutoff of `1e-8`.
  [Optim.jl options](https://julianlsolvers.github.io/Optim.jl/stable/user/config/#Termination)

The two curated rules use the Euclidean gradient norm `s` and the bound
`a = max(1e-8, 32ε)`. The first checks `s <= a`. The second checks
`s <= max(a, 1e-6 * s_initial)`. The comparison also applies Basin BFGS's
absolute cutoffs of `1e-6` in `f32` and `1e-8` in `f64` with both norms.

All rules use `Vec<f32>` and `Vec<f64>`, analytic gradients, and budgets of
1,000 iterations and 10,000 calls per evaluation kind. The 14 starts per
precision include the nine BFGS fixtures, a near-stationary point with four
nonzero gradient components, 100-D Rosenbrock, a 1,024-D diagonal quadratic,
and two more Rosenbrock scales (`2^-12` and `2^-16`). Each rule follows the
baseline trajectory until it stops. The diagnostic CSV uses the same
independently checked objective and parameter targets as the BFGS comparison
and records the first published point that meets both.

```sh
cargo build --locked --release -p competitor-bench --bin verify_lbfgs_stopping
target/release/verify_lbfgs_stopping
taskset -c 7 target/release/verify_lbfgs_stopping --timing
```

The [diagnostic results](../../competitor-bench/results/lbfgs_stopping/diagnostics.csv)
and [timing samples](../../competitor-bench/results/lbfgs_stopping/timing.csv)
use Basin at `7173a4e` with the L-BFGS default change, the workspace lockfile,
and Rust 1.89.0 with the workspace release profile. The timing run used logical
CPU 7 of an Intel Core Ultra 7 155U. As in the BFGS comparison, 21 rotated
batches time fresh solves to termination, including initialization and
teardown. Ratios pair batches against Basin with its gradient test disabled.
In `f64`, BFGS's infinity-norm rule shares Optim.jl's timing. Applying the
BFGS cutoff to the Euclidean norm shares the curated absolute rule's timing.

| Rule | `f32` targets met | `f64` targets met |
| ---- | ----------------- | ----------------- |
| Basin without a stationarity test | 14/14 | 14/14 |
| Absolute Euclidean with Basin cutoffs | 13/14 | 11/14 |
| Argmin | 7/14 | 11/14 |
| libLBFGS | 11/14 | 6/14 |
| Optim.jl | 14/14 | 11/14 |
| Curated absolute | 12/14 | 11/14 |
| Curated absolute or initial-relative | 8/14 | 4/14 |
| BFGS default, infinity norm | 13/14 | 11/14 |
| BFGS thresholds, Euclidean norm | 13/14 | 11/14 |
| Tighter Euclidean thresholds (`1e-7` in `f32`, `1e-9` in `f64`) | 13/14 | 13/14 |

L-BFGS adopts the BFGS infinity-norm rule with cutoffs of `1e-6` in `f32`
and `1e-8` in `f64`. It matched the Euclidean rule's target counts and
used fewer evaluations on the 1,024-D quadratic (282 versus 294 in `f32`,
and 343 versus 368 in `f64`).

With the Euclidean norm, the `f32` cutoff of `1e-6` met the target on
Rosenbrock scaled by `2^-12`, where the curated absolute cutoff (`3.81e-6`)
stopped at parameter error `5.35e-5`. Tightening to `1e-7` yielded the same
target count and used 39 additional objective and gradient pairs on the
1,024-D quadratic. In `f64`,
the tighter `1e-9` cutoff recovered the targets on Rosenbrock scaled by
`2^-10` and `2^-12` for one additional objective and gradient pair per case.
On the 1,024-D quadratic, it used 26 more pairs than `1e-8`.

The Euclidean rule with the Basin cutoffs converged at the exact seed after
one objective and one gradient call. On the 1,024-D quadratic, it reduced
both counts from 723 to 294 in `f32` and from 1,029 to 368 in `f64`. Median
paired solve-time ratios were 0.05 and 0.36, respectively. The old behavior
reached the targets, then kept optimizing until the line search failed or the iteration
budget ran out. The initial-relative rule stopped after one iteration on the
ill-conditioned quadratic, with the error in the second coordinate near one
in both precisions. Argmin's cost-change test stopped outside the target on
four `f32` cases.

At scale `2^-16`, both precisions missed the accuracy target. The Euclidean
rule with the Basin cutoffs stopped at relative parameter error `3.06e-3` in
`f32` and `2.46e-7` in `f64`. The absolute gradient norm depends on the objective's scale. On
unscaled 100-D Rosenbrock in `f32`,
the line search failed after 636 objective and gradient pairs, at a Euclidean
gradient norm of `1.74e-4` and parameter error `3.46e-6` inside the accuracy
target.

## Trust-region stationarity

The comparison applies the stopping rules to Basin's trust-region solver on
`Vec<f32>` and `Vec<f64>`, with native dense matrices where the mode needs
them. The two Newton modes use Steihaug and the Gauss–Newton mode uses Dogleg.
The benchmark holds the step strategy, radius settings, and acceptance
threshold fixed within each mode. The baseline uses the previous exact-zero
fallback. Each rule follows the baseline trajectory until it stops.

- SciPy's trust-region Newton driver uses `‖g‖₂ < 1e-4`.
  [SciPy source](https://raw.githubusercontent.com/scipy/scipy/main/scipy/optimize/_trustregion.py)
- Optim.jl uses `‖g‖∞ ≤ 1e-8`.
  [Optim.jl options](https://julianlsolvers.github.io/Optim.jl/stable/user/config/#Termination)
- MATLAB's trust-region `fminunc` uses `‖g‖∞ < 1e-6` for its absolute
  optimality check. [MATLAB options](https://www.mathworks.com/help/optim/ug/fminunc.html)
  [MATLAB tolerance details](https://www.mathworks.com/help/optim/ug/tolerance-details.html)

The curated rules test `‖g‖₂ ≤ a` or `‖g‖₂ ≤ max(a, 1e-6 * ‖g_initial‖₂)`,
where `a = max(1e-8, 32ε)` and `ε` is machine epsilon for the scalar type.
The rows labeled Absolute use the Euclidean norm.

Each mode and precision uses 14 starts, including exact and near-stationary
seeds, diagonal quadratics, inconsistent linear fits, and Rosenbrock with a
constant offset or a power-of-two scale. The executor allows 1,000 iterations
and 10,000 calls per evaluation kind. The diagnostic CSV records termination,
all callback counts, and independently checked parameter error and unscaled
objective gap. It uses the same accuracy targets as the BFGS comparison.

```sh
cargo build --locked --release -p competitor-bench --bin verify_trust_region_stopping
target/release/verify_trust_region_stopping
taskset -c 7 target/release/verify_trust_region_stopping --timing
```

The [diagnostic results](../../competitor-bench/results/trust_region_stopping/diagnostics.csv)
and [timing samples](../../competitor-bench/results/trust_region_stopping/timing.csv)
use Basin at `12bea64` with the trust-region default change, the workspace
lockfile, and Rust 1.89.0 with the workspace release profile. Timing used
logical CPU 7 of an Intel Core Ultra 7 155U. The harness rotates the order of
rules across 21 batches and times fresh solves through termination. In
`f64`, the absolute `1e-8` and two-epsilon floor rules share the curated
absolute rule's timing because all three use the same test.

| Rule | `f32` targets met | `f64` targets met |
| ---- | ----------------- | ----------------- |
| Basin before the default change | 40/42 | 40/42 |
| Basin default, infinity norm | 36/42 | 38/42 |
| SciPy | 35/42 | 27/42 |
| Optim.jl | 38/42 | 38/42 |
| MATLAB | 36/42 | 32/42 |
| Curated absolute | 36/42 | 38/42 |
| Curated absolute or initial-relative | 31/42 | 25/42 |
| Absolute `1e-5` | 35/42 | 31/42 |
| Absolute `1e-6` | 36/42 | 32/42 |
| Absolute `max(1e-8, 2ε)` | 36/42 | 38/42 |
| Absolute `1e-7` in `f32` and `1e-9` in `f64` | 36/42 | 38/42 |
| Absolute `1e-8` | 38/42 | 38/42 |
| Absolute `1e-10` | 40/42 | 40/42 |

Basin uses the gradient infinity norm with an absolute threshold of `1e-6`
in `f32` and `1e-8` in `f64`, matching the per-coordinate cutoffs for BFGS,
unbounded L-BFGS, and nonlinear CG. At those cutoffs, both norms reached
the same number of accuracy targets and took the same steps on every start
except the four-dimensional near-stationary seed in `f64`. The infinity
norm stopped at that seed in all three modes. The Euclidean norm took one
step to the exact solution, and both results met the target.

At `1e-6` in `f32`, both norms stopped the 16-parameter inconsistent fit
with parameter error below `2e-8` in all three modes. The Euclidean
two-epsilon rule stalled at essentially the same accuracy. Matrix-free
Steihaug used 6 Hessian-vector products at `1e-6` and 42 with the
two-epsilon rule. In `f64`, the absolute `1e-6` Euclidean cutoff stopped
one iteration sooner on unscaled Rosenbrock in each Newton mode, with
parameter error `6.1e-7` compared with `2.4e-13` at the default cutoff.

The absolute tests are sensitive to objective scale. On Rosenbrock scaled
by `2^-16` in `f32`, both Newton modes stopped with 22% parameter error at
`1e-5`, 3.1% at `1e-6`, and 0.0025% at the two-epsilon cutoff. An absolute
cutoff of `1e-10` recovered the baseline's accuracy targets at that scale in
both precisions. The initial-relative rule stopped after one iteration on
the ill-conditioned quadratic, with one parameter still near its starting
value of one. Adding 1,024 to Rosenbrock caused the Newton modes to stall
outside the target even with the baseline rule.

On the 256-dimensional diagonal quadratic, every mode met both accuracy
targets with the new default. The table shows callbacks with the baseline
and default, followed by the median paired ratio of default time to baseline
time. The baseline reached subnormal arithmetic in the Newton modes, so the
timing gains on this quadratic depend on the machine. On unscaled Rosenbrock,
the default's time ratios ranged from 0.93 to 1.00.

| Mode and callback | `f32` counts | `f32` time ratio | `f64` counts | `f64` time ratio |
| ----------------- | ------------ | ---------------- | ------------ | ---------------- |
| Exact Hessian, Hessian | 21 → 17 | 0.32 | 31 → 18 | 0.11 |
| Matrix-free, Hessian-vector product | 399 → 166 | 0.023 | 1,985 → 218 | 0.027 |
| Gauss–Newton, residual | 9 → 7 | 0.66 | 16 → 6 | 0.32 |

## CMA-ES refresh adoption

The Basin 4.0 default remains one generation. In the initial sweep, the
candidate period was two generations on the 48-dimensional rotated ellipsoid
with population 8 and condition number `1e2`. Both schedules reached the
target in all 96 matched runs. The median paired solve time fell by 43%, and
the largest increase in objective calls was 10.7%.

With condition number `1e6`, the same candidate missed a target that period 1
reached. On bounded CMA-ES with faer `f32` and seed 0, period 1 reached the
objective target of `1e-8` in 88,155 calls. The candidate stopped at the
10,000-generation limit after 90,000 calls with an objective of
`3.31e-8`. Both returned feasible points. The adoption gate required
preserving every target reached with period 1, so this case ruled out the
change. The expanded sweep also includes 48-dimensional Ackley and a
96-dimensional rotated ellipsoid with the default population size.

Reproduce the regression by running the same case with fixed periods 1
and 3 and the candidate's resolved period:

```sh
cargo run --locked --release -p competitor-bench --bin verify_cmaes -- \
  --refresh-sweep --regression-only
```

## Constrained and least-squares diagnostics

Run the diagnostics comparison and its focused checks from the workspace root:

```sh
cargo run --locked --release -p competitor-bench --bin verify_diagnostics
cargo test --locked -p competitor-bench --bin verify_diagnostics
```

The comparison uses `f64`, Basin's `Vec` backend, NLopt 2.9.1 through
`nlopt` 0.8.1, and `rmpfit` 2.0.0. It reports native stops and counted
solve work alongside independent checks at the returned points. See the
public result APIs for [NLopt](https://docs.rs/nlopt/0.8.1/nlopt/struct.Nlopt.html)
and [MPFIT](https://docs.rs/rmpfit/2.0.0/rmpfit/struct.MPStatus.html).

### SLSQP against NLopt

Both implementations start at the same point on HS71 and the 30-variable
quadratic with an active ball constraint. They use analytic derivatives and
an objective evaluation budget of 200. Basin checks Kraft's absolute
accuracy at `1e-10`, with an additional iteration limit of 200. NLopt checks
absolute objective change at `1e-10` and uses a constraint tolerance of
`1e-8`. Basin counts nonlinear value blocks and whole constraint Jacobians.
NLopt's scalar constraint callbacks can also fill one derivative row.

Basin's selected record supplies the point, objective, objective gradient,
and an unscaled L1 violation. The retained solver supplies QP multiplier
estimates, the projected Lagrangian-gradient infinity norm, and nonlinear
inequality complementarity. Reevaluating the constraints and derivatives at
the returned point reproduces both metrics with those multipliers. The stop
report identifies the convergence predicate and its operands. NLopt's Rust
result supplies the point, objective, and status. Rebuilding the KKT evidence
also requires estimating the multipliers.

The audit fits nonlinear multipliers by least squares on coordinates more
than `1e-6` from each box face, with the known active inequality on each
fixture. It then checks stationarity on every coordinate, checks the
inequality multiplier sign, and measures nonlinear and box complementarity
separately. It uses `1e-8` for total violation and complementarity and
`1e-5` for stationarity.

| Case and implementation | Objective calls | Recomputed L1 violation | Projected stationarity | Nonlinear complementarity |
| ----------------------- | --------------: | ----------------------: | ---------------------: | ------------------------: |
| HS71, Basin             |               6 |                6.64e-11 |                8.62e-9 |                  1.71e-11 |
| HS71, NLopt             |               7 |                6.07e-11 |                8.62e-9 |                  1.41e-11 |
| Quadratic, Basin        |              45 |                6.33e-15 |               8.40e-10 |                  6.33e-14 |
| Quadratic, NLopt        |              65 |                 2.12e-9 |                2.08e-5 |                   2.12e-8 |

Both implementations pass the HS71 checks. NLopt reports `FtolReached` on
the quadratic with stationarity and complementarity above the audit thresholds.
The separately reconstructed box complementarity is below `1e-8` on all
four runs.

### Least squares against MPFIT

The harness uses both starts on all 27 NIST datasets and an analytic fit
with residuals `[a² - 4, b - a, c - 3]`. The analytic fit has an active
upper bound `a <= 1`. The fixed variant also sets `c = 2`. The independent
checks use RSS (twice Basin's cost), box violation, the projected `Jᵀr`
infinity norm, and box complementarity estimated from `Jᵀr` on near-active
faces. NIST recovery requires relative errors within `1e-4` for RSS and
every parameter.

All implementations use the same analytic models. Basin LM and MPFIT use
Jacobian-column scaling, an initial step factor of 100, and
orthogonality, relative model reduction, and scaled-radius tests at
`1e-10`. Their update rules and the timing of their checks differ.
Bounded LM uses Coleman–Li scaling and Nielsen damping. TRF uses
Coleman–Li scaling and a reflective trust region. Both use their native
scaled-gradient test plus observed relative cost and step checks at
`1e-10`. The harness counts residual and Jacobian work separately.
MPFIT's analytic derivative callback also evaluates the residual. Version
2.0.0 starts `n_fev` at one, and the audit reports it alongside the actual
count. The budgets are 20,000 residual evaluations and 2,000 Basin
iterations or MPFIT acceptances.

| Implementation   | NIST fits recovered | Most recent Jacobian callback at returned point |
| ---------------- | ------------------: | ----------------------------------------------: |
| Basin LM         |               52/54 |                                           14/54 |
| Basin bounded LM |               41/54 |                                            5/54 |
| Basin TRF        |               50/54 |                                           54/54 |
| MPFIT            |               51/54 |                                           12/54 |

Bounded LM, TRF, and MPFIT recover the active-bound fit (RSS 9) in 5,
4, and 6 residual evaluations, respectively. The direct bounded LM run
with a fixed coordinate moves that coordinate by about `2e-10` during
strict-interior initialization and fails with non-finite damping. TRF and
MPFIT handle the fixed coordinate directly. Eliminating it in the bounded
LM adapter also recovers the constrained fit (RSS 10). Those three
successful runs use 4, 6, and 5 residual evaluations, respectively.

Basin's `PointState` publishes the accepted point and cost. The termination
report carries the tests that passed. Opt-in model observations can carry a
scaled-gradient or orthogonality comparison at the **base point** of the last
trial, even when the trial moves to a different point. MPFIT returns the
accepted parameters and residuals, a stop code, covariance, uncertainty, and
the count of pegged coordinates. Exact feasibility and projected stationarity
and complementarity at the fit can be checked by reevaluating the model.

The one-step checks use a Jacobian that changes with the fitted parameters.
LM, bounded LM, and MPFIT evaluate it at the seed and return the next accepted
point. TRF calls the Jacobian at the acceptance point before publication,
including when the iteration limit fires. Callers can save that Jacobian in
their callback and match its coordinates against the returned point. MPFIT
also provides a matching callback on the analytic fits that stop on
orthogonality, with columns only for the free coordinates on the fixed fit.
To obtain a full Jacobian, evaluate the original model's analytic Jacobian
at the returned parameters, or reuse a callback capture whose point and
column set match.

## Account for Basin's execution model

- `crates/basin/src/core/problem.rs`: `Problem::counts()` holds authoritative
  per-kind `EvalCounts`. A fused `cost_and_gradient` call increments both the
  cost and gradient counters; `residual_and_jacobian` likewise increments two
  counters. Their sum is not a count of separate user callback invocations or an
  estimate of elapsed cost. Record whether the problem overrides these fused
  methods when comparing callback work.
- `crates/basin/src/core/state.rs`: `CountsMirror` maps per-run wrapper deltas
  into the concrete state's counters. Some derivative-free outer states fold all
  evaluation kinds into `cost_evals()`, including work from inner solvers.
  Inspect the state's mapping before comparing that number with a reference's
  objective-evaluation count.
- `crates/basin/src/core/numdiff.rs`: `FiniteDiff` expands a derivative request
  into multiple underlying cost or residual calls. Count those raw callbacks
  separately when comparing analytic derivatives, finite differences, or
  libraries with different evaluation accounting. Basin records one request per
  nonlinear value block callback and one per combined constraint Jacobian
  callback in `EvalCounts`.
- For an executor-overhead comparison, pass the state by mutable reference to
  `Solver::init` and `next_iter`. Match the executor's publication and stopping
  order, including initialization stops and any `check_convergence` calls.
  Increment the iteration count only for a step that reports completion.
  See [`Executor`](../src/core/executor.rs) and [`Solver`](../src/core/solver.rs).
- `crates/basin/src/core/inner.rs`: distinguish a shared `Problem` wrapper from
  a fresh wrapper around an adapter. Shared-wrapper counts already include inner
  work; adapter-wrapper counts require the documented roll-up. Match restart,
  warm-start, and resume behavior when timing solver composition.
- `crates/basin/src/core/constraint.rs`: Basin's nonlinear inequalities use
  `c(x) <= 0`. Preserve feasibility when adapting a reference that uses the
  opposite sign. Charge projection, barrier, and penalty work to the layer that
  actually performs it.

Keep the exact backend release fixed for implementation comparisons. Basin's
`nalgebra_v0_34`, `ndarray_v0_17`, and `faer_v0_24` are examples of versioned
features; consult `crates/basin/Cargo.toml` for the intended release. Feature
unification enables implementations for every requested release. Inspect the
resolved feature graph with the same features as the benchmark and check the
actual vector and matrix types. Legacy backend-specific quasi-Newton state
aliases still select the newest enabled version; use explicit generic state
types to keep a comparison fixed.

## Measure a stable baseline

Build optimized binaries before measurement. Record revisions and local diffs,
lockfiles, compiler, build flags, CPU, thread counts, workload, and timing
boundaries. Keep compiler settings and dependency versions matched unless they
are the variable under investigation. Use a separate worktree or archive and
separate build outputs for historical revisions; preserve the user's checkout.

Measure uninstrumented code on an otherwise idle machine. Warm up, repeat, and
retain samples plus a median and spread or confidence interval. For tiny
operations, batch enough fresh operations to amortize clock and process costs,
consume results with `std::hint::black_box`, and reset mutable solver state
between independent solves. Measure cold initialization separately if relevant.

Criterion supports a named baseline before a change and comparison afterward:

```sh
cargo bench -p competitor-bench --bench gd_nm -- \
  'gd_rosenbrock_n2/' --save-baseline before
# After the candidate change, using the same feature and build configuration:
cargo bench -p competitor-bench --bench gd_nm -- \
  'gd_rosenbrock_n2/' --baseline before
```

Named results normally live under `target/criterion`; separate target
directories need an explicit plan to retain and compare their samples. For small
effects or machine drift, prebuild both contestants and alternate or randomize
their order across rounds. Hyperfine is useful for a repeated-solve executable,
not for timing Cargo builds or Criterion's fixed-duration statistical harness.

Use the same available CPU affinity for serial contestants when helpful. Record
Rayon and BLAS thread settings. For parallel scaling, use the existing
`population_scaling` protocol with `RAYON_NUM_THREADS=1` and the desired pool
size in separate processes; do not pin a multicore run to one CPU. Report
single-thread latency separately from parallel throughput. Native results do not
establish browser/WASM performance; measure the requested runtime.

## Establish the comparison

Keep the user's solver, variant, workload, and reference. If none is specified,
choose a representative existing case and state the choice. For a regression,
compare against a known earlier revision.

Before choosing kernel optimizations for an implementation comparison, establish
whether the competitor uses the same algorithm variant. If it differs, retain
the user's competitor as the practical performance target and identify a
matching reference for implementation-cost comparisons. Prefer author-maintained
reference code or an established library implementing the same variant. Record
versions or commits and material differences; use primary documentation or
source to resolve ambiguous reference semantics.

When whole-solver trajectories differ, start the implementation comparison with
kernels on identical inputs. If no matching reference is available, document
that limitation and use matched before/after work to support implementation
speedups without attributing the whole competitor gap to implementation
overhead.

Before timing, run each contestant once and record:

- Problem dimensions, data, starting point, scalar type, bounds, and
  constraints. Check constraint signs, residual scaling, and whether the
  reported objective is a sum of squares or half that sum.
- Algorithm settings: line search, memory size, initial simplex or population,
  trust-region radii, scaling, restart rules, and random seeds as applicable.
- Actual stopping conditions, including implicit solver stops, adapter tolerance
  floors, and the meaning of each budget. Equal tolerance values or iteration
  caps do not establish equal work across libraries.
- Returned objective, feasibility, gradient or residual norm when relevant,
  termination reason, iterations, and objective, derivative, and constraint
  evaluations. Validate the returned point independently outside the timer.
  Distinguish current and best-so-far state, and count verification calls
  separately. Budget exhaustion alone does not establish convergence;
  distinguish budget-limited output from verified success and invalid non-finite
  results.

Choose the measurement that answers the question:

- **Implementation cost:** matched work, such as a kernel on identical inputs or
  the same solver steps. Verify evaluation counts and numerical results; equal
  iterations alone can hide different line-search or inner-solver work.
- **Solver effectiveness:** time and evaluations to a common accuracy and
  feasibility target, or quality achieved within a common budget. Retain failed
  cases and success rates. Use paired seeds and multiple starts when stochastic
  variation matters. Convergence traces help explain differing trajectories.

Use both views when fewer evaluations could explain the speed difference. For
non-solver components, establish equivalent outputs and the relevant work unit
instead of imposing solver convergence criteria.
