# Small dense solver workspaces

The profile covers Basin at `dee1acf` with the workspace lockfile, Rust 1.89.0,
and nalgebra 0.35.0. All cases use serial `f64` on an AMD Ryzen 7 8700G under
Linux, pinned to logical CPU 6. The solver and math implementations match that
revision.

## Reproduce

Run from the repository root in the development shell. Build the timing,
allocation, and sampling binaries separately. The timing build uses the
workspace's bench profile. The sampling build adds debug information and frame
pointers through the profiling profile and compiler flag.

```bash
out=target/small-dense
mkdir -p "$out"

build() {
  name=$1
  shift
  "$@" --message-format json > "$out/$name-build.jsonl"
  binary=$(jq -r 'select(.target.name=="small_dense" and .executable) | .executable' "$out/$name-build.jsonl")
  cp "$binary" "$out/$name"
}

build timing cargo bench --locked -p basin --bench small_dense --features nalgebra_v0_35 --no-run
build allocations env BASIN_SMALL_DENSE_ALLOCATIONS=1 cargo bench --locked -p basin --bench small_dense --features nalgebra_v0_35 --no-run
build profile env RUSTFLAGS="-C force-frame-pointers=yes" cargo bench --locked --profile profiling -p basin --bench small_dense --features nalgebra_v0_35 --no-run

"$out/timing" --check
for sweep in 1 2; do
  taskset -c 6 "$out/timing" --bench > "$out/timing-$sweep.csv" 2> "$out/audit-$sweep.log"
done
taskset -c 6 "$out/allocations" --bench > "$out/allocations.csv" 2> "$out/allocation-audit.log"

taskset -c 6 perf record -e cycles:u -F 997 --call-graph fp --user-callchains \
  -o "$out/trf-5x2-tight-array.data" -- "$out/profile" --profile trf/5x2/tight/array
perf report --stdio --children --inline -i "$out/trf-5x2-tight-array.data"
```

`--bench` optionally takes a case substring. `--profile` takes an exact case
name from the CSV and repeats it for three seconds. Allocation requests count
successful allocations and reallocations. Bytes sum their requested sizes,
including the full requested size of each reallocation. Timings use 22 measured
batches, 11 after warmup in each sweep. Each batch executes 2,048 kernel calls
or 128 fresh solves. Separate phases time initialization through
`Executor::into_stepper`, one call to `step`, the remaining calls through
termination, and destruction. The batch container and fixture setup sit
outside the timer. Kernel timings include output destruction. The allocation
build produced identical audit logs in all measured cases.

The CPU profiles captured 2,982–3,024 samples per case with zero lost
samples. The percentages below are inclusive shares of sampled user-space
cycles across repeated full solves. A caller's share includes its callees.

## Pivoted QR

The two backends receive the same full-rank rectangular Jacobian, right-hand
side, and damping diagonal. The audit checks regularized stationarity to
`1e-10` and exact agreement of the two solutions at damping 0 and 0.25.

Each timing is the median and batch range in nanoseconds. Allocation entries
give requests and bytes per call in array / nalgebra order.

| Shape and phase | Array ns (range) | Nalgebra ns (range) | Array requests, bytes | Nalgebra requests, bytes |
| --- | ---: | ---: | ---: | ---: |
| 5 × 2 factor | 132 (125–147) | 195 (187–203) | 6, 224 | 8, 368 |
| 5 × 2 column norms | 8.9 (8.8–8.9) | 10.1 (9.9–10.2) | 1, 16 | 1, 16 |
| 5 × 2 undamped solve | 19.5 (19.0–24.9) | 23.1 (22.6–23.5) | 1, 16 | 1, 16 |
| 5 × 2 damped solve | 131 (125–140) | 136 (132–144) | 6, 112 | 6, 112 |
| 16 × 8 factor | 1,613 (1,588–1,622) | 1,773 (1,759–1,784) | 6, 1,920 | 10, 2,880 |
| 16 × 8 column norms | 8.5 (8.5–8.5) | 12.2 (12.1–12.3) | 1, 64 | 1, 64 |
| 16 × 8 undamped solve | 92.9 (92.3–99.2) | 101 (99–105) | 1, 64 | 1, 64 |
| 16 × 8 damped solve | 949 (945–957) | 947 (940–952) | 6, 832 | 6, 832 |

The fixed nalgebra adapter collects the rows before invoking the shared
Householder factorization. The factor and damped solve are the two phases
with substantial allocation traffic. The damped phase allocates the copied
factor and transformed right-hand side, scaling and damping diagonals, one
Givens row, and the solution. A factorization occurs per model and damping
retries reuse it, so the frequency of retries determines how these costs
accumulate in LM.

### Fixed-size pivoted QR follow-up

Nalgebra now reserves the full row-packing buffer before copying the
Jacobian. Native arrays and fixed-size nalgebra factors keep one scratch
buffer for positive damping and return the solution in inline storage.
Levenberg–Marquardt uses the same buffer for repeated attempts with a model.
Each damped solve copies the retained factor and transformed right-hand side
back into scratch before it applies scaling and rotations.

The baseline uses `8b42dda` with the retry benchmark and the default
`RegularizedQrSolve::solve_regularized_reusing` method added. The default
calls the ordinary solve. Build timing and allocation binaries as above
with `--features nalgebra_v0_35,problems`, then run `--bench qr/` on CPU 6.
There are eight timed sweeps per revision, alternating which build goes first,
with 11 measured batches of 2,048 calls per sweep. Each retry sequence solves
with damping `0.0625`, `0.25`, `1`, and `4` after warming the scratch outside
the timer. The single damped solve measures a fresh scratch allocation.

Times are median nanoseconds with interquartile ranges. Requests and bytes
cover one factorization, one solve, or one four-solve sequence as labeled.

| Shape, backend, phase | Before ns (IQR) | After ns (IQR) | Requests, bytes before | Requests, bytes after |
| --- | ---: | ---: | ---: | ---: |
| 5 × 2 nalgebra factor | 169 (167–170) | 116 (115–118) | 8, 368 | 6, 224 |
| 16 × 8 nalgebra factor | 1,495 (1,492–1,501) | 1,378 (1,376–1,381) | 10, 2,880 | 6, 1,920 |
| 5 × 2 nalgebra damped solve | 113 (113–115) | 107 (103–124) | 6, 112 | 1, 96 |
| 16 × 8 nalgebra damped solve | 808 (805–814) | 788 (787–790) | 6, 832 | 1, 768 |
| 5 × 2 nalgebra four retries | 443 (441–447) | 341 (339–459) | 24, 448 | 0, 0 |
| 16 × 8 nalgebra four retries | 3,249 (3,242–3,262) | 3,126 (3,123–3,132) | 24, 3,328 | 0, 0 |
| 5 × 2 array four retries | 450 (450–452) | 338 (336–383) | 24, 448 | 0, 0 |
| 16 × 8 array four retries | 3,226 (3,220–3,238) | 3,118 (3,114–3,124) | 24, 3,328 | 0, 0 |

Array factorization still makes six requests. Its median rises from 110 to
116 ns at 5 × 2 and from 1,355 to 1,361 ns at 16 × 8. Undamped solves for
both carriers now make zero requests. The 5 × 2 nalgebra retry times have
overlapping interquartile ranges. On both shapes, the fixed backends
produce identical solutions, and a scratch-backed solve exactly matches a
fresh solve. The audit checks regularized stationarity to `1e-10` at every
damping value, including zero.

## Symmetric eigen and CMA-ES

Each kernel sees the same symmetric positive definite covariance. A discrete
cosine basis rotates a geometric spectrum with condition number 10 or
`1e6`. The audit checks positive eigenvalues, orthogonality below `1e-10`,
and relative reconstruction error below `1e-8`. In the original profile,
the fixed array and fixed nalgebra adapters both call Basin's Jacobi
routine. Nalgebra's native fixed and dynamic versions use its symmetric
eigen implementation at `1e-10` and iteration cap `max(30n, 64)`.

Timings are median microseconds with batch ranges. Each column gives the
moderate spectrum followed by the ill-conditioned spectrum.

| Dimension | Basin array | Basin fixed nalgebra | Native fixed nalgebra | Basin dynamic nalgebra |
| --- | ---: | ---: | ---: | ---: |
| 2 | 0.043 (0.042–0.047) / 0.043 (0.042–0.046) | 0.056 (0.050–0.061) / 0.056 (0.050–0.061) | 0.044 (0.043–0.048) / 0.044 (0.043–0.048) | 0.125 (0.122–0.130) / 0.126 (0.120–0.131) |
| 8 | 5.86 (5.75–5.99) / 5.79 (5.74–5.89) | 5.86 (5.84–5.87) / 5.85 (5.84–5.89) | 1.90 (1.87–1.92) / 1.47 (1.46–1.48) | 1.93 (1.92–1.94) / 1.53 (1.53–1.54) |
| 16 | 34.20 (34.10–34.65) / 38.93 (38.71–39.42) | 34.30 (34.18–34.47) / 39.17 (38.90–41.71) | 8.17 (8.14–8.22) / 6.50 (6.49–6.53) | 7.87 (7.82–7.91) / 6.21 (6.17–6.27) |

| Dimension | Basin array requests, bytes | Basin fixed nalgebra requests, bytes | Native fixed nalgebra requests, bytes | Basin dynamic nalgebra requests, bytes |
| --- | ---: | ---: | ---: | ---: |
| 2 | 3, 80 | 4, 112 | 0, 0 | 6, 104 |
| 8 | 3, 1,088 | 7, 2,048 | 0, 0 | 6, 1,256 |
| 16 | 3, 4,224 | 8, 8,192 | 0, 0 | 6, 4,584 |

At dimension 2 the array and native fixed kernels have overlapping timing
ranges. At dimensions 8 and 16 nalgebra's native fixed and dynamic versions
are both faster than Basin's Jacobi path. The dynamic version makes six
allocation requests per call, so the gap also reflects the choice of
eigensolver algorithm.

The seeded array CMA-ES runs use seed 42, population 12, initial sigma 0.5,
and an eigen refresh each update. Both stop at the 60-iteration budget with
793 cost calls including initialization and the mean evaluations. Independently
recomputed best costs are `6.87e-20` at dimension 2 and `5.49e-5` at dimension 8.
Eigendecomposition accounts for 12% of the sampled cycles at dimension 2,
where population sorting accounts for 13%. At dimension 8 the respective
shares are 79% and 1%, and sampling the population accounts for 10%.

| Dimension | Initialize µs (range) | First update µs (range) | Remaining µs (range) | Requests, bytes by phase |
| --- | ---: | ---: | ---: | --- |
| 2 | 0.62 (0.62–0.70) | 0.50 (0.49–0.50) | 28.66 (28.45–28.87) | 9, 960 / 7, 496 / 415, 29,424 |
| 8 | 1.34 (1.31–1.56) | 7.04 (6.93–7.38) | 377.82 (374.86–400.26) | 9, 2,304 / 7, 2,080 / 415, 122,880 |

Median teardown times are 0.035 and 0.046 µs, with zero allocation requests.
Kernel equivalence here concerns the reconstructed covariance. Eigenvector
signs and ordering can change the mapping from the seeded draws to search
points, so a change of kernel would require a separate seeded solver audit.

### Fixed-size nalgebra CMA-ES follow-up

Basin's `SMatrix<f64, 8, 8>` adapter now tries nalgebra's fixed-size QR
eigensolver with machine epsilon and a cap of 240 iterations. It uses
Jacobi if the native solver fails or produces nonfinite factors. The benchmarks
compare this adapter with the Jacobi adapter at `4fedc5e`, using the same
`SVector` and `SMatrix` types in both builds. To reproduce, use the three
`small_dense` Rust sources from this change in both worktrees. Build the timing
and allocation binaries as above with `--features nalgebra_v0_35,problems`
and run `--bench eigen/8/` and `--bench cmaes-target/` on CPU 6. The comparison
uses the compiler, nalgebra version, and machine listed above.

Each side ran six timed sweeps, alternating which build went first, with
11 measured batches per sweep. On the same two covariance matrices, the
adapter passes the orthogonality and reconstruction audits. The table gives
median microseconds and interquartile ranges for 66 batches of 2,048 calls.
Allocation requests per decomposition fall from seven (2,048 bytes) to zero
on both covariances.

| Covariance | Jacobi µs (IQR) | Native µs (IQR) |
| --- | ---: | ---: |
| Condition 10 | 5.134 (5.131–5.138) | 1.988 (1.984–1.992) |
| Condition `1e6` | 5.140 (5.137–5.147) | 1.633 (1.630–1.637) |

CMA-ES starts at `[3; 8]` with sigma 2, evaluates 12 samples and the mean per
generation, and refreshes the eigendecomposition after each covariance
update. Each workload uses seeds 0 through 31 and stops at objective `1e-8`
or a budget of 100,000 calls rounded down to a whole generation. Both builds
reach the target on all 32 seeds for every workload. The audit recomputes the
objective at the returned incumbent and checks the stop code and budget.

For each seed, solve time is the median of 66 runs, including initialization
and teardown. The table gives the median and interquartile range across
seeds. The changes are medians of the per-seed percentages, with the full
range shown for objective calls.

| Workload | Jacobi µs (IQR) | Native µs (IQR) | Time change | Median calls, Jacobi → native | Call change (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rotated ellipsoid, condition `1e2` | 835 (804–878) | 409 (388–432) | −50.5% | 1,748.5 → 1,742 | +1.1% (−11.9% to +12.4%) |
| Rotated ellipsoid, condition `1e6` | 1,587 (1,525–1,624) | 727 (685–765) | −54.8% | 3,263 → 3,250 | −1.4% (−16.4% to +17.2%) |
| Ackley | 1,383 (1,340–1,435) | 792 (771–810) | −43.2% | 2,730 → 2,710.5 | −0.7% (−11.2% to +9.6%) |

The native adapter is faster on every seed in this comparison. Eigenvector
order and signs change the search path, so individual seeds can take more
or fewer objective calls.

#### Both precisions at dimensions 2, 4, 8, and 16

A prototype compared fixed-size native QR with the Jacobi adapter at
`4fedc5e` using the compiler, backend, and CPU listed above. Both kernels
factored the same synthetic covariances and five covariances captured from
a rotated ellipsoid run per dimension and precision. The native timings
include mirroring the lower triangle. Across all inputs its worst relative
reconstruction error was `3.0e-15` in `f64` and `1.3e-6` in `f32`.

The solver comparison used Sphere, Rosenbrock, a rotated ellipsoid with
condition `1e6`, and Ackley. Each case used seeds 0 through 39, the default
population and refresh schedule, an objective target of `1e-8`, and a
20,000-call budget rounded down to a whole generation. The callback
evaluated the objective in `f64` and converted it to the solver precision.
The audit independently recomputed the objective at the selected point.

The kernel columns show median microseconds for the captured covariances
in Jacobi / native order. The solve column spans the eight median paired
time ratios per dimension, using seven timings per seed and only pairs
where both solvers reached the target. Each dimension has 320 runs per
kernel across the four objectives and two precisions.

| Dimension | `f64` kernel µs | `f32` kernel µs | Native / Jacobi solve time | Target hits, Jacobi / native |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.056 / 0.067 | 0.051 / 0.038 | 0.95–1.07 | 320 / 316 |
| 4 | 0.788 / 0.430 | 0.543 / 0.326 | 0.72–0.83 | 320 / 316 |
| 8 | 5.310 / 1.705 | 4.046 / 1.268 | 0.41–0.59 | 316 / 317 |
| 16 | 28.593 / 7.774 | 18.465 / 5.893 | 0.29–0.43 | 315 / 318 |

Across cases, the median paired change in evaluation counts ranged from
−2.2% to +5.5%. All runs that missed the target exhausted the budget.
The fixed nalgebra adapter uses native QR for 8 × 8 and 16 × 16 matrices in
both precisions and falls back to Jacobi when native factorization fails.
Rerunning those sizes through the adapter reproduced the prototype's
objective values, evaluation counts, and stop reasons for every seed.
Median paired times were 0.44–0.63 of Jacobi at dimension 8 and 0.30–0.46
at dimension 16.

## Trust-region reflective

Both carriers solve the same analytic linear residual fits, with unlimited
bounds and initial radius 10 or 0.05. The wide fits take one iteration and
the tight 5 × 2 and 16 × 8 fits take five and seven. Each evaluates one
residual and Jacobian at initialization and one per accepted step. Every
returned point is within `1e-8` of the analytic solution.

| Shape, radius, backend | Initialize µs | First step µs (range) | Remaining µs | Requests, bytes by phase |
| --- | ---: | ---: | ---: | --- |
| 5 × 2 wide, array | 0.215 | 0.162 (0.160–0.228) | 0.062 | 4, 280 / 0, 0 / 3, 360 |
| 5 × 2 wide, nalgebra | 0.219 | 0.345 (0.341–0.431) | 0.061 | 4, 280 / 9, 392 / 3, 360 |
| 5 × 2 tight, array | 0.223 | 0.569 (0.564–0.633) | 1.733 | 4, 280 / 9, 392 / 30, 1,536 |
| 5 × 2 tight, nalgebra | 0.228 | 0.521 (0.517–0.596) | 1.774 | 4, 280 / 9, 392 / 39, 1,928 |
| 16 × 8 wide, array | 0.686 | 13.437 (13.292–13.483) | 0.068 | 5, 1,696 / 10, 4,160 / 3, 360 |
| 16 × 8 wide, nalgebra | 0.686 | 7.231 (7.138–8.013) | 0.066 | 5, 1,696 / 26, 10,864 / 3, 360 |
| 16 × 8 tight, array | 0.687 | 13.657 (13.593–13.766) | 80.945 | 5, 1,696 / 10, 4,160 / 63, 25,320 |
| 16 × 8 tight, nalgebra | 0.673 | 7.537 (7.473–7.585) | 44.291 | 5, 1,696 / 26, 10,864 / 159, 65,544 |

Median teardown times range from 0.035 to 0.071 µs, with zero allocation
requests.

The native array's small interior step avoids the SVD on the 5 × 2 wide
fit. Tightening the radius makes that first step enter augmented-model
assembly, SVD, and the radius-constrained solve. Fixed nalgebra advertises a
native SVD hook, so TRF goes through factorization on both 5 × 2 fits. The
hook falls back to Basin's Jacobi SVD below six columns. At eight columns
nalgebra runs its own SVD. It takes about 7–8 µs per first step here versus
13–14 µs for the array path, with more allocation requests. Source and
sampled stacks point to the SVD and its dispatch as separate concerns from
storage.

On the tight 5 × 2 array fit, factorization and the radius-constrained
solve account for 23% each, with another 11% in the attempted interior
step. On the tight 16 × 8 fit, factorization accounts for 92% with arrays
and 86% with nalgebra. The respective shares for solving with the retained
factorization are 3% and 5%. The recorded wide 5 × 2 array solve reaches
the interior kernel and has no recurring call stack through SVD.

### Two-column TRF follow-up

TRF now tries the existing Cholesky step for `f64` models with two free
coordinates. The SVD handles models that fail the conditioning or rank checks
and steps that exceed the radius. The comparison uses parent revision
`dff113e` and the change, with the same compiler, backend, and CPU as above.
Run the timing binaries with `--bench trf/5x2/` for eight sweeps, alternating
which revision goes first. Each revision has 88 measured batches of 128
solves per fit. Total time sums the four phases for each batch. The table
gives median nanoseconds with interquartile ranges. Allocation counts come
from a separate sweep with the allocation build.

| Fit and phase | Before ns (IQR) | After ns (IQR) | Requests, bytes before | Requests, bytes after |
| --- | ---: | ---: | ---: | ---: |
| Wide, first step | 299 (296–303) | 148 (146–150) | 9, 392 | 0, 0 |
| Wide, total | 594 (591–600) | 440 (436–445) | 16, 1,032 | 7, 640 |
| Tight, first step | 451 (448–454) | 490 (489–491) | 9, 392 | 9, 392 |
| Tight, total | 2,229 (2,220–2,262) | 2,238 (2,230–2,283) | 52, 2,600 | 43, 2,208 |

Both revisions converge in one wide-radius or five tight-radius iterations,
using two or six evaluations each of the residual and Jacobian. Every final
coordinate is within `4.5e-16` of the analytic solution and independently
recomputed objectives are below `3e-31`. The array controls retain identical
iterates and their median first-step times move by at most 2.3%.

The tight first step still needs SVD after the Cholesky attempt. The final
step fits within the radius and skips SVD, saving nine allocation requests.
The tight fit's total timing ranges overlap.

## SLSQP and the Powell solvers

Paired runs change the public parameter carrier from `[f64; 6]` to
`Vec<f64>`. The quadratic, constraint matrices, solver settings, and
in-place SLSQP gradient evaluation are shared. The `linear1` and `linear3`
cases have the same three linear inequality rows with one or three binding
at the analytic solution. BOBYQA uses a box with one binding bound and
NEWUOA uses the unconstrained quadratic. LINCOA, BOBYQA, and NEWUOA use 13
and 28 interpolation points.

Every pair produces the same iteration count, evaluation counts, stop code,
selected objective, and fingerprint of the published iterates and costs.
All runs converge, return within `1e-4` of the analytic solution, and pass
an independent objective check. The pair measures the impact of the
parameter carrier including callback buffers, publication, and code
generation. The array runs expose the remaining allocations, which include
shared solver and executor work.

Each pair is array / Vec. Timings are median microseconds per solve phase.
The last column shows the range for the array's remaining phase.

| Case | Initialize | First step | Remaining | Drop | Total requests | Total bytes | Array remaining range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SLSQP, free | 0.88 / 1.02 | 0.97 / 1.05 | 4.18 / 4.49 | 0.19 / 0.23 | 42 / 54 | 3,023 / 3,551 | 4.09–4.29 |
| SLSQP, box | 2.17 / 2.19 | 1.55 / 1.61 | 13.42 / 13.94 | 0.38 / 0.20 | 143 / 159 | 18,514 / 19,234 | 13.30–13.54 |
| SLSQP, linear1 | 1.46 / 1.54 | 1.25 / 1.36 | 10.76 / 11.41 | 0.20 / 0.23 | 178 / 194 | 10,642 / 11,362 | 10.68–10.92 |
| SLSQP, linear3 | 1.63 / 1.71 | 1.44 / 1.51 | 6.92 / 7.25 | 0.20 / 0.23 | 164 / 176 | 9,498 / 10,026 | 6.86–6.99 |
| COBYLA, linear1 | 1.77 / 1.95 | 1.70 / 1.75 | 227.35 / 231.73 | 0.70 / 0.41 | 451 / 455 | 16,414 / 16,558 | 225.84–232.63 |
| COBYLA, linear3 | 1.78 / 1.97 | 1.97 / 2.02 | 224.79 / 230.17 | 0.39 / 0.42 | 409 / 413 | 15,406 / 15,550 | 223.78–226.02 |
| LINCOA, linear1, 13 | 1.10 / 1.18 | 2.73 / 2.80 | 153.09 / 154.76 | 0.17 / 0.18 | 4,123 / 4,261 | 258,689 / 265,313 | 151.97–155.74 |
| LINCOA, linear1, 28 | 2.36 / 2.80 | 5.63 / 5.69 | 340.69 / 342.10 | 0.20 / 0.24 | 4,570 / 4,732 | 457,500 / 465,276 | 338.68–345.28 |
| LINCOA, linear3, 13 | 1.09 / 1.19 | 2.75 / 2.81 | 161.41 / 163.06 | 0.17 / 0.18 | 4,409 / 4,556 | 281,005 / 288,061 | 160.36–162.18 |
| LINCOA, linear3, 28 | 2.38 / 2.81 | 5.63 / 5.69 | 322.17 / 323.87 | 0.21 / 0.24 | 4,268 / 4,427 | 435,094 / 442,726 | 319.99–324.82 |
| BOBYQA, 13 | 0.98 / 1.11 | 3.16 / 3.20 | 112.30 / 113.71 | 0.13 / 0.14 | 3,353 / 3,438 | 211,240 / 215,320 | 110.82–112.81 |
| BOBYQA, 28 | 2.57 / 2.84 | 6.51 / 6.58 | 312.63 / 313.37 | 0.18 / 0.20 | 4,699 / 4,817 | 416,128 / 421,792 | 309.81–313.97 |
| NEWUOA, 13 | 0.56 / 0.69 | 2.26 / 2.29 | 109.42 / 111.51 | 0.12 / 0.13 | 1,817 / 1,917 | 113,064 / 117,864 | 108.71–110.50 |
| NEWUOA, 28 | 1.63 / 1.94 | 4.32 / 4.35 | 207.72 / 209.55 | 0.17 / 0.18 | 1,992 / 2,111 | 175,544 / 181,256 | 206.97–208.97 |

The unconstrained SLSQP run drops from 54 allocation requests to 42 with
array parameters. In the linear cases, the first array step alone makes
16 requests with one binding row and 21 with three. The QP path accounts
for 59–63% of sampled cycles across the free and two linear cases. The
least-squares solve within it accounts for 49–53%, and the separate BFGS
factor update accounts for 12–15%.

### SLSQP least-squares scratch follow-up

The comparison uses revision `525e0e0` and the scratch reuse change, with
Rust 1.89.0 and the same machine and backend as above. Build the timing and
allocation binaries for each revision with `--features nalgebra_v0_35`.
Run `--bench slsqp/` on CPU 6 for eight timing sweeps, alternating which
revision runs first. Each revision has 88 measured batches of 128 solves
per case. The total includes initialization, iteration, and teardown.
Allocation counts and cumulative requested bytes come from a separate sweep.

The audit matched the published iterates and objectives, evaluation counts,
iteration counts, and stop codes in both builds. Every case met the same
analytic solution check. Time ratios are medians and interquartile ranges
of paired batches, with lower ratios indicating shorter solves.

| Case | Carrier | Requests before → after | Bytes before → after | Median µs before → after | Time ratio (IQR) |
| --- | --- | ---: | ---: | ---: | ---: |
| Free | Array | 42 → 42 | 3,023 → 3,023 | 5.645 → 5.551 | 0.977 (0.965–0.993) |
| Free | Vec | 54 → 54 | 3,551 → 3,551 | 5.954 → 5.741 | 0.962 (0.953–0.973) |
| Box | Array | 143 → 48 | 18,514 → 5,450 | 15.303 → 14.393 | 0.941 (0.938–0.946) |
| Box | Vec | 159 → 64 | 19,234 → 6,170 | 15.733 → 14.866 | 0.944 (0.939–0.950) |
| One active inequality | Array | 178 → 77 | 10,642 → 5,626 | 11.908 → 11.012 | 0.926 (0.923–0.930) |
| One active inequality | Vec | 194 → 93 | 11,362 → 6,346 | 12.394 → 11.442 | 0.922 (0.918–0.927) |
| Three active inequalities | Array | 164 → 68 | 9,498 → 4,930 | 8.778 → 8.174 | 0.932 (0.928–0.936) |
| Three active inequalities | Vec | 176 → 80 | 10,026 → 5,458 | 9.102 → 8.475 | 0.931 (0.926–0.935) |

### Powell allocation and timing

The Powell runs retain 94–99% of the allocation requests with array
parameters. The remaining-step phase dominates time, and the profiles
locate that work in the trust-region subproblems and interpolation or
simplex updates.

| Array case | Internal phases and inclusive cycle shares |
| --- | --- |
| COBYLA, linear3 | Linear trust-region subproblem 40%, simplex update 25% |
| LINCOA, linear3, 13 points | Geometry step 33%, active-set trust-region step 20% |
| LINCOA, linear3, 28 points | Geometry step 38%, active-set trust-region step 13% |
| BOBYQA, 13 points | Geometry step 28%, box trust-region step 18% |
| BOBYQA, 28 points | Model rescue 27%, geometry step 23%, box trust-region step 9% |
| NEWUOA, 13 and 28 points | Geometry work 70% and 71%, including `biglag` at 40% and 31% |

The larger BOBYQA model enters rescue and uses 73 objective calls versus
40 with 13 points. LINCOA with three binding rows uses 65 versus 51, and
NEWUOA uses 64 versus 47. Comparisons across model sizes therefore include
changes in solver work. The array and Vec pairs at each individual size
hold that work fixed.

### Powell buffer reuse follow-up

BOBYQA, LINCOA, and NEWUOA reuse storage for interpolation updates and
Lagrange geometry steps. BOBYQA also reuses buffers while reinstating
points during a rescue. COBYLA already reused its simplex and geometry
buffers. Its penalty calculation now reduces constraint values directly
without allocating vectors for the minima and maxima.

The comparison uses revision `300686f` and the buffer reuse change. Both
builds use Rust 1.89.0, the workspace lockfile and bench profile, and
`--features nalgebra_v0_35`. The trials are serial `f64` runs on an AMD
Ryzen 7 8700G pinned to logical CPU 6. Run `--bench <case>` for each case
in both builds, alternating which build goes first. There are eight
sweeps with 11 measured batches of 128 fresh solves per case and build.
Total time includes initialization, iteration, and teardown. Allocation
requests and cumulative requested bytes come from a separate sweep.

The audit matched published trajectory fingerprints, final points and
costs, termination codes, and iteration and objective evaluation counts
for all 20 cases. Each run passed the analytic solution check. BOBYQA
used 40 objective evaluations and zero rescues with 13 interpolation
points, and 73 evaluations and one rescue with 28 points, on both
carriers. The rescue counts come from separate builds that log each
entry to `bobyqa::rescue::rescue`. COBYLA used 176 and 155 evaluations
with one and three active inequalities, respectively. LINCOA used 48 and
66 evaluations with one active inequality at 13 and 28 points, and 51
and 65 with three. NEWUOA used 47 and 64 evaluations at 13 and 28 points.

Times are medians per solve. The ratio column gives the median and
interquartile range of the after-to-before ratios for paired batches.
BOBYQA, LINCOA, and NEWUOA have lower median times in every measured case.
COBYLA saves 16 requests per solve, and the timing differences are about
1% or less. The interquartile range includes parity for the one-active
case with `Vec` parameters.

| Case | Parameter type | Requests before → after | Bytes before → after | Median µs before → after | Paired time ratio (IQR) |
| --- | --- | ---: | ---: | ---: | ---: |
| BOBYQA, 13 points | Array | 3,353 → 1,227 | 211,240 → 66,764 | 97.63 → 84.99 | 0.868 (0.859–0.876) |
| BOBYQA, 13 points | Vec | 3,438 → 1,312 | 215,320 → 70,844 | 98.43 → 85.54 | 0.868 (0.855–0.873) |
| BOBYQA, 28 points | Array | 4,699 → 1,296 | 416,128 → 87,692 | 274.65 → 242.36 | 0.882 (0.880–0.886) |
| BOBYQA, 28 points | Vec | 4,817 → 1,414 | 421,792 → 93,356 | 274.90 → 242.58 | 0.882 (0.880–0.886) |
| COBYLA, 1 active | Array | 451 → 435 | 16,414 → 16,030 | 197.30 → 194.93 | 0.989 (0.985–0.993) |
| COBYLA, 1 active | Vec | 455 → 439 | 16,558 → 16,174 | 200.47 → 200.00 | 0.997 (0.994–1.005) |
| COBYLA, 3 active | Array | 409 → 393 | 15,406 → 15,022 | 196.07 → 193.68 | 0.988 (0.986–0.991) |
| COBYLA, 3 active | Vec | 413 → 397 | 15,550 → 15,166 | 199.38 → 198.18 | 0.994 (0.992–0.996) |
| LINCOA, 1 active, 13 points | Array | 4,123 → 1,912 | 258,689 → 95,045 | 131.54 → 111.00 | 0.843 (0.838–0.849) |
| LINCOA, 1 active, 13 points | Vec | 4,261 → 2,050 | 265,313 → 101,669 | 132.22 → 112.34 | 0.849 (0.846–0.854) |
| LINCOA, 1 active, 28 points | Array | 4,570 → 2,072 | 457,500 → 128,412 | 295.66 → 244.76 | 0.828 (0.825–0.830) |
| LINCOA, 1 active, 28 points | Vec | 4,732 → 2,234 | 465,276 → 136,188 | 297.75 → 246.61 | 0.828 (0.826–0.831) |
| LINCOA, 3 active, 13 points | Array | 4,409 → 1,911 | 281,005 → 96,277 | 139.14 → 117.46 | 0.843 (0.839–0.847) |
| LINCOA, 3 active, 13 points | Vec | 4,556 → 2,058 | 288,061 → 103,333 | 140.61 → 118.56 | 0.843 (0.839–0.845) |
| LINCOA, 3 active, 28 points | Array | 4,268 → 1,881 | 435,094 → 120,348 | 279.76 → 232.79 | 0.833 (0.830–0.835) |
| LINCOA, 3 active, 28 points | Vec | 4,427 → 2,040 | 442,726 → 127,980 | 282.20 → 233.90 | 0.829 (0.824–0.834) |
| NEWUOA, 13 points | Array | 1,817 → 693 | 113,064 → 41,552 | 94.90 → 86.02 | 0.907 (0.904–0.909) |
| NEWUOA, 13 points | Vec | 1,917 → 793 | 117,864 → 46,352 | 96.88 → 88.52 | 0.914 (0.910–0.917) |
| NEWUOA, 28 points | Array | 1,992 → 749 | 175,544 → 56,536 | 181.25 → 171.31 | 0.945 (0.943–0.947) |
| NEWUOA, 28 points | Vec | 2,111 → 868 | 181,256 → 62,248 | 183.09 → 173.42 | 0.947 (0.943–0.950) |
