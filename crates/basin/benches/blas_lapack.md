# Single-threaded BLAS and LAPACK benchmarks

The solver and math code comes from Basin at `baf36fa`. All measurements
use `f64`, Rust 1.89.0, nalgebra 0.35.0, ndarray 0.17.2, and LP64 OpenBLAS
0.3.33 (Zen kernel). The timed processes ran on logical CPU 10 of an AMD
Ryzen 9 7900 under Linux. OpenBLAS and OpenMP used one thread and Basin's
`parallel` feature was disabled. The two builds used the workspace lockfile
and bench profile. The tables report pure Rust → opt-in using medians
of 30 Criterion samples per build from the first sweep. Each sample
divides elapsed time by the number of calls in that batch. A second
sweep repeated selected cases in reverse build order. Solver timings
include initialization and callbacks. The harnesses prepare fixtures
and starting points outside the timed interval.

## ndarray dispatch

GDB breakpoints on the OpenBLAS entry points confirmed the paths used by
Basin's `GramMatrix`, `MatVec`, and `MatTransposeVec` implementations.

- Gram uses ndarray's native multiply for at least five columns and
  `rows * cols * cols >= 256`. For BLAS-compatible layouts, ndarray 0.17.2
  calls GEMM when any multiplication dimension exceeds seven. A 7 × 7
  matrix uses ndarray's `matrixmultiply` backend, an 8 × 7 matrix
  reaches GEMM, and a 256 × 4 matrix uses Basin's row loop.
- The two matrix-vector products use ndarray at 128 entries. With a
  compatible layout, ndarray calls GEMV in both directions. The 8 × 15
  and 8 × 16 cases straddle that cutoff. The reusable
  `mat_transpose_vec_to` method shares the cutoff and delegates to
  ndarray's `general_mat_vec_mul` above it.
- The 64 × 30 row-major and column-major cases both reached GEMM and GEMV.
  Taking every other column from row-major storage prevents both calls.
  The transpose product on that view still reaches BLAS DOT for each
  length-64 column. The forward product uses length-30 rows, below
  ndarray's 32-entry DOT cutoff.

The kernel preflights check every output against independent scalar sums
within `1e-10`. Timings include output allocation and destruction.

| Matrix shape and layout | Gram (µs) | Forward product (µs) | Transpose product (µs) |
| --- | ---: | ---: | ---: |
| 8 × 7 row-major | 0.089 → 0.117 | 0.025 → 0.025 | 0.032 → 0.032 |
| 8 × 16 row-major | 0.157 → 0.207 | 0.039 → 0.055 | 0.058 → 0.049 |
| 64 × 30 row-major | 2.30 → 2.73 | 0.363 → 0.169 | 0.723 → 0.177 |
| 64 × 30 column-major | 2.51 → 2.99 | 0.588 → 0.141 | 0.250 → 0.162 |
| 64 × 30 strided | 2.55 → 2.53 | 0.590 → 0.597 | 0.730 → 0.532 |
| 399 × 200 row-major | 423 → 442 | 8.90 → 4.92 | 43.1 → 5.59 |
| 1,024 × 256 row-major | 1,832 → 1,862 | 30.2 → 21.3 | 400 → 22.4 |

GEMM brought no consistent speedup. The contiguous transpose product had
the largest gains across both sweeps, 5.3–7.7× at 399 × 200 and
14.1–17.8× at 1,024 × 256. The forward product slowed at 128 entries
and sped up on the larger contiguous matrices. The strided transpose
product gained 1.4× in the first sweep and was flat in the second.

## Gauss–Newton and Levenberg–Marquardt

The linear fits store an identity block and adjacent-pair coupling in
dense matrices. Both solvers use normal equations. All runs converged with
maximum parameter error at most `1e-7`. Gauss–Newton used one iteration
and two residual and Jacobian calls each. Levenberg–Marquardt used the
same counts at 2 and 20 parameters. At 200 parameters it used five
iterations and six calls of each kind.

| Complete solve | 2 parameters (µs) | 20 parameters (µs) | 200 parameters (ms) |
| --- | ---: | ---: | ---: |
| Gauss–Newton, ndarray | 0.295 → 0.293 | 3.59 → 3.19 | 1.24 → 1.19 |
| Gauss–Newton, nalgebra | 0.243 → 0.340 | 3.18 → 3.39 | 1.26 → 1.14 |
| Levenberg–Marquardt, ndarray | 0.589 → 0.615 | 4.97 → 4.59 | 11.40 → 11.99 |
| Levenberg–Marquardt, nalgebra | 0.473 → 0.632 | 5.02 → 5.33 | 8.75 → 7.38 |

For nalgebra's standalone Cholesky solve, median times at 10, 20, and
30 columns were 0.277 → 0.414 µs, 0.880 → 0.997 µs, and 2.10 → 1.72 µs.
Both nalgebra solvers reached LAPACK's `dpotrf`. At 200 parameters,
LAPACK cut nalgebra solve times by 9–10% for Gauss–Newton and 16–17%
for Levenberg–Marquardt across the two sweeps. ndarray uses Basin's Rust
Cholesky solver in both builds. Its 200-parameter
Levenberg–Marquardt solve took 5% longer with BLAS in both sweeps.

## CMA-ES

The nalgebra runs use Sphere, seed 42, initial mean 3 in each coordinate,
initial step size 0.3, and one covariance eigensolve per generation.
Both builds reached the independently verified objective target `1e-8`.
The supplied covariance eigensolvers take different trajectories, as shown
by the counts.

| Parameters | Time (ms) | Generations | Objective calls |
| --- | ---: | ---: | ---: |
| 4 | 0.101 → 0.176 | 73 → 73 | 666 → 666 |
| 16 | 2.23 → 3.48 | 196 → 200 | 2,561 → 2,613 |
| 32 | 13.61 → 20.23 | 312 → 301 | 4,695 → 4,530 |

CMA-ES took 1.5–1.7 times as long with LAPACK. At 32 parameters, LAPACK
took 6.6 ms longer with 11 fewer generations in the first sweep.

## Trust-region reflective

TRF fits a dense seeded design with 16 residuals per parameter. The finite
bounds are `[-1.25, 1.25]`, with the known optimum inside the box. All
pairs matched termination, iteration counts, and residual and Jacobian
calls. Every fit met the parameter error and residual norm targets of
`2e-8` and satisfied its bounds.

| Parameters and bounds | nalgebra (ms) | ndarray (ms) | Iterations |
| --- | ---: | ---: | ---: |
| 2, unbounded | 0.00194 → 0.00189 | 0.00189 → 0.00191 | 2 |
| 8, unbounded | 0.0430 → 0.0429 | 0.0367 → 0.0491 | 2 |
| 32, unbounded | 1.93 → 1.21 | 1.88 → 1.06 | 3 |
| 64, unbounded | 12.76 → 6.14 | 13.22 → 5.36 | 3 |
| 192, unbounded | 428 → 139 | 472 → 130 | 4 |
| 32, finite box | 4.44 → 2.66 | 4.07 → 2.44 | 7 |
| 192, finite box | 846 → 277 | 889 → 262 | 8 |

TRF reaches `dgesdd` with both opt-in builds at 32 parameters and above
on this tall design. nalgebra uses its Rust SVD at eight columns.
ndarray calls LAPACK at eight columns and takes 34% longer for that solve.
At 192 parameters, solve times fell by factors of 2.7–3.6 across the two
sweeps. For example, the unbounded nalgebra fit took 427–429 ms
(interquartile range) in pure Rust and 138–139 ms with LAPACK in the
first sweep. The second sweep gave 430–438 ms and 153–170 ms.

## Sampled CPU cost

The six profiles captured 3,061–3,219 samples each with zero lost
samples. Shares use sampled user-space cycles across the repeated
benchmark, including fixture setup. OpenBLAS shares use the sampled
instruction locations because some call stacks stop inside its kernels.
Function shares include their callees.

| Opt-in solve | OpenBLAS | Basin and Rust backend work |
| --- | ---: | --- |
| Gauss–Newton, nalgebra, 200 parameters | 6% | 82% forming the Gram matrix, about 4% in matrix-vector products |
| Levenberg–Marquardt, nalgebra, 200 parameters | 12% | 81% forming the Gram matrix, about 2% in matrix-vector products |
| CMA-ES, nalgebra, 32 parameters | 86% | About 4% in matrix-vector products and 3% in covariance rank-one updates |
| Box TRF, nalgebra, 192 parameters | 77% | 8.2% packing the Jacobian, 2.2% computing the gradient and bound scaling |
| Box TRF, ndarray, 192 parameters | 82% | 2.6% packing the Jacobian, 1.6% computing the gradient and bound scaling |

Pure-Rust CMA-ES spent 77% of sampled cycles in nalgebra's eigensolver.
In the LAPACK run, the tridiagonal eigensolve `dsteqr` and its callees
alone accounted for 59%. In TRF, OpenBLAS runs the SVD. The quadratic
model evaluation accounted for about 1% in each TRF profile. Bound-aware
step selection registered less than 0.1% on these fits with an interior
optimum.

## SYRK for Gram matrices

This follow-up uses the solver and math code at `567ad04` and the same
single-threaded `f64` build and CPU settings as above. The benchmark adapter
calls LP64 OpenBLAS `cblas_dsyrk` for one triangle of the Gram matrix and
mirrors it into the other. Kernel timings include allocation, mirroring,
and destruction. nalgebra uses column-major inputs and ndarray uses
row-major inputs. Both pass their contiguous data directly to BLAS.

The full-solve benchmark swaps the Gram calculation on the same dense
least-squares fixture. The residual and Jacobian callbacks, matrix-vector
products, and Cholesky solves use the same backend in each pair. The kernel
preflights check both triangles against independent sums within `1e-10`.
All solve pairs converge within `1e-7` of the known parameters, with
identical iteration, residual, and Jacobian counts.

These Gram times are medians of 30 samples from the first sweep. Each
pair gives the existing backend kernel followed by SYRK.

| Jacobian | nalgebra (µs) | ndarray (µs) |
| --- | ---: | ---: |
| 3 × 2 | 0.017 → 0.059 | 0.024 → 0.061 |
| 39 × 20 | 1.36 → 0.88 | 0.75 → 0.69 |
| 64 × 30 | 3.36 → 2.30 | 2.73 → 2.08 |
| 119 × 60 | 30.5 → 10.3 | 14.9 → 15.3 |
| 399 × 200 | 1,021 → 269 | 445 → 260 |
| 1,024 × 256 | 3,675 → 1,217 | 1,892 → 1,119 |
| 4,096 × 8 | 15.6 → 17.6 | 13.6 → 14.1 |

Across both sweeps of the 399 × 200 case, SYRK plus mirroring was
3.8× faster than nalgebra's column dot products and 1.7× faster than
ndarray's GEMM. The interquartile ranges in the second sweep were
1,015–1,029 µs and 270–271 µs for nalgebra, and 448.0–449.2 µs and
260.7–261.3 µs for ndarray. The ndarray 119 × 60 case was noisy in the
first sweep and improved from 14.8 to 9.74 µs in the focused repeat.
The 4,096 × 8 case shows why the crossover also depends on the number
of columns.

| Complete 200-parameter solve | Existing → SYRK (ms), focused repeat | Speedup across sweeps |
| --- | ---: | ---: |
| Gauss–Newton, nalgebra | 1.15 → 0.437 | 1.96–2.81× |
| Levenberg–Marquardt, nalgebra | 7.37 → 2.93 | 2.52–3.54× |
| Gauss–Newton, ndarray | 1.20 → 1.01 | 1.06–1.19× |
| Levenberg–Marquardt, ndarray | 12.23 → 11.09 | 1.09–1.10× |

These are medians of 30 samples per case. The largest nalgebra LM
ratio came from a sweep where the baseline took 10.24 ms. The two
repeat medians for that baseline were 7.31 and 7.37 ms. At 20
parameters nalgebra improved with both solvers and ndarray was nearly
flat. The two-parameter solves slowed on both backends.

### Backend dispatch

The opt-in backends now use Fortran BLAS `DSYRK` for packed `f64`
Jacobians that meet both cutoffs.

| Backend | Minimum columns | Minimum `rows × cols²` |
| --- | ---: | ---: |
| Dynamic nalgebra with LAPACK | 20 | 15,000 |
| Row-major ndarray with BLAS | 30 | 50,000 |

The existing kernels handle smaller, narrower, and strided inputs, other
scalar types, and requests outside the LP64 range. The runtime adapter
mirrors the computed triangle to return a full Gram matrix.

With this dispatch, the 399 × 200 Gram product went from 1,063 to
275 µs for nalgebra and from 456 to 263 µs for ndarray on the same
single-threaded OpenBLAS setup. Those are medians of 30 samples. The
200-parameter full solves matched termination and evaluation counts.
Two interleaved timing pairs of 20 samples each gave nalgebra speedups
of 2.44–2.50× for Gauss–Newton and 1.68–2.38× for
Levenberg–Marquardt. The ndarray solve timings varied more.
Gauss–Newton speedups ranged from 1.03 to 1.36×, and
Levenberg–Marquardt ratios ranged from 0.94 to 1.16×.

## Reproduce

Run these Bash commands from the repository root in the development shell.
Replace CPU 10 with an idle logical CPU on the benchmark machine.

```bash
set -euo pipefail
mkdir -p target
out=$(mktemp -d "$PWD/target/blas-lapack.XXXXXXXX")
features=nalgebra_v0_35,ndarray_v0_17,faer_v0_24,problems
opt_in=$features,nalgebra_v0_35-lapack,ndarray_v0_17-blas
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE RAYON_NUM_THREADS=1
export LD_LIBRARY_PATH="$OPENBLAS_LP64_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

build() {
  local mode=$1 profile=$2 bench=$3 features=$4 artifact
  shift 4
  cargo rustc --locked -p basin --profile "$profile" --bench "$bench" \
    --features "$features" --message-format json -- "$@" > "$out/$mode-$bench.jsonl"
  artifact=$(jq -er --arg name "$bench" \
    'select(.target.name == $name and .executable) | .executable' \
    "$out/$mode-$bench.jsonl")
  cp "$artifact" "$out/$mode-$bench"
}

for bench in lm_backends solver_backends trf_backends; do
  build pure bench "$bench" "$features"
  build native bench "$bench" "$opt_in" -L "$OPENBLAS_LP64_LIB" -l openblas
done

run() {
  local mode=$1 bench=$2 filter=$3 warmup=${4:-0.35} measurement=${5:-0.8}
  taskset -c 10 "$out/$mode-$bench" "$filter" --test
  CRITERION_HOME="$out/criterion-$mode" taskset -c 10 "$out/$mode-$bench" \
    "$filter" --bench --noplot --warm-up-time "$warmup" --measurement-time "$measurement" \
    --sample-size 30 --nresamples 5000
}
run pure lm_backends '^ndarray_products/|^lm_solve_spd/nalgebra/'
run native lm_backends '^ndarray_products/|^lm_solve_spd/nalgebra-lapack/'
run native solver_backends '^((lm|gn)_denselsq_n(2|20|200)/(ndarray|nalgebra-lapack)|cmaes_sphere_n[0-9]+/nalgebra-lapack)$'
run pure solver_backends '^((lm|gn)_denselsq_n(2|20|200)/(ndarray|nalgebra)|cmaes_sphere_n[0-9]+/nalgebra)$'
run pure trf_backends '^trf_(denselsq|boxlsq)_n[0-9]+/(nalgebra|ndarray)$'
run native trf_backends '^trf_(denselsq|boxlsq)_n[0-9]+/(nalgebra-lapack|ndarray-blas)$'
```

For the original SYRK prototype comparison, build the native binaries at
`cbd57d1` from a separate checkout with the same environment. On current
builds, the standard backend cases include size-gated SYRK dispatch.

```bash
run native lm_backends '^syrk_gram_' 0.25 0.6
run native solver_backends '^(gn|lm)_denselsq_n(2|20|60|200)/(nalgebra-lapack|nalgebra-syrk|ndarray|ndarray-syrk)$' 0.25 0.6
```

To observe a dispatch, break at the corresponding OpenBLAS symbol during
a single `--test` run. For example, `8x7-row` hits this breakpoint and
`7x7-row` exits normally.

```bash
gdb -nx -batch -ex 'set breakpoint pending on' -ex 'break cblas_dgemm' -ex run \
  --args "$out/native-lm_backends" ndarray_products/gram/8x7-row --exact --test
```

Use a separate profiling build for sampled CPU cost.

```bash
for bench in solver_backends trf_backends; do
  RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C force-frame-pointers=yes" \
    build profile profiling "$bench" "$opt_in" -L "$OPENBLAS_LP64_LIB" -l openblas
done
RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C force-frame-pointers=yes" \
  build profile-pure profiling solver_backends "$features"
taskset -c 10 perf record -e cycles:u -F 799 --call-graph dwarf,16384 --user-callchains \
  -o "$out/trf-box.data" -- "$out/profile-trf_backends" \
  trf_boxlsq_n192/nalgebra-lapack --exact --bench --profile-time 4
perf report --stdio --children --inline -i "$out/trf-box.data"
```
