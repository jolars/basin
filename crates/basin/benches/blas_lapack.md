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
for Levenberg–Marquardt across the two sweeps. Both builds used Basin's Rust
Cholesky solver for ndarray. Its 200-parameter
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

## LAPACK Cholesky solves for ndarray

Both builds enable `ndarray-blas` on ndarray 0.17.2. The baseline uses Basin
at `3e98b71` with the new benchmark cases. This keeps Gram products,
matrix-vector products, and solver settings the same in both runs. Timing used
Rust 1.89.0, the workspace bench profile, and LP64 OpenBLAS 0.3.33 (Zen kernel)
with one thread on logical CPU 6 of an AMD Ryzen 7 8700G under Linux.

The kernel benchmark solves deterministic, diagonally dominant systems. It
checks each solution against the known parameters to within `64ε`. Timing
includes a writable matrix copy, the right-hand side copy, any layout packing,
and result destruction. LAPACK reads packed column-major matrices directly
from the copy. A row-major copy is the transpose in LAPACK's column-major
layout, so `POTRF` and `POTRS` use the upper triangle to read ndarray's lower
triangle. Strided matrices are packed into row-major storage.
[LAPACK `POTRF`](https://www.netlib.org/lapack/explore-html/d2/d09/group__potrf_ga84e90859b02139934b166e579dd211d4.html)
[LAPACK `POTRS`](https://www.netlib.org/lapack/explore-html/d3/dc8/group__potrs_ga70a04d13ff2123745a26b1e236212cf7.html)

The first sweep enabled LAPACK at every tested size. Ratios divide the median
Rust time by the median LAPACK time, using 30 Criterion samples per case.

| System order | `f32` row | `f32` column | `f32` strided | `f64` row | `f64` column | `f64` strided |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.39× | 0.45× | 0.44× | 0.39× | 0.43× | 0.42× |
| 16 | 0.98× | 1.03× | 0.90× | 1.03× | 1.27× | 1.05× |
| 20 | 1.04× | 1.21× | 0.99× | 1.17× | 1.42× | 1.20× |
| 24 | 1.23× | 1.49× | 1.21× | 1.34× | 1.61× | 1.35× |
| 32 | 1.58× | 1.90× | 1.54× | 1.65× | 1.99× | 1.62× |

The first tested size with a gain in all layouts was 16 for `f64` and 24
for `f32`. The dispatch starts at 32 for both precisions, where all six cases
saved at least a third of the original time. The smaller systems use Basin's
Rust solver. Calls traced at the LAPACK entry points confirmed both precisions
and all three layouts used `POTRF` and `POTRS` at 32. The 24-row cases used Rust.

| Precision and layout | Order 32, Rust → LAPACK (µs) | Order 200, Rust → LAPACK (µs) |
| --- | ---: | ---: |
| `f32` row | 3.53 → 2.23 | 684 → 60.6 |
| `f32` column | 3.74 → 1.97 | 692 → 51.2 |
| `f32` strided | 3.74 → 2.43 | 693 → 66.9 |
| `f64` row | 3.88 → 2.35 | 697 → 109 |
| `f64` column | 4.14 → 2.09 | 708 → 86.0 |
| `f64` strided | 4.15 → 2.57 | 709 → 111 |

After enabling the cutoff, a focused row-major repeat gave 3.53 → 2.17 µs
in `f32` and 3.88 → 2.34 µs in `f64` at 32 rows. At two rows, both
precisions were within 1 ns of their Rust baselines.

The complete `f64` solves used the dense linear least-squares fixture described
above. Timing includes executor and solver construction and all evaluations.
Both implementations converged within `1e-7` of the known parameters, with
identical iteration, residual, and Jacobian counts at each size. Gauss–Newton
used one iteration and two calls of each kind. Levenberg–Marquardt used three
iterations and four calls of each kind at 60 parameters and five iterations
and six calls at 200. The table gives medians of 30 samples from the first
focused comparison with the cutoff enabled.

| Complete solve | 60 parameters, Rust → LAPACK (µs) | 200 parameters, Rust → LAPACK (ms) |
| --- | ---: | ---: |
| Gauss–Newton | 33.9 → 23.0 | 1.00 → 0.411 |
| Levenberg–Marquardt | 193 → 116 | 10.88 → 3.17 |

At 200 parameters, the interquartile ranges were 1.002–1.004 ms and
0.409–0.412 ms for Gauss–Newton, and 10.856–10.904 ms and 3.165–3.172 ms
for Levenberg–Marquardt. A repeat in reverse build order gave the same
speedups to two significant digits. An earlier sweep overlapped with heavy
host load and showed substantial drift between builds. With the cutoff, the
two-parameter Gauss–Newton fit took about 0.28 µs in both builds. The
Levenberg–Marquardt fit took 0.57–0.58 µs on the baseline and 0.59 µs with
dispatch. The ungated LAPACK build slowed both solvers at two and six
parameters and was roughly even at 20.

## GEMV and GER for nalgebra

The baseline uses Basin at `44813442` with the benchmark harness added.
Both builds enable `nalgebra_v0_35-lapack` and use nalgebra 0.35.0, Rust
1.89.0, and the workspace bench profile. Timings use single-threaded LP64
OpenBLAS 0.3.33 (Zen kernel) on logical CPU 6 of an AMD Ryzen 7 8700G
under Linux. Existing LAPACK factorizations and SYRK dispatch are active
in both builds.

The kernel sweep compares nalgebra with direct Fortran BLAS calls on
the same packed column-major matrices. The forward product includes
output allocation. The transpose product reuses its output, and GER
updates the same matrix in place, alternating the sign of the update
to bound its magnitude. Preflight checks compare both implementations
against scalar sums or outer products with exactly representable inputs.
The table gives medians of 30 samples in nanoseconds.

| Precision and shape | Forward, Rust → GEMV | Transpose, Rust → GEMV | Rank one, Rust → GER |
| --- | ---: | ---: | ---: |
| `f32`, 16 × 16 | 48 → 43 | 43 → 46 | 24 → 63 |
| `f64`, 16 × 16 | 52 → 51 | 43 → 50 | 38 → 70 |
| `f32`, 32 × 32 | 91 → 66 | 136 → 73 | 70 → 132 |
| `f64`, 32 × 32 | 133 → 96 | 137 → 97 | 125 → 175 |
| `f32`, 128 × 128 | 962 → 549 | 1,761 → 629 | 964 → 863 |
| `f64`, 128 × 128 | 1,912 → 1,042 | 1,789 → 979 | 1,940 → 1,412 |
| `f32`, 200 × 200 | 2,355 → 1,216 | 4,186 → 1,360 | 2,357 → 2,384 |
| `f64`, 200 × 200 | 4,663 → 2,595 | 4,297 → 2,330 | 4,702 → 4,360 |
| `f64`, 384 × 384 | 18,335 → 11,240 | 16,005 → 9,510 | 18,024 → 11,151 |
| `f64`, 399 × 200 | 9,973 → 4,872 | 9,563 → 4,491 | — |

Basin uses GEMV for products with owned dynamic matrices in both
precisions, including products that reuse the transpose output. A matrix
must have at least 16 rows, 16 columns, and 1,024 entries. Basin uses GER
for symmetric and general `f64` rank-one updates at order 128 and above.
The Rust update handles zero update scales and nonfinite vector entries
to preserve nalgebra's arithmetic when a BLAS provider skips zero
contributions.
The `f32` GER sweep showed mixed results above its crossover. Tracing
calls at the BLAS entry points confirmed GEMV in both orientations for
the 119 × 60 least-squares design and GEMV plus GER for 200-variable BFGS.

The full-solve timings include executor and solver construction and all
evaluations. The table gives baseline → dispatch medians of 30 samples.

| Complete `f64` solve | Baseline → dispatch | Iterations |
| --- | ---: | ---: |
| BFGS on 8-variable Rosenbrock | 11.9 → 12.1 µs | 62 |
| BFGS on 48-variable Rosenbrock | 386 → 332 µs | 238 → 236 |
| BFGS on 96-variable Rosenbrock | 2.51 → 2.21 ms | 448 |
| BFGS on 200-variable Rosenbrock | 20.8 → 17.9 ms | 895 → 901 |
| BFGS on 384-variable Rosenbrock | 166 → 124 ms | 1,710 → 1,714 |
| Gauss–Newton, 60 parameters | 22.7 → 21.2 µs | 1 |
| Gauss–Newton, 200 parameters | 400 → 383 µs | 1 |
| Levenberg–Marquardt, 60 parameters | 106 → 103 µs | 3 |
| Levenberg–Marquardt, 200 parameters | 2.87 → 2.81 ms | 5 |

Both BFGS builds reached the independently checked objective target of
`1e-10`. At 384 variables, the baseline and dispatch interquartile
ranges were 161–166 ms and 124.4–124.6 ms. Objective and gradient call
counts changed from 2,021 and 1,820 to 2,033 and 1,830. At 200 variables
they changed from 1,048 and 940 to 1,082 and 960. In the GER isolation
run, adding GER to a GEMV-only build reduced median BFGS time from
18.3 to 17.2 ms at 200 variables and from 137 to 101 ms at 384. The
384-variable timings varied across sweeps.

The least-squares solves converged within `1e-7` of the known parameters
with identical iteration and evaluation counts. Gauss–Newton used two
residual and two Jacobian calls, and Levenberg–Marquardt used four of each
at 60 parameters and six at 200. At two parameters both solvers used
the Rust products. Gauss–Newton moved from 325 to 352 ns and
Levenberg–Marquardt from 621 to 632 ns. At 20 parameters both timings
changed by less than 1%.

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

For the ndarray Cholesky comparison, use CPU 6 in `run` on the benchmark
machine. Build both revisions with the same features and copy the kernel
benchmark into the baseline checkout.

```bash
chol_features=nalgebra_v0_35,ndarray-blas,faer_v0_24,problems
git worktree add --detach "$out/cholesky-baseline" 3e98b71
git diff 3e98b71 -- crates/basin/benches/lm_backends.rs \
  | git -C "$out/cholesky-baseline" apply -
for bench in lm_backends solver_backends; do
  (cd "$out/cholesky-baseline" && build chol-rust bench "$bench" "$chol_features" -L "$OPENBLAS_LP64_LIB" -l openblas)
  build chol-lapack bench "$bench" "$chol_features" -L "$OPENBLAS_LP64_LIB" -l openblas
done
for mode in chol-rust chol-lapack; do
  run "$mode" lm_backends '^ndarray_solve_spd_' 0.15 0.35
  run "$mode" solver_backends '^(gn|lm)_denselsq_n(2|6|20|60|200)/ndarray$' 0.25 0.6
done
```

For the crossover sweep, lower the dispatch threshold from 32 to 1 in a
separate checkout of the LAPACK build.

For the nalgebra GEMV and GER comparison, use CPU 6 in `run` on the
benchmark machine and enable nalgebra LAPACK in both builds.

```bash
level2_base="$out/nalgebra-level2-baseline"
git worktree add --detach "$level2_base" 44813442
cp crates/basin/benches/nalgebra_blas.rs "$level2_base/crates/basin/benches/"
git diff 44813442 -- crates/basin/Cargo.toml | git -C "$level2_base" apply -
for bench in nalgebra_blas solver_backends; do
  level2_features=nalgebra_v0_35-lapack,problems
  if [[ $bench == solver_backends ]]; then
    level2_features+=,ndarray_v0_17,faer_v0_24
  fi
  (cd "$level2_base" && CARGO_TARGET_DIR="$out/level2-base-target" \
    build level2-rust bench "$bench" "$level2_features" -L "$OPENBLAS_LP64_LIB" -l openblas)
  build level2-blas bench "$bench" "$level2_features" -L "$OPENBLAS_LP64_LIB" -l openblas
done
run level2-rust nalgebra_blas '^(gemv|gemvt|ger)_' 0.06 0.14
for mode in level2-rust level2-blas; do
  run "$mode" nalgebra_blas '^bfgs_rosenbrock_' 0.18 0.5
  run "$mode" solver_backends '^(gn|lm)_denselsq_n(2|20|60|200)/nalgebra-lapack$' 0.18 0.5
done
```

For GER isolation, make a third build with the same features and
raise `BLAS_GER_MIN_ORDER` above the largest benchmark dimension.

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
