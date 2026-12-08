//! Backend microbenchmarks for the Levenberg-Marquardt hot path.
//!
//! Matrix kernels use identical deterministic inputs across backends. QR
//! measurements separate preparation from undamped and regularized solves,
//! covering the tiny exponential-fit shape, a tall Jacobian, and a larger
//! parameter count. End-to-end solves also capture solver and callback work;
//! use the competitor harness's verification binaries to compare trajectories.
//!
//! Run with
//! `cargo bench --features nalgebra,ndarray,faer,problems --bench lm_backends`.

use std::{convert::Infallible, hint::black_box, sync::Once};

use basin::problems::{
    ExponentialFit, PowellSingular, exponential_fit_jacobian,
};
use basin::{
    DenseMatrix, Executor, FactorizePivotedQr, GramMatrix, Jacobian,
    LevenbergMarquardt, LinearSolveSpd, MatTransposeVec, MatVec, PointState,
    RegularizedQrSolve, Residual,
};
use criterion::{
    BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main,
};

use crate::backend_aliases::NALGEBRA_FACTORIZATION;
use crate::backend_aliases::faer::{Col, Mat};
use crate::backend_aliases::nalgebra::{DMatrix, DVector};
use crate::backend_aliases::ndarray::{Array1, Array2, ShapeBuilder, s};

/// SplitMix64-style deterministic pseudo-random values in `[-0.5, 0.5)`.
fn rng(i: u64) -> f64 {
    let mut x = i.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// Column-major `m × n` Jacobian data: entry `(i, j)` at flat index
/// `j * m + i`.
fn jac_data(m: usize, n: usize) -> Vec<f64> {
    (0..m * n).map(|k| rng(k as u64)).collect()
}

/// Length-`m` residual vector.
fn vec_data(m: usize, seed: u64) -> Vec<f64> {
    (0..m).map(|i| rng(seed.wrapping_add(i as u64))).collect()
}

/// Column-major symmetric, diagonally-dominant (hence SPD) `n × n`
/// matrix, mirroring a damped normal-equations matrix `JᵀJ + μ·D`.
fn spd_data(n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for j in 0..n {
        for i in j..n {
            let v = rng((i * n + j) as u64);
            a[i + j * n] = v;
            a[j + i * n] = v;
        }
        // Diagonal dominance ⇒ positive definite.
        a[j + j * n] += n as f64;
    }
    a
}

/// The three Jacobian shapes from eunoia's corpus (issue #9): `m`
/// residuals, `n = 5·n_sets` parameters, so the normal equations are
/// `n × n ≤ 30 × 30`.
const SHAPES: [(usize, usize); 3] = [(4, 10), (16, 20), (64, 30)];

fn bench_qr(c: &mut Criterion) {
    for preparation in [true, false] {
        let mut group = c.benchmark_group(if preparation {
            "lm_qr_prepare"
        } else {
            "lm_qr_solve"
        });
        for (m, n) in [(10, 2), (1000, 2), (64, 30)] {
            let data = jac_data(m, n);
            let rhs = vec_data(m, 1 << 20);
            macro_rules! backend {
                ($name:literal, $vector_type:ty, $matrix:expr, $vector:expr) => {{
                    let matrix = $matrix;
                    let rhs = $vector;
                    if preparation {
                        group.bench_function(
                            BenchmarkId::new($name, format!("{m}x{n}")),
                            |b| {
                                b.iter(|| {
                                    black_box(
                                        black_box(&matrix)
                                            .factorize_pivoted_qr(black_box(
                                                &rhs,
                                            ))
                                            .unwrap(),
                                    )
                                })
                            },
                        );
                    } else {
                        let factor = matrix.factorize_pivoted_qr(&rhs).unwrap();
                        let diagonal: $vector_type =
                            factor.column_norms_squared();
                        for mu in [0., 1e-3] {
                            group.bench_function(
                                BenchmarkId::new(
                                    $name,
                                    format!("{m}x{n}_mu{mu}"),
                                ),
                                |b| {
                                    b.iter(|| {
                                        black_box(
                                            factor
                                                .solve_regularized(
                                                    black_box(mu),
                                                    black_box(&diagonal),
                                                    None,
                                                )
                                                .unwrap(),
                                        )
                                    })
                                },
                            );
                        }
                    }
                }};
            }
            backend!(
                "vec",
                Vec<f64>,
                DenseMatrix::from_fn(m, n, |i, j| data[j * m + i]),
                rhs.clone()
            );
            backend!(
                "nalgebra",
                DVector<f64>,
                DMatrix::from_column_slice(m, n, &data),
                DVector::from_column_slice(&rhs)
            );
            backend!(
                "ndarray",
                Array1<f64>,
                Array2::from_shape_fn((m, n), |(i, j)| data[j * m + i]),
                Array1::from_vec(rhs.clone())
            );
            backend!(
                "faer",
                Col<f64>,
                Mat::from_fn(m, n, |i, j| data[j * m + i]),
                Col::from_fn(m, |i| rhs[i])
            );
        }
        group.finish();
    }
}

fn bench_gram(c: &mut Criterion) {
    let mut g = c.benchmark_group("lm_gram");
    for (m, n) in SHAPES {
        let label = format!("{m}x{n}");
        let data = jac_data(m, n);

        let jv = DenseMatrix::from_fn(m, n, |i, j| data[j * m + i]);
        g.bench_with_input(BenchmarkId::new("vec", &label), &jv, |b, j| {
            b.iter(|| black_box(j.gram()))
        });

        let jn = DMatrix::from_column_slice(m, n, &data);
        g.bench_with_input(
            BenchmarkId::new("nalgebra", &label),
            &jn,
            |b, j| b.iter(|| black_box(j.gram())),
        );

        let ja = Array2::from_shape_fn((m, n), |(i, j)| data[j * m + i]);
        g.bench_with_input(BenchmarkId::new("ndarray", &label), &ja, |b, j| {
            b.iter(|| black_box(j.gram()))
        });

        let jf = Mat::from_fn(m, n, |i, j| data[i + j * m]);
        g.bench_with_input(BenchmarkId::new("faer", &label), &jf, |b, j| {
            b.iter(|| black_box(j.gram()))
        });
    }
    g.finish();
}

#[cfg(all(feature = "nalgebra_v0_35-lapack", feature = "ndarray_v0_17-blas"))]
fn bench_syrk(c: &mut Criterion) {
    use basin::MatrixIndex;
    use syrk::Syrk;

    for (m, n) in [
        (3, 2),
        (39, 20),
        (64, 30),
        (119, 60),
        (399, 200),
        (1024, 256),
        (4096, 8),
    ] {
        let data = jac_data(m, n);
        let nalgebra = DMatrix::from_column_slice(m, n, &data);
        let ndarray = Array2::from_shape_fn((m, n), |(i, j)| data[j * m + i]);
        let mut group = c.benchmark_group(format!("syrk_gram_{m}x{n}"));
        let check = |matrix: &dyn MatrixIndex| {
            for i in 0..n {
                for j in 0..n {
                    let expected: f64 =
                        (0..m).map(|k| data[i * m + k] * data[j * m + k]).sum();
                    assert!(
                        (matrix.matrix_entry(i, j) - expected).abs() <= 1e-10
                    );
                }
            }
        };
        macro_rules! bench {
            ($name:literal, $matrix:expr) => {{
                let matrix = $matrix;
                let check_once = Once::new();
                group.bench_function($name, |b| {
                    check_once.call_once(|| check(&matrix.gram()));
                    b.iter(|| black_box(black_box(&matrix).gram()));
                });
            }};
        }
        bench!("nalgebra", nalgebra.clone());
        bench!("nalgebra-syrk", Syrk(nalgebra));
        bench!("ndarray", ndarray.clone());
        bench!("ndarray-syrk", Syrk(ndarray));
        group.finish();
    }
}

#[cfg(not(all(
    feature = "nalgebra_v0_35-lapack",
    feature = "ndarray_v0_17-blas"
)))]
fn bench_syrk(_: &mut Criterion) {}

fn bench_mat_transpose_vec(c: &mut Criterion) {
    let mut g = c.benchmark_group("lm_jt_r");
    for (m, n) in SHAPES {
        let label = format!("{m}x{n}");
        let data = jac_data(m, n);
        let rdata = vec_data(m, 1 << 20);

        let jv = DenseMatrix::from_fn(m, n, |i, j| data[j * m + i]);
        g.bench_with_input(
            BenchmarkId::new("vec", &label),
            &(jv, rdata.clone()),
            |b, (j, r)| b.iter(|| black_box(j.mat_transpose_vec(r))),
        );

        let jn = DMatrix::from_column_slice(m, n, &data);
        let rn = DVector::from_column_slice(&rdata);
        g.bench_with_input(
            BenchmarkId::new("nalgebra", &label),
            &(jn, rn),
            |b, (j, r)| b.iter(|| black_box(j.mat_transpose_vec(r))),
        );

        let ja = Array2::from_shape_fn((m, n), |(i, j)| data[j * m + i]);
        let ra = Array1::from_vec(rdata.clone());
        g.bench_with_input(
            BenchmarkId::new("ndarray", &label),
            &(ja, ra),
            |b, (j, r)| b.iter(|| black_box(j.mat_transpose_vec(r))),
        );

        let jf = Mat::from_fn(m, n, |i, j| data[i + j * m]);
        let rf = Col::from_fn(m, |i| rdata[i]);
        g.bench_with_input(
            BenchmarkId::new("faer", &label),
            &(jf, rf),
            |b, (j, r)| b.iter(|| black_box(j.mat_transpose_vec(r))),
        );
    }
    g.finish();
}

fn bench_ndarray_products(c: &mut Criterion) {
    let mut group = c.benchmark_group("ndarray_products");
    // Cover both sides of Basin's native-product thresholds, ndarray's GEMM
    // cutoff, and the layouts that can and cannot use BLAS.
    for (m, n, layout) in [
        (256, 4, "row"),
        (7, 7, "row"),
        (8, 7, "row"),
        (8, 15, "row"),
        (8, 16, "row"),
        (64, 30, "row"),
        (64, 30, "column"),
        (64, 30, "strided"),
        (399, 200, "row"),
        (1024, 256, "row"),
    ] {
        let label = format!("{m}x{n}-{layout}");
        let entry = |i, j| rng((j * m + i) as u64);
        let a = match layout {
            "row" => Array2::from_shape_fn((m, n), |(i, j)| entry(i, j)),
            "column" => Array2::from_shape_fn((m, n).f(), |(i, j)| entry(i, j)),
            _ => Array2::from_shape_fn((m, 2 * n), |(i, j)| entry(i, j / 2))
                .slice_move(s![.., ..;2]),
        };
        let x = Array1::from_vec(vec_data(n, 1 << 20));
        let r = Array1::from_vec(vec_data(m, 1 << 21));

        let preflight = Once::new();
        group.bench_function(BenchmarkId::new("gram", &label), |b| {
            preflight.call_once(|| {
                for ((i, j), &actual) in a.gram().indexed_iter() {
                    let expected: f64 =
                        (0..m).map(|k| entry(k, i) * entry(k, j)).sum();
                    assert!((actual - expected).abs() <= 1e-10);
                }
            });
            b.iter(|| black_box(black_box(&a).gram()));
        });
        let preflight = Once::new();
        group.bench_function(BenchmarkId::new("matvec", &label), |b| {
            preflight.call_once(|| {
                for (i, &actual) in a.matvec(&x).iter().enumerate() {
                    let expected: f64 =
                        (0..n).map(|j| entry(i, j) * x[j]).sum();
                    assert!((actual - expected).abs() <= 1e-10);
                }
            });
            b.iter(|| black_box(black_box(&a).matvec(black_box(&x))));
        });
        let preflight = Once::new();
        group.bench_function(
            BenchmarkId::new("transpose_matvec", &label),
            |b| {
                preflight.call_once(|| {
                    for (j, &actual) in
                        a.mat_transpose_vec(&r).iter().enumerate()
                    {
                        let expected: f64 =
                            (0..m).map(|i| entry(i, j) * r[i]).sum();
                        assert!((actual - expected).abs() <= 1e-10);
                    }
                });
                b.iter(|| {
                    black_box(black_box(&a).mat_transpose_vec(black_box(&r)))
                });
            },
        );
    }
    group.finish();
}

fn bench_solve_spd(c: &mut Criterion) {
    let mut g = c.benchmark_group("lm_solve_spd");
    for (_, n) in SHAPES {
        let label = format!("{n}x{n}");
        let adata = spd_data(n);
        let bdata = vec_data(n, 1 << 21);

        let av = DenseMatrix::from_fn(n, n, |i, j| adata[j * n + i]);
        g.bench_with_input(
            BenchmarkId::new("vec", &label),
            &(av, bdata.clone()),
            |b, (a, rhs)| b.iter(|| black_box(a.solve_spd(rhs).unwrap())),
        );

        let an = DMatrix::from_column_slice(n, n, &adata);
        let bn = DVector::from_column_slice(&bdata);
        g.bench_with_input(
            BenchmarkId::new(NALGEBRA_FACTORIZATION, &label),
            &(an, bn),
            |b, (a, rhs)| b.iter(|| black_box(a.solve_spd(rhs).unwrap())),
        );

        let aa = Array2::from_shape_fn((n, n), |(i, j)| adata[j * n + i]);
        let ba = Array1::from_vec(bdata.clone());
        g.bench_with_input(
            BenchmarkId::new("ndarray", &label),
            &(aa, ba),
            |b, (a, rhs)| b.iter(|| black_box(a.solve_spd(rhs).unwrap())),
        );

        let af = Mat::from_fn(n, n, |i, j| adata[i + j * n]);
        let bf = Col::from_fn(n, |i| bdata[i]);
        g.bench_with_input(
            BenchmarkId::new("faer", &label),
            &(af, bf),
            |b, (a, rhs)| b.iter(|| black_box(a.solve_spd(rhs).unwrap())),
        );
    }
    g.finish();
}

#[cfg(feature = "ndarray_v0_17-blas")]
fn bench_ndarray_solve_spd_precision<F: basin::Scalar>(
    c: &mut Criterion,
    precision: &str,
) {
    let mut group = c.benchmark_group(format!("ndarray_solve_spd_{precision}"));
    for n in [2, 8, 12, 16, 20, 24, 32, 48, 60, 128, 200, 256] {
        let data = spd_data(n);
        let expected = vec_data(n, 1 << 21);
        let rhs = Array1::from_shape_fn(n, |i| {
            let value: f64 =
                (0..n).map(|j| data[i * n + j] * expected[j]).sum();
            F::from_f64(value).unwrap()
        });
        let entry = |i, j| F::from_f64(data[i * n + j]).unwrap();
        let row = Array2::from_shape_fn((n, n), |(i, j)| entry(i, j));
        let column = Array2::from_shape_fn((n, n).f(), |(i, j)| entry(i, j));
        let strided = Array2::from_shape_fn((n, 2 * n), |(i, j)| {
            if j % 2 == 0 {
                entry(i, j / 2)
            } else {
                F::nan()
            }
        })
        .slice_move(s![.., ..;2]);

        for (layout, matrix) in
            [("row", row), ("column", column), ("strided", strided)]
        {
            let preflight = Once::new();
            group.bench_function(BenchmarkId::new(layout, n), |b| {
                preflight.call_once(|| {
                    let solution = matrix.solve_spd(&rhs).unwrap();
                    let tolerance = 64.0 * F::epsilon().to_f64().unwrap();
                    for (&actual, &expected) in solution.iter().zip(&expected) {
                        assert!(
                            (actual.to_f64().unwrap() - expected).abs()
                                <= tolerance
                        );
                    }
                });
                b.iter(|| {
                    black_box(
                        black_box(&matrix).solve_spd(black_box(&rhs)).unwrap(),
                    )
                });
            });
        }
    }
    group.finish();
}

#[cfg(feature = "ndarray_v0_17-blas")]
fn bench_ndarray_solve_spd(c: &mut Criterion) {
    bench_ndarray_solve_spd_precision::<f32>(c, "f32");
    bench_ndarray_solve_spd_precision::<f64>(c, "f64");
}

#[cfg(not(feature = "ndarray_v0_17-blas"))]
fn bench_ndarray_solve_spd(_: &mut Criterion) {}

// Reuse the corpus's analytic Jacobian for the Vec fixture.
struct VecExponentialFit(ExponentialFit);

impl Residual for VecExponentialFit {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Error = Infallible;

    fn residual(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        self.0.residual(x)
    }
}

impl Jacobian for VecExponentialFit {
    type Jacobian = DenseMatrix;

    fn jacobian(&self, x: &Vec<f64>) -> Result<DenseMatrix, Infallible> {
        let rows = self.0.t.len();
        let mut data = vec![0.0; rows * 2];
        exponential_fit_jacobian(x, &self.0.t, &mut data);
        Ok(DenseMatrix::from_row_slice(rows, 2, &data))
    }
}

fn bench_full_solve(c: &mut Criterion) {
    let mut g = c.benchmark_group("lm_full_solve");

    macro_rules! backend {
        ($name:expr, $vector:ty, $from_vec:expr, $exp_fit:expr) => {
            // Poorly scaled exponential fit.
            g.bench_function(BenchmarkId::new($name, "exp_fit"), |b| {
                b.iter_batched(
                    || {
                        (
                            $exp_fit(ExponentialFit::<$vector>::sampled(
                                1.0e5, -1.0, 10, 0.4,
                            )),
                            $from_vec(vec![5.0e4, -0.3]),
                        )
                    },
                    |(p, x0)| {
                        Executor::new(
                            p,
                            LevenbergMarquardt::new(),
                            PointState::new(x0),
                        )
                        .max_iter(200)
                        .run()
                        .expect("exponential fit solve")
                    },
                    BatchSize::SmallInput,
                )
            });

            // Rank-deficient at the optimum, exercises damping.
            g.bench_function(BenchmarkId::new($name, "powell"), |b| {
                b.iter_batched(
                    || {
                        (
                            PowellSingular::<$vector>::new(),
                            $from_vec(vec![3.0, -1.0, 0.0, 1.0]),
                        )
                    },
                    |(p, x0)| {
                        Executor::new(
                            p,
                            LevenbergMarquardt::new(),
                            PointState::new(x0),
                        )
                        .max_iter(200)
                        .run()
                        .expect("Powell solve")
                    },
                    BatchSize::SmallInput,
                )
            });
        };
    }
    backend!("vec", Vec<f64>, std::convert::identity, VecExponentialFit);
    backend!(
        NALGEBRA_FACTORIZATION,
        DVector<f64>,
        DVector::from_vec,
        std::convert::identity
    );
    backend!(
        "ndarray",
        Array1<f64>,
        Array1::from_vec,
        std::convert::identity
    );
    backend!(
        "faer",
        Col<f64>,
        |values: Vec<f64>| Col::from_fn(values.len(), |i| values[i]),
        std::convert::identity
    );

    g.finish();
}

criterion_group!(
    benches,
    bench_gram,
    bench_syrk,
    bench_mat_transpose_vec,
    bench_ndarray_products,
    bench_solve_spd,
    bench_ndarray_solve_spd,
    bench_qr,
    bench_full_solve
);
criterion_main!(benches);

#[path = "support/backend_aliases.rs"]
mod backend_aliases;

#[cfg(all(feature = "nalgebra_v0_35-lapack", feature = "ndarray_v0_17-blas"))]
#[path = "support/syrk.rs"]
mod syrk;
