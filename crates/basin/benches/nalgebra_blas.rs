//! Compare nalgebra's Rust kernels with the linked LP64 BLAS provider.
//! See `blas_lapack.md` for the build and timing commands.

use std::hint::black_box;
use std::sync::Once;

use basin::problems::{Rosenbrock, rosenbrock};
use basin::{Bfgs, Executor, FirstOrderState, TerminationCode};
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use nalgebra::{DMatrix, DVector};

const SQUARE_SIZES: [usize; 10] = [8, 16, 24, 32, 48, 64, 96, 128, 200, 384];
const RECTANGULAR_SHAPES: [(usize, usize); 8] = [
    (16, 128),
    (39, 20),
    (119, 60),
    (128, 16),
    (399, 200),
    (1024, 256),
    (8, 2048),
    (2048, 8),
];

macro_rules! kernel_sweep {
    ($name:ident, $float:ty, $gemv:path, $ger:path) => {
        fn $name(c: &mut Criterion) {
            for (rows, cols) in SQUARE_SIZES
                .into_iter()
                .map(|n| (n, n))
                .chain(RECTANGULAR_SHAPES)
            {
                let a = DMatrix::from_fn(rows, cols, |i, j| {
                    ((3 * i + 7 * j) % 17) as $float / 8.0 - 1.0
                });
                let x =
                    DVector::from_fn(cols, |i, _| (i % 7 + 1) as $float / 4.0);
                let u =
                    DVector::from_fn(rows, |i, _| (i % 11 + 1) as $float / 8.0);
                let m = i32::try_from(rows).unwrap();
                let n = i32::try_from(cols).unwrap();

                let gemv =
                    |trans, x: &DVector<$float>, out: &mut DVector<$float>| {
                        // SAFETY: All buffers are packed and sized for the
                        // corresponding product, with nonzero LP64 dimensions.
                        unsafe {
                            $gemv(
                                trans,
                                m,
                                n,
                                1.0,
                                a.as_slice(),
                                m,
                                x.as_slice(),
                                1,
                                0.0,
                                out.as_mut_slice(),
                                1,
                            );
                        }
                    };
                let transpose_rust =
                    |out: &mut DVector<$float>| a.tr_mul_to(&u, out);
                let transpose_blas =
                    |out: &mut DVector<$float>| gemv(b'T', &u, out);

                let mut out = DVector::zeros(rows);
                gemv(b'N', &x, &mut out);
                for i in 0..rows {
                    let expected: $float =
                        (0..cols).map(|j| a[(i, j)] * x[j]).sum();
                    assert_eq!(out[i], expected);
                }
                assert_eq!(&a * &x, out);
                let mut transposed = DVector::zeros(cols);
                transpose_blas(&mut transposed);
                for j in 0..cols {
                    let expected: $float =
                        (0..rows).map(|i| a[(i, j)] * u[i]).sum();
                    assert_eq!(transposed[j], expected);
                }
                let mut rust_transposed = DVector::zeros(cols);
                transpose_rust(&mut rust_transposed);
                assert_eq!(transposed, rust_transposed);

                let precision = stringify!($float);
                let mut group = c
                    .benchmark_group(format!("gemv_{precision}_{rows}x{cols}"));
                group.bench_function("rust", |b| {
                    b.iter(|| black_box(&a) * black_box(&x));
                });
                group.bench_function("blas", |b| {
                    b.iter(|| {
                        let mut out = DVector::zeros(rows);
                        gemv(b'N', black_box(&x), &mut out);
                        black_box(out)
                    });
                });
                group.finish();

                let mut group = c.benchmark_group(format!(
                    "gemvt_{precision}_{rows}x{cols}"
                ));
                group.bench_function("rust", |b| {
                    b.iter(|| transpose_rust(black_box(&mut transposed)));
                });
                group.bench_function("blas", |b| {
                    b.iter(|| transpose_blas(black_box(&mut transposed)));
                });
                group.finish();

                if rows != cols {
                    continue;
                }
                let ger_rust = |out: &mut DMatrix<$float>, alpha| {
                    out.ger(alpha, &u, &x, 1.0)
                };
                let ger_blas = |out: &mut DMatrix<$float>, alpha| {
                    // SAFETY: The column-major output has m * n entries
                    // and the independent inputs have lengths m and n.
                    unsafe {
                        $ger(
                            m,
                            n,
                            alpha,
                            u.as_slice(),
                            1,
                            x.as_slice(),
                            1,
                            out.as_mut_slice(),
                            m,
                        );
                    }
                };
                let mut updated = a.clone();
                ger_blas(&mut updated, 0.5);
                for j in 0..cols {
                    for i in 0..rows {
                        assert_eq!(
                            updated[(i, j)],
                            a[(i, j)] + 0.5 * u[i] * x[j]
                        );
                    }
                }
                let mut rust = a.clone();
                ger_rust(&mut rust, 0.5);
                assert_eq!(updated, rust);

                let mut group =
                    c.benchmark_group(format!("ger_{precision}_{rows}x{cols}"));
                for (name, update) in [
                    (
                        "rust",
                        &ger_rust as &dyn Fn(&mut DMatrix<$float>, $float),
                    ),
                    ("blas", &ger_blas),
                ] {
                    let mut out = a.clone();
                    let mut alpha = 0.5;
                    // Alternate the sign to keep the matrix values bounded.
                    group.bench_function(name, |b| {
                        b.iter(|| {
                            update(black_box(&mut out), black_box(alpha));
                            alpha = -alpha;
                        });
                    });
                }
                group.finish();
            }
        }
    };
}

kernel_sweep!(kernels_f32, f32, blas::sgemv, blas::sger);
kernel_sweep!(kernels_f64, f64, blas::dgemv, blas::dger);

fn bench_bfgs(c: &mut Criterion) {
    const TARGET: f64 = 1e-10;
    for n in [8, 24, 48, 96, 200, 384] {
        let start =
            DVector::from_fn(n, |i, _| if i % 2 == 0 { -1.2 } else { 1.0 });
        let solve = |start| {
            Executor::new(
                Rosenbrock::<DVector<f64>>::new(),
                Bfgs::new(),
                FirstOrderState::new(start),
            )
            .max_iter(2_000)
            .target_objective(TARGET)
            .run()
            .expect("BFGS solve")
        };
        let preflight = Once::new();
        c.bench_function(&format!("bfgs_rosenbrock_n{n}"), |b| {
            preflight.call_once(|| {
                let result = solve(start.clone());
                let cost = rosenbrock(result.param().as_slice());
                let code = result.report.code();
                eprintln!(
                    "BFGS n={n}: {code:?}, {} iterations, {} objective calls, {} gradient calls, objective {cost:.3e}",
                    result.iter(),
                    result.counts.cost_evals,
                    result.counts.gradient_evals,
                );
                assert_eq!(code, TerminationCode::TargetCost);
                assert!(cost <= TARGET);
            });
            b.iter_batched(|| start.clone(), |x| black_box(solve(x)), BatchSize::SmallInput);
        });
    }
}
criterion_group!(benches, kernels_f32, kernels_f64, bench_bfgs);
criterion_main!(benches);
