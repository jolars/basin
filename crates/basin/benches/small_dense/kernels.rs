use std::{array::from_fn, hint::black_box};

use basin::{FactorizePivotedQr, RegularizedQrSolve, SymmetricEigen};
use nalgebra::{Const, DMatrix, SMatrix, SVector};

use super::Run;

fn qr<const R: usize, const N: usize>(run: &Run) {
    let a: [[f64; N]; R] = from_fn(|i| {
        from_fn(|j| {
            if i == j {
                2.0
            } else {
                ((3 * i + 5 * j) % 11) as f64 / 20.0
            }
        })
    });
    let x: [f64; N] = from_fn(|i| (i + 1) as f64 / N as f64);
    let b: [f64; R] = from_fn(|i| a[i].iter().zip(x).map(|(a, x)| a * x).sum());
    let na = SMatrix::<f64, R, N>::from_fn(|i, j| a[i][j]);
    let nb = SVector::from(b);
    let mut array_qr = a.factorize_pivoted_qr(&b).unwrap();
    let mut nalgebra_qr = na.factorize_pivoted_qr(&nb).unwrap();
    let diagonal = [1.0; N];
    let nd = SVector::from(diagonal);
    let dampings = [0.0625, 0.25, 1.0, 4.0];
    for mu in std::iter::once(0.0).chain(dampings) {
        let solution = array_qr.solve_regularized(mu, &diagonal, None).unwrap();
        let other = nalgebra_qr.solve_regularized(mu, &nd, None).unwrap();
        assert_eq!(&solution, other.as_slice());
        let residual: [f64; R] = from_fn(|i| {
            a[i].iter().zip(solution).map(|(a, x)| a * x).sum::<f64>() - b[i]
        });
        for (j, &value) in solution.iter().enumerate() {
            let stationarity =
                (0..R).map(|i| a[i][j] * residual[i]).sum::<f64>() + mu * value;
            assert!(stationarity.abs() < 1e-10);
        }
    }

    run.kernel(&format!("qr/{R}x{N}/array/factor"), || {
        black_box(black_box(&a).factorize_pivoted_qr(black_box(&b)).unwrap());
    });
    run.kernel(&format!("qr/{R}x{N}/nalgebra/factor"), || {
        black_box(black_box(&na).factorize_pivoted_qr(black_box(&nb)).unwrap());
    });
    assert_eq!(
        &array_qr.column_norms_squared(),
        nalgebra_qr.column_norms_squared().as_slice()
    );
    run.kernel(&format!("qr/{R}x{N}/array/norms"), || {
        black_box(black_box(&array_qr).column_norms_squared());
    });
    run.kernel(&format!("qr/{R}x{N}/nalgebra/norms"), || {
        black_box(black_box(&nalgebra_qr).column_norms_squared());
    });
    for (phase, mu) in [("undamped", 0.0), ("damped", 0.25)] {
        run.kernel(&format!("qr/{R}x{N}/array/{phase}"), || {
            black_box(
                black_box(&array_qr)
                    .solve_regularized(
                        black_box(mu),
                        black_box(&diagonal),
                        None,
                    )
                    .unwrap(),
            );
        });
        run.kernel(&format!("qr/{R}x{N}/nalgebra/{phase}"), || {
            black_box(
                black_box(&nalgebra_qr)
                    .solve_regularized(black_box(mu), black_box(&nd), None)
                    .unwrap(),
            );
        });
    }

    // Prime the reusable buffers outside the timed batches and verify that
    // changing damping does not change the result relative to a fresh solve.
    for mu in dampings {
        let expected = array_qr.solve_regularized(mu, &diagonal, None).unwrap();
        assert_eq!(
            array_qr
                .solve_regularized_reusing(mu, &diagonal, None)
                .unwrap(),
            expected,
        );
        assert_eq!(
            nalgebra_qr
                .solve_regularized_reusing(mu, &nd, None)
                .unwrap()
                .as_slice(),
            &expected,
        );
    }
    run.kernel(&format!("qr/{R}x{N}/array/retries"), || {
        for mu in black_box(dampings) {
            black_box(
                array_qr
                    .solve_regularized_reusing(mu, &diagonal, None)
                    .unwrap(),
            );
        }
    });
    run.kernel(&format!("qr/{R}x{N}/nalgebra/retries"), || {
        for mu in black_box(dampings) {
            black_box(
                nalgebra_qr
                    .solve_regularized_reusing(mu, &nd, None)
                    .unwrap(),
            );
        }
    });
}

pub(super) fn cosine_basis<const N: usize>() -> [[f64; N]; N] {
    from_fn(|i| {
        let scale = (if i == 0 { 1.0 } else { 2.0 } / N as f64).sqrt();
        from_fn(|j| {
            scale
                * (std::f64::consts::PI * i as f64 * (j as f64 + 0.5)
                    / N as f64)
                    .cos()
        })
    })
}

// Rotate a known positive spectrum by a discrete cosine basis. Every
// implementation receives the same entries, independent of CMA-ES trajectory.
fn covariance<const N: usize>(decades: f64) -> [[f64; N]; N] {
    let basis = cosine_basis::<N>();
    let spectrum: [f64; N] =
        from_fn(|i| 10_f64.powf(-decades * i as f64 / (N - 1) as f64));
    from_fn(|i| {
        from_fn(|j| {
            let (i, j) = (i.min(j), i.max(j));
            (0..N)
                .map(|k| spectrum[k] * basis[k][i] * basis[k][j])
                .sum()
        })
    })
}

fn check_eigen(a: &DMatrix<f64>, basis: DMatrix<f64>, eigenvalues: &[f64]) {
    assert!(
        eigenvalues
            .iter()
            .all(|&value| value.is_finite() && value > 0.0)
    );
    let identity = DMatrix::identity(a.nrows(), a.ncols());
    assert!((basis.transpose() * &basis - identity).norm() < 1e-10);
    let reconstructed = &basis
        * DMatrix::from_diagonal(&eigenvalues.into())
        * basis.transpose();
    assert!((reconstructed - a).norm() / a.norm() < 1e-8);
}

fn eigen<const N: usize>(
    run: &Run,
    native_fixed: impl Fn(
        SMatrix<f64, N, N>,
    ) -> nalgebra::SymmetricEigen<f64, Const<N>>,
) {
    for (shape, decades) in [("moderate", 1.0), ("ill", 6.0)] {
        let array = covariance::<N>(decades);
        let fixed = SMatrix::<f64, N, N>::from_fn(|i, j| array[i][j]);
        let dynamic = DMatrix::from_fn(N, N, |i, j| array[i][j]);
        let (basis, values) = array.try_eigh().unwrap();
        check_eigen(
            &dynamic,
            DMatrix::from_fn(N, N, |i, j| basis[i][j]),
            &values,
        );
        let (basis, values) = fixed.try_eigh().unwrap();
        check_eigen(
            &dynamic,
            DMatrix::from_column_slice(N, N, basis.as_slice()),
            values.as_slice(),
        );
        let (basis, values) = dynamic.try_eigh().unwrap();
        check_eigen(&dynamic, basis, values.as_slice());
        let eig = native_fixed(fixed);
        check_eigen(
            &dynamic,
            DMatrix::from_column_slice(N, N, eig.eigenvectors.as_slice()),
            eig.eigenvalues.as_slice(),
        );
        run.kernel(&format!("eigen/{N}/{shape}/nalgebra_native_fixed"), || {
            black_box(native_fixed(black_box(fixed)));
        });
        run.kernel(&format!("eigen/{N}/{shape}/array"), || {
            black_box(black_box(&array).try_eigh().unwrap());
        });
        run.kernel(&format!("eigen/{N}/{shape}/nalgebra_fixed"), || {
            black_box(black_box(&fixed).try_eigh().unwrap());
        });
        run.kernel(&format!("eigen/{N}/{shape}/nalgebra_dynamic"), || {
            black_box(black_box(&dynamic).try_eigh().unwrap());
        });
    }
}

pub(super) fn run(run: &Run) {
    qr::<5, 2>(run);
    qr::<16, 8>(run);
    macro_rules! compare_eigen {
        ($n:literal) => {
            eigen::<$n>(run, |a| {
                nalgebra::SymmetricEigen::try_new(a, 1e-10, (30 * $n).max(64))
                    .unwrap()
            });
        };
    }
    compare_eigen!(2);
    compare_eigen!(8);
    compare_eigen!(16);
}
