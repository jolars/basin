//! Complete dense TRF solves across backend configurations.

use std::convert::Infallible;
use std::hint::black_box;
use std::sync::Once;
use std::time::Duration;

use basin::{
    BoxBounds, ConstraintDescription, ConstraintSet, Constraints,
    DenseMatrixFromFn, Executor, Jacobian, MatrixIndex, OptimizationResult,
    PointState, Residual, TerminationCode, TrustRegionReflective, VectorIndex,
    VectorLen,
};
use criterion::{
    BatchSize, BenchmarkGroup, BenchmarkId, Criterion, criterion_group,
    criterion_main, measurement::WallTime,
};
use faer::Col;
use nalgebra::DVector;
use ndarray::Array1;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};

// At 192 columns the QR-compressed model can use the parallel Jacobi SVD.
const DIMS: [usize; 5] = [2, 8, 32, 64, 192];
const MAX_ITERS: u64 = 200;
const ACCURACY: f64 = 2e-8;

struct LinearData {
    design: Vec<f64>,
    values: Vec<f64>,
    target: Vec<f64>,
}

impl LinearData {
    fn new(n: usize) -> Self {
        let rows = 16 * n;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let scale = (rows as f64).sqrt().recip();
        let design: Vec<_> = (0..rows * n)
            .map(|_| {
                let entry: f64 = StandardNormal.sample(&mut rng);
                entry * scale
            })
            .collect();
        let target: Vec<_> = (0..n)
            .map(|i| 2.0 * i as f64 / (n - 1) as f64 - 1.0)
            .collect();
        let values = design
            .chunks_exact(n)
            .map(|row| row.iter().zip(&target).map(|(a, x)| a * x).sum())
            .collect();
        Self {
            design,
            values,
            target,
        }
    }

    fn residuals(&self, x: &impl VectorIndex) -> impl Iterator<Item = f64> {
        self.design
            .chunks_exact(self.target.len())
            .zip(&self.values)
            .map(|(row, &value)| {
                row.iter()
                    .enumerate()
                    .map(|(j, &a)| a * x.get_scalar(j))
                    .sum::<f64>()
                    - value
            })
    }
}

struct LinearFit<'a, V, M> {
    data: &'a LinearData,
    jacobian: M,
    lower: V,
    upper: V,
    make_vector: fn(Vec<f64>) -> V,
}

impl<V, M> Constraints for LinearFit<'_, V, M> {
    type Set = ConstraintSet<BoxBounds<V>>;

    fn constraints(
        &self,
    ) -> <Self::Set as ConstraintDescription>::Borrowed<'_> {
        ConstraintSet::new()
            .with_bounds(BoxBounds::new(Some(&self.lower), Some(&self.upper)))
    }
}

impl<V: VectorIndex, M> Residual for LinearFit<'_, V, M> {
    type Param = V;
    type Output = V;
    type Error = Infallible;

    fn residual(&self, x: &V) -> Result<V, Infallible> {
        Ok((self.make_vector)(self.data.residuals(x).collect()))
    }
}

impl<V: VectorIndex, M: Clone> Jacobian for LinearFit<'_, V, M> {
    type Jacobian = M;

    fn jacobian(&self, _: &V) -> Result<M, Infallible> {
        Ok(self.jacobian.clone())
    }
}

fn bench_backend<V>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    backend: &str,
    data: &LinearData,
    make_vector: fn(Vec<f64>) -> V,
    bound: f64,
) where
    V: Clone + VectorIndex + VectorLen + DenseMatrixFromFn,
    V::Matrix: Clone + MatrixIndex,
{
    let n = data.target.len();
    let fit = LinearFit {
        data,
        jacobian: V::dense_from_fn(data.values.len(), n, |i, j| {
            data.design[i * n + j]
        }),
        lower: make_vector(vec![-bound; n]),
        upper: make_vector(vec![bound; n]),
        make_vector,
    };
    let start = make_vector(vec![0.0; n]);
    let solve = |x| -> OptimizationResult<PointState<V>> {
        let solver = TrustRegionReflective::new()
            .with_absolute_scaled_gradient_tolerance(1e-8);
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        let solver = solver.with_parallel(true);
        Executor::from_start(&fit, solver, x)
            .max_iter(MAX_ITERS)
            .run()
            .unwrap()
    };

    let preflight = Once::new();
    group.bench_function(BenchmarkId::from_parameter(backend), |b| {
        preflight.call_once(|| {
            let result = solve(start.clone());
            let x = result.param();
            let parameter_error = data.target.iter().enumerate().fold(
                0.0_f64,
                |error, (i, &target)| {
                    let delta = (x.get_scalar(i) - target).abs();
                    assert!(delta.is_finite(), "non-finite parameter error");
                    assert!(x.get_scalar(i).abs() <= bound, "infeasible point");
                    error.max(delta)
                },
            );
            let residual_norm = data.residuals(x).map(|r| r * r).sum::<f64>().sqrt();
            let code = result.report.code();
            eprintln!(
                "TRF {}x{n} {backend} (bound {bound}): {code:?}, {} iterations, {} residual calls, {} Jacobian calls, parameter error {parameter_error:.2e}, residual norm {residual_norm:.2e}",
                data.values.len(),
                result.iter(),
                result.counts.residual_evals,
                result.counts.jacobian_evals,
            );
            assert_eq!(code, TerminationCode::SolverConverged);
            assert!(parameter_error <= ACCURACY && residual_norm <= ACCURACY);
        });
        b.iter_batched(
            || start.clone(),
            |x| black_box(solve(x)),
            BatchSize::SmallInput,
        );
    });
}

fn bench_trf(c: &mut Criterion) {
    let nalgebra = if cfg!(feature = "nalgebra_v0_35-lapack") {
        "nalgebra-lapack"
    } else {
        "nalgebra"
    };
    let ndarray = if cfg!(feature = "ndarray_v0_17-blas") {
        "ndarray-blas"
    } else {
        "ndarray"
    };
    for n in DIMS {
        let data = LinearData::new(n);
        for (case, bound) in [("denselsq", f64::INFINITY), ("boxlsq", 1.25)] {
            if bound.is_finite() && ![32, 192].contains(&n) {
                continue;
            }
            let mut group = c.benchmark_group(format!("trf_{case}_n{n}"));
            bench_backend(
                &mut group,
                "vec",
                &data,
                std::convert::identity,
                bound,
            );
            bench_backend(
                &mut group,
                nalgebra,
                &data,
                DVector::from_vec,
                bound,
            );
            bench_backend(&mut group, ndarray, &data, Array1::from_vec, bound);
            bench_backend(
                &mut group,
                "faer",
                &data,
                |values| Col::from_fn(values.len(), |i| values[i]),
                bound,
            );
            group.finish();
        }
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(30)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2));
    targets = bench_trf
}
criterion_main!(benches);
