//! Backend axis (axis 1 of the bench plan): fix the solver + problem, vary
//! only the linear-algebra backend, isolating the cost of the LA layer.
//!
//! Each `{solver}_{problem}_n{N}` group compares complete solves with the same
//! start and iteration cap. The dense cases cover Vec, nalgebra, ndarray,
//! and faer. LM and Gauss–Newton also run on the same linear least-squares
//! problem with nalgebra and faer sparse matrices.
//!
//! Run with
//! `cargo bench --features nalgebra,ndarray,faer,problems --bench solver_backends`.
//! See `benchmarking.md` for the LAPACK benchmarks.

use std::convert::Infallible;
use std::hint::black_box;
use std::sync::Once;
use std::time::Duration;

use basin::problems::{
    Ackley, Levy, Rastrigin, Rosenbrock, SparseLeastSquares, Sphere,
    StyblinskiTang,
};
use basin::{
    Bfgs, CmaEs, DenseBackend, DenseMatrixFromFn, Executor, FirstOrderState,
    GaussNewton, GradientDescent, Jacobian, Lbfgs, LevenbergMarquardt, MatVec,
    MoreThuente, NelderMead, OptimizationResult, PointState,
    PopulationProgress, Residual, ScaledAdd, SelectedFirstOrderState,
    SimplexProgress, Slsqp, Solver, TerminationCode, VectorIndex, VectorLen,
};
use criterion::{
    BatchSize, BenchmarkGroup, BenchmarkId, Criterion, criterion_group,
    criterion_main, measurement::WallTime,
};

use crate::backend_aliases::NALGEBRA_FACTORIZATION;
use crate::backend_aliases::faer::Col;
use crate::backend_aliases::faer::sparse::{SparseColMat, Triplet};
use crate::backend_aliases::nalgebra::{DMatrix, DVector};
use crate::backend_aliases::nalgebra_sparse::{CooMatrix, CscMatrix};
use crate::backend_aliases::ndarray::Array1;

/// Iteration cap for every run. Solvers can stop earlier by their own criteria.
const MAX_ITERS: u64 = 200;

/// Problem sizes. Larger `n` surfaces the backends' vectorization differences;
/// `n = 2` is the classic small case. Log-spaced so the per-`n` curves render
/// cleanly on the log–log chart.
const DIMS: [usize; 5] = [2, 6, 20, 60, 200];

/// CMA-ES sizes. Kept small: each generation does λ cost-evals plus an O(n³)
/// eigendecomposition, so high `n` is dominated by the eigensolve.
const CMA_DIMS: [usize; 5] = [2, 4, 8, 16, 32];

/// Classic Rosenbrock start, extended to `n` dims by repeating `(−1.2, 1.0)`
/// (matches `competitor-bench`'s `gd_nm.rs`).
fn rosenbrock_start(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| if i % 2 == 0 { -1.2 } else { 1.0 })
        .collect()
}

/// Time a full solve on `$prob` with an iteration cap of `MAX_ITERS`
/// (the backend-specific problem type), building the start state from
/// `$setup` and wrapping it in `$state`. `$solver` is reconstructed each
/// iteration (cheap, and identical across backends).
macro_rules! contestant {
    ($g:expr, $label:expr, $setup:expr, $prob:ty, $solver:expr, $state:expr $(,)?) => {
        $g.bench_function(BenchmarkId::from_parameter($label), |b| {
            b.iter_batched(
                $setup,
                |x0| {
                    black_box(
                        Executor::new(<$prob>::default(), $solver, $state(x0))
                            .max_iter(MAX_ITERS)
                            .run()
                            .expect("benchmark solve"),
                    )
                },
                BatchSize::SmallInput,
            )
        });
    };
}

/// Run `contestant!` on all four backends for problem `$Prob<V>`, using the
/// per-backend start-vector constructors.
macro_rules! backends_all4 {
    ($g:expr, $Prob:ident, $start:expr, $nalgebra:expr, $solver:expr, $state:expr $(,)?) => {{
        let start = $start;
        contestant!(
            $g,
            "vec",
            || start.clone(),
            $Prob<Vec<f64>>,
            $solver,
            $state
        );
        contestant!(
            $g,
            $nalgebra,
            || DVector::from_vec(start.clone()),
            $Prob<DVector<f64>>,
            $solver,
            $state,
        );
        contestant!(
            $g,
            "ndarray",
            || Array1::from_vec(start.clone()),
            $Prob<Array1<f64>>,
            $solver,
            $state,
        );
        contestant!(
            $g,
            "faer",
            || Col::<f64>::from_fn(start.len(), |i| start[i]),
            $Prob<Col<f64>>,
            $solver,
            $state,
        );
    }};
}

type SlsqpRosenbrock<V> = unconstrained::Unconstrained<Rosenbrock<V>>;

fn bench_slsqp(c: &mut Criterion) {
    // Dense SQP subproblems have cubic cost, so use the smaller size grid.
    for n in CMA_DIMS {
        let mut g = c.benchmark_group(format!("slsqp_rosenbrock_n{n}"));
        backends_all4!(
            g,
            SlsqpRosenbrock,
            rosenbrock_start(n),
            "nalgebra",
            Slsqp::new().with_absolute_accuracy_tolerance(1e-10),
            SelectedFirstOrderState::new,
        );
        g.finish();
    }
}

/// Scalable sparse least-squares design for `n` parameters: an `n×n` identity
/// block stacked on `n−1` adjacent-pair coupling rows (`m = 2n−1` residuals,
/// `3n−2` nonzeros). With `b = A·x*` for `x*ᵢ = i+1` the minimum is at `x*`
/// with zero residual, and the identity block keeps `A` full column rank so
/// `JᵀJ` is SPD, so Gauss-Newton and LM both converge.
fn sparse_pattern(n: usize) -> (Vec<(usize, usize, f64)>, Vec<f64>) {
    let xstar: Vec<f64> = (0..n).map(|i| (i + 1) as f64).collect();
    let mut entries = Vec::with_capacity(3 * n - 2);
    let mut b = vec![0.0; 2 * n - 1];
    for i in 0..n {
        entries.push((i, i, 1.0));
        b[i] = xstar[i];
    }
    for i in 0..n - 1 {
        entries.push((n + i, i, 1.0));
        entries.push((n + i, i + 1, 1.0));
        b[n + i] = xstar[i] + xstar[i + 1];
    }
    (entries, b)
}

type NalgebraSparseLsq = SparseLeastSquares<CscMatrix<f64>, DVector<f64>>;
type FaerSparseLsq = SparseLeastSquares<SparseColMat<usize, f64>, Col<f64>>;

/// nalgebra-sparse fixture + zero start.
fn sparse_lsq_nalgebra(n: usize) -> (NalgebraSparseLsq, DVector<f64>) {
    let (entries, b) = sparse_pattern(n);
    let mut coo = CooMatrix::<f64>::new(2 * n - 1, n);
    for (i, j, v) in entries {
        coo.push(i, j, v);
    }
    let problem =
        SparseLeastSquares::new(CscMatrix::from(&coo), DVector::from_vec(b));
    (problem, DVector::zeros(n))
}

/// faer-sparse fixture + zero start (same pattern as the nalgebra one).
fn sparse_lsq_faer(n: usize) -> (FaerSparseLsq, Col<f64>) {
    let (entries, b) = sparse_pattern(n);
    let triplets: Vec<Triplet<usize, usize, f64>> = entries
        .into_iter()
        .map(|(i, j, v)| Triplet::new(i, j, v))
        .collect();
    let a = SparseColMat::try_new_from_triplets(2 * n - 1, n, &triplets)
        .expect("sparse least-squares triplets valid");
    let problem = SparseLeastSquares::new(a, Col::from_fn(b.len(), |i| b[i]));
    (problem, Col::zeros(n))
}

struct DenseLeastSquares<V, M> {
    a: M,
    b: V,
}

impl<V: ScaledAdd, M: MatVec<V>> Residual for DenseLeastSquares<V, M> {
    type Param = V;
    type Output = V;
    type Error = Infallible;

    fn residual(&self, x: &V) -> Result<V, Infallible> {
        let mut r = self.a.matvec(x);
        r.scaled_add(-1.0, &self.b);
        Ok(r)
    }
}

impl<V: ScaledAdd, M: MatVec<V> + Clone> Jacobian for DenseLeastSquares<V, M> {
    type Jacobian = M;

    fn jacobian(&self, _: &V) -> Result<M, Infallible> {
        Ok(self.a.clone())
    }
}

fn dense_lsq<V: DenseMatrixFromFn>(
    n: usize,
    make_vector: impl Fn(Vec<f64>) -> V,
) -> (DenseLeastSquares<V, V::Matrix>, V) {
    let (entries, b) = sparse_pattern(n);
    let rows = b.len();
    let mut design = vec![0.0; rows * n];
    for (i, j, value) in entries {
        design[i * n + j] = value;
    }
    let a = V::dense_from_fn(rows, n, |i, j| design[i * n + j]);
    (
        DenseLeastSquares {
            a,
            b: make_vector(b),
        },
        make_vector(vec![0.0; n]),
    )
}

/// Gradient descent (More-Thuente line search) on Rosenbrock, all four
/// backends, vector tier only.
fn bench_gd(c: &mut Criterion) {
    for n in DIMS {
        let mut g = c.benchmark_group(format!("gd_rosenbrock_n{n}"));
        backends_all4!(
            g,
            Rosenbrock,
            rosenbrock_start(n),
            "nalgebra",
            GradientDescent::with_line_search(MoreThuente::new()),
            FirstOrderState::new,
        );
        g.finish();
    }
}

/// Nelder–Mead (standard simplex) on multimodal Ackley, all four backends,
/// vector tier only, derivative-free.
fn bench_nm(c: &mut Criterion) {
    for n in DIMS {
        let mut g = c.benchmark_group(format!("nm_ackley_n{n}"));
        backends_all4!(
            g,
            Ackley,
            vec![2.0; n],
            "nalgebra",
            NelderMead::new(),
            SimplexProgress::new,
        );
        g.finish();
    }
}

/// Unconstrained L-Bfgs on multimodal Styblinski–Tang, all four backends,
/// compact form (no dense matrix).
fn bench_lbfgs(c: &mut Criterion) {
    for n in DIMS {
        let mut g = c.benchmark_group(format!("lbfgs_styblinski_n{n}"));
        backends_all4!(
            g,
            StyblinskiTang,
            vec![0.0; n],
            "nalgebra",
            Lbfgs::new(),
            FirstOrderState::new,
        );
        g.finish();
    }
}

/// BFGS on multimodal Levy with a dense inverse-Hessian approximation.
fn bench_bfgs(c: &mut Criterion) {
    for n in DIMS {
        let mut g = c.benchmark_group(format!("bfgs_levy_n{n}"));
        backends_all4!(
            g,
            Levy,
            vec![5.0; n],
            "nalgebra",
            Bfgs::new(),
            FirstOrderState::new,
        );
        g.finish();
    }
}

/// CMA-ES on multimodal Rastrigin with the same random seed across backends.
fn bench_cmaes(c: &mut Criterion) {
    type DenseCmaEs<V> = CmaEs<V, <V as DenseBackend>::Matrix>;
    for n in CMA_DIMS {
        let mut g = c.benchmark_group(format!("cmaes_rastrigin_n{n}"));
        backends_all4!(
            g,
            Rastrigin,
            vec![3.0; n],
            NALGEBRA_FACTORIZATION,
            DenseCmaEs::new(42, 0.3),
            PopulationProgress::from_point,
        );
        g.finish();
    }
}

fn bench_cmaes_eigen(c: &mut Criterion) {
    const TARGET: f64 = 1e-8;
    for n in [4, 16, 32] {
        let mut group = c.benchmark_group(format!("cmaes_sphere_n{n}"));
        let start = DVector::from_element(n, 3.0);
        let solve = |x| {
            Executor::new(
                Sphere::<DVector<f64>>::new(),
                CmaEs::<DVector<f64>, DMatrix<f64>>::new(42, 0.3),
                PopulationProgress::from_point(x),
            )
            .max_iter(2_000)
            .target_objective(TARGET)
            .run()
            .expect("CMA-ES solve")
        };
        let preflight = Once::new();
        group.bench_function(BenchmarkId::from_parameter(NALGEBRA_FACTORIZATION), |b| {
            preflight.call_once(|| {
                let result = solve(start.clone());
                let cost: f64 = result.selected_record().unwrap().param.iter().map(|x| x * x).sum();
                let code = result.report.code();
                eprintln!(
                    "CMA-ES n={n} {NALGEBRA_FACTORIZATION}: {code:?}, {} iterations, {} objective calls, selected objective {cost:.2e}",
                    result.iter(),
                    result.cost_evals(),
                );
                assert_eq!(code, TerminationCode::TargetCost);
                assert!(cost <= TARGET);
            });
            b.iter_batched(|| start.clone(), |x| black_box(solve(x)), BatchSize::SmallInput);
        });
        group.finish();
    }
}

fn bench_lsq<P, V, S>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    backend: &str,
    setup: impl Fn() -> (P, V),
    solver: impl Fn() -> S,
) where
    V: Clone + VectorIndex + VectorLen,
    S: Solver<P, PointState<V>>,
    S::Error: std::fmt::Debug,
{
    let solve = |(problem, start)| {
        Executor::new(problem, solver(), PointState::new(start))
            .max_iter(MAX_ITERS)
            .run()
            .expect("least-squares solve")
    };
    let preflight = Once::new();
    group.bench_function(BenchmarkId::from_parameter(backend), |b| {
        preflight.call_once(|| {
            let result: OptimizationResult<PointState<V>> = solve(setup());
            let x = result.param();
            let code = result.report.code();
            eprintln!(
                "{backend}, n={}: {code:?}, {} iterations, {} residual calls, {} Jacobian calls",
                x.vec_len(), result.iter(), result.counts.residual_evals,
                result.counts.jacobian_evals,
            );
            assert_eq!(code, TerminationCode::SolverConverged);
            for i in 0..x.vec_len() {
                assert!((x.get_scalar(i) - (i + 1) as f64).abs() <= 1e-7);
            }
        });
        b.iter_batched(&setup, |input| black_box(solve(input)), BatchSize::SmallInput);
    });
}

fn bench_least_squares(c: &mut Criterion) {
    macro_rules! compare {
        ($name:literal, $solver:path, $syrk_solver:path) => {{
            for n in DIMS {
                let mut dense =
                    c.benchmark_group(format!("{}_denselsq_n{n}", $name));
                bench_lsq(
                    &mut dense,
                    "vec",
                    || dense_lsq(n, std::convert::identity),
                    $solver,
                );
                bench_lsq(
                    &mut dense,
                    NALGEBRA_FACTORIZATION,
                    || dense_lsq(n, DVector::from_vec),
                    $solver,
                );
                bench_lsq(
                    &mut dense,
                    "ndarray",
                    || dense_lsq(n, Array1::from_vec),
                    $solver,
                );
                #[cfg(all(
                    feature = "nalgebra_v0_35-lapack",
                    feature = "ndarray_v0_17-blas"
                ))]
                {
                    use syrk::Syrk;
                    bench_lsq(
                        &mut dense,
                        "nalgebra-syrk",
                        || {
                            let (DenseLeastSquares { a, b }, start) =
                                dense_lsq(n, DVector::from_vec);
                            (DenseLeastSquares { a: Syrk(a), b }, start)
                        },
                        $syrk_solver,
                    );
                    bench_lsq(
                        &mut dense,
                        "ndarray-syrk",
                        || {
                            let (DenseLeastSquares { a, b }, start) =
                                dense_lsq(n, Array1::from_vec);
                            (DenseLeastSquares { a: Syrk(a), b }, start)
                        },
                        $syrk_solver,
                    );
                }
                bench_lsq(
                    &mut dense,
                    "faer",
                    || {
                        dense_lsq(n, |values| {
                            Col::from_fn(values.len(), |i| values[i])
                        })
                    },
                    $solver,
                );
                dense.finish();

                let mut sparse =
                    c.benchmark_group(format!("{}_sparselsq_n{n}", $name));
                bench_lsq(
                    &mut sparse,
                    "nalgebra",
                    || sparse_lsq_nalgebra(n),
                    $solver,
                );
                bench_lsq(&mut sparse, "faer", || sparse_lsq_faer(n), $solver);
                sparse.finish();
            }
        }};
    }
    compare!(
        "lm",
        LevenbergMarquardt::new,
        LevenbergMarquardt::new_with_gram
    );
    compare!("gn", GaussNewton::new, GaussNewton::new_with_gram);
}

fn bench_config() -> Criterion {
    Criterion::default()
        .sample_size(30)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2))
}

criterion_group! {
    name = benches;
    config = bench_config();
    targets = bench_gd, bench_nm, bench_lbfgs, bench_bfgs, bench_cmaes, bench_cmaes_eigen, bench_least_squares, bench_slsqp
}
criterion_main!(benches);

#[path = "support/backend_aliases.rs"]
mod backend_aliases;

#[cfg(all(feature = "nalgebra_v0_35-lapack", feature = "ndarray_v0_17-blas"))]
#[path = "support/syrk.rs"]
mod syrk;

#[path = "support/unconstrained.rs"]
mod unconstrained;
