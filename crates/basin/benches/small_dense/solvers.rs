use std::{
    array::from_fn, convert::Infallible, marker::PhantomData, ops::IndexMut,
};

use basin::{
    Bobyqa, BoxBounds, CmaEs, Cobyla, Constrained, ConstraintSet, CostFunction,
    DenseMatrix, Executor, Gradient, Jacobian, Lincoa, LinearBlock,
    MatrixIndex, Newuoa, PopulationProgress, Residual, Slsqp, TerminationCode,
    TrustRegionReflective, VectorIndex, VectorLen,
};
use nalgebra::{SMatrix, SVector};

use super::{Outcome, Run, audit};

struct Fit<V, R, M, const ROWS: usize, const N: usize> {
    rows: [[f64; N]; ROWS],
    jacobian: M,
    make_residual: fn([f64; ROWS]) -> R,
    param: PhantomData<V>,
}

fn target(index: usize) -> f64 {
    0.75 + index as f64 / 8.0
}

impl<V: VectorIndex, R, M, const ROWS: usize, const N: usize> Residual
    for Fit<V, R, M, ROWS, N>
{
    type Param = V;
    type Output = R;
    type Error = Infallible;

    fn residual(&self, x: &V) -> Result<R, Infallible> {
        Ok((self.make_residual)(from_fn(|i| {
            self.rows[i]
                .iter()
                .enumerate()
                .map(|(j, a)| a * (x.get_scalar(j) - target(j)))
                .sum()
        })))
    }
}

impl<V: VectorIndex, R, M: Clone, const ROWS: usize, const N: usize> Jacobian
    for Fit<V, R, M, ROWS, N>
{
    type Jacobian = M;

    fn jacobian(&self, _: &V) -> Result<M, Infallible> {
        Ok(self.jacobian.clone())
    }
}

fn trf_backend<V, R, M, const ROWS: usize, const N: usize>(
    run: &Run,
    backend: &str,
    rows: [[f64; N]; ROWS],
    jacobian: M,
    make_residual: fn([f64; ROWS]) -> R,
    make_vector: fn([f64; N]) -> V,
) where
    V: Clone + VectorLen + VectorIndex,
    R: Clone + VectorLen + VectorIndex,
    M: Clone + MatrixIndex,
{
    let fit = Constrained::new(
        Fit {
            rows,
            jacobian,
            make_residual,
            param: PhantomData,
        },
        ConstraintSet::new().with_bounds(BoxBounds::new(
            Some(make_vector([f64::NEG_INFINITY; N])),
            Some(make_vector([f64::INFINITY; N])),
        )),
    );
    let start = make_vector([0.0; N]);
    for (label, radius) in [("wide", 10.0), ("tight", 0.05)] {
        let name = format!("trf/{ROWS}x{N}/{label}/{backend}");
        if !run.includes(&name) {
            continue;
        }
        let initialize = || {
            Executor::from_start(
                &fit,
                TrustRegionReflective::new()
                    .with_initial_radius(radius)
                    .with_absolute_scaled_gradient_tolerance(1e-9),
                start.clone(),
            )
            .max_iter(100)
            .into_stepper()
            .unwrap()
        };
        let outcome: Outcome<N> = audit(&name, initialize());
        check_point(&outcome, from_fn(target), 1e-8);
        assert!(outcome.cost < 1e-16);
        assert!(outcome.iterations > 0 && outcome.iterations < 100);
        assert!(matches!(
            outcome.stop,
            TerminationCode::GradientTolerance
                | TerminationCode::SolverConverged
        ));
        run.solver(&name, 128, initialize);
    }
}

fn trf<const ROWS: usize, const N: usize>(run: &Run) {
    let rows: [[f64; N]; ROWS] = from_fn(|i| {
        from_fn(|j| {
            if i == j {
                1.5
            } else {
                ((3 * i + 5 * j) % 7) as f64 / 20.0
            }
        })
    });
    trf_backend(run, "array", rows, rows, |r| r, |x| x);
    trf_backend(
        run,
        "nalgebra",
        rows,
        SMatrix::<f64, ROWS, N>::from_fn(|i, j| rows[i][j]),
        SVector::from,
        SVector::from,
    );
}

// Diagonal quadratic with an analytic constrained optimum. A separable
// objective keeps evaluation cheap and allows exact feasibility checks.
struct Quadratic<V, const N: usize>(PhantomData<V>);

impl<V: VectorIndex, const N: usize> CostFunction for Quadratic<V, N> {
    type Param = V;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &V) -> Result<f64, Infallible> {
        Ok((0..N)
            .map(|i| {
                (1.0 + i as f64 / 4.0) * (x.get_scalar(i) - target(i)).powi(2)
            })
            .sum())
    }
}

impl<V: VectorIndex + Clone, const N: usize> Gradient for Quadratic<V, N> {
    type Gradient = V;

    fn gradient(&self, x: &V) -> Result<V, Infallible> {
        let mut out = x.clone();
        self.gradient_into(x, &mut out)?;
        Ok(out)
    }

    fn gradient_into(&self, x: &V, out: &mut V) -> Result<(), Infallible> {
        for i in 0..N {
            out.set_scalar(
                i,
                2.0 * (1.0 + i as f64 / 4.0) * (x.get_scalar(i) - target(i)),
            );
        }
        Ok(())
    }

    fn cost_and_gradient_into(
        &self,
        x: &V,
        out: &mut V,
    ) -> Result<f64, Infallible> {
        self.gradient_into(x, out)?;
        self.cost(x)
    }
}

fn check_point<const N: usize>(
    outcome: &Outcome<N>,
    expected: [f64; N],
    tolerance: f64,
) {
    for (&actual, expected) in outcome.point.iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} vs {expected}"
        );
    }
}

fn constrained<const N: usize, const M: usize, V>(
    run: &Run,
    backend: &str,
    start: V,
    bounds: BoxBounds<V>,
) -> Vec<Outcome<N>>
where
    V: IndexMut<usize, Output = f64> + VectorIndex + VectorLen + Clone,
{
    let cost = Quadratic::<V, N>(PhantomData);
    let unbounded = Constrained::new(&cost, ConstraintSet::new());
    let boxed =
        Constrained::new(&cost, ConstraintSet::new().with_bounds(bounds));
    let initial_radius = 0.5;
    let final_radius = 1e-7;
    let target_free = from_fn(target);
    let target_box = from_fn(|i| if i == 0 { 0.375 } else { target(i) });
    let mut outcomes = Vec::new();
    macro_rules! evaluate {
        ($name:expr, $problem:expr, $solver:expr, $expected:expr, $tolerance:expr) => {{
            let name = format!("{}/{backend}", $name);
            if run.includes(&name) {
                let initialize = || {
                    Executor::from_start($problem, $solver, start.clone())
                        .max_iter(500)
                        .into_stepper()
                        .unwrap()
                };
                let outcome: Outcome<N> = audit(&name, initialize());
                check_point(&outcome, $expected, $tolerance);
                let actual =
                    cost.cost(&make_like(&start, outcome.point)).unwrap();
                assert!((outcome.cost - actual).abs() < 1e-12);
                assert!(outcome.iterations > 0 && outcome.iterations < 500);
                assert_eq!(outcome.stop, TerminationCode::SolverConverged);
                run.solver(&name, 128, initialize);
                outcomes.push(outcome);
            }
        }};
    }
    evaluate!("slsqp/free", &unbounded, Slsqp::new(), target_free, 1e-4);
    evaluate!("slsqp/box", &boxed, Slsqp::new(), target_box, 1e-4);

    for active in [1, M] {
        let rows = DenseMatrix::from_fn(M, N, |i, j| f64::from(i == j));
        let rhs: Vec<_> = (0..M)
            .map(|i| if i < active { 0.375 } else { 4.0 })
            .collect();
        let problem = Constrained::new(
            &cost,
            ConstraintSet::new()
                .with_linear_inequalities(LinearBlock::new(rows, rhs)),
        );
        let expected = from_fn(|i| if i < active { 0.375 } else { target(i) });
        evaluate!(
            format!("slsqp/linear{active}"),
            &problem,
            Slsqp::new(),
            expected,
            1e-4
        );
        evaluate!(
            format!("cobyla/linear{active}"),
            &problem,
            Cobyla::new()
                .with_initial_radius(initial_radius)
                .with_final_radius(final_radius),
            expected,
            1e-4
        );
        for npt in [2 * N + 1, (N + 1) * (N + 2) / 2] {
            evaluate!(
                format!("lincoa/linear{active}/npt{npt}"),
                &problem,
                Lincoa::new()
                    .with_initial_radius(initial_radius)
                    .with_final_radius(final_radius)
                    .with_npt(npt),
                expected,
                1e-4
            );
        }
    }
    for npt in [2 * N + 1, (N + 1) * (N + 2) / 2] {
        evaluate!(
            format!("bobyqa/npt{npt}"),
            &boxed,
            Bobyqa::new()
                .with_initial_radius(initial_radius)
                .with_final_radius(final_radius)
                .with_npt(npt),
            target_box,
            1e-4
        );
        evaluate!(
            format!("newuoa/npt{npt}"),
            &cost,
            Newuoa::new()
                .with_initial_radius(initial_radius)
                .with_final_radius(final_radius)
                .with_npt(npt),
            target_free,
            1e-4
        );
    }
    outcomes
}

fn make_like<V: VectorIndex + Clone, const N: usize>(
    template: &V,
    values: [f64; N],
) -> V {
    let mut out = template.clone();
    for (i, value) in values.into_iter().enumerate() {
        out.set_scalar(i, value);
    }
    out
}

fn cmaes<const N: usize>(run: &Run) {
    let cost = Quadratic::<[f64; N], N>(PhantomData);
    let name = format!("cmaes/{N}/array");
    if !run.includes(&name) {
        return;
    }
    let initialize = || {
        Executor::new(
            &cost,
            CmaEs::<[f64; N], [[f64; N]; N]>::new(42, 0.5)
                .with_eigen_update_period(1)
                .with_lambda(12),
            PopulationProgress::from_point([0.0; N]),
        )
        .max_iter(60)
        .into_stepper()
        .unwrap()
    };
    let outcome: Outcome<N> = audit(&name, initialize());
    assert_eq!(outcome.stop, TerminationCode::MaxIter);
    assert_eq!(outcome.iterations, 60);
    // Initialization and every update evaluate the population and its mean.
    assert_eq!(outcome.counts.cost_evals, 61 * 13);
    assert!(outcome.cost < 0.05);
    assert_eq!(outcome.cost, cost.cost(&outcome.point).unwrap());
    run.solver(&name, 128, initialize);
}

#[cfg(feature = "problems")]
fn cmaes_targets(run: &Run) {
    const N: usize = 8;
    const TARGET: f64 = 1e-8;
    const POPULATION: usize = 12;
    const CALLS_PER_GENERATION: u64 = POPULATION as u64 + 1;
    const MAX_GENERATIONS: u64 = 100_000 / CALLS_PER_GENERATION;

    enum Objective<'a> {
        Ellipsoid {
            axes: &'a [[f64; N]; N],
            weights: [f64; N],
        },
        Ackley,
    }

    impl CostFunction for Objective<'_> {
        type Param = SVector<f64, N>;
        type Output = f64;
        type Error = Infallible;

        fn cost(&self, x: &Self::Param) -> Result<f64, Infallible> {
            Ok(match self {
                Self::Ellipsoid { axes, weights } => axes
                    .iter()
                    .zip(weights)
                    .map(|(axis, weight)| {
                        let projection =
                            axis.iter().zip(x).map(|(a, x)| a * x).sum::<f64>();
                        weight * projection * projection
                    })
                    .sum(),
                Self::Ackley => basin::problems::ackley(x.as_slice()),
            })
        }
    }

    let axes = super::kernels::cosine_basis::<N>();
    let ellipsoid = |decades: f64| Objective::Ellipsoid {
        axes: &axes,
        weights: from_fn(|i| 10_f64.powf(decades * i as f64 / (N - 1) as f64)),
    };
    for (label, cost) in [
        ("ellipsoid-1e2", ellipsoid(2.0)),
        ("ellipsoid-1e6", ellipsoid(6.0)),
        ("ackley", Objective::Ackley),
    ] {
        for seed in 0..32 {
            let name = format!("cmaes-target/{N}/{label}/seed{seed:02}");
            if !run.includes(&name) {
                continue;
            }
            let initialize = || {
                Executor::from_start(
                    &cost,
                    CmaEs::<_, SMatrix<f64, N, N>>::new(seed, 2.0)
                        .with_eigen_update_period(1)
                        .with_lambda(POPULATION),
                    SVector::<f64, N>::repeat(3.0),
                )
                .max_iter(MAX_GENERATIONS - 1)
                .target_objective(TARGET)
                .into_stepper()
                .unwrap()
            };
            let outcome: Outcome<N> = audit(&name, initialize());
            let cost_at_incumbent =
                cost.cost(&SVector::from(outcome.point)).unwrap();
            assert_eq!(outcome.cost, cost_at_incumbent);
            let calls = outcome.counts.cost_evals;
            let budget = MAX_GENERATIONS * CALLS_PER_GENERATION;
            assert!(calls <= budget);
            // The executor checks the iteration limit before the target.
            if outcome.stop == TerminationCode::MaxIter {
                assert_eq!(calls, budget);
            } else {
                assert_eq!(
                    outcome.stop == TerminationCode::TargetCost,
                    cost_at_incumbent <= TARGET
                );
            }
            run.solver(&name, 1, initialize);
        }
    }
}

pub(super) fn run(run: &Run) {
    trf::<5, 2>(run);
    trf::<16, 8>(run);
    cmaes::<2>(run);
    cmaes::<8>(run);
    #[cfg(feature = "problems")]
    cmaes_targets(run);
    let upper: [f64; 6] = from_fn(|i| if i == 0 { 0.375 } else { 4.0 });
    let a = constrained::<6, 3, _>(
        run,
        "array",
        [0.0; 6],
        BoxBounds::new(Some([-4.0; 6]), Some(upper)),
    );
    let v = constrained::<6, 3, _>(
        run,
        "vec",
        vec![0.0; 6],
        BoxBounds::new(Some(vec![-4.0; 6]), Some(upper.to_vec())),
    );
    if run.filter.is_empty() {
        assert_eq!(
            a, v,
            "parameter storage must preserve optimization work and outcomes"
        );
    }
}
