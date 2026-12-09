//! Dense sequential least-squares programming (Kraft's Han–Powell method).

#![allow(clippy::needless_range_loop)]

mod factor;
mod least_squares;

use crate::ViolationReport;
use crate::core::constraint::evaluation::{NonlinearSet, SlsqpSet, invalid};
use crate::core::constraint::{ConstraintError, ConstraintSolveError};
use crate::core::inner::InitialState;
use crate::core::math::{
    MatrixIndex, MatrixShape, Scalar, VectorIndex, VectorLen,
};
use crate::core::problem::{CostFunction, Gradient, Problem};
use crate::core::solver::Solver;
use crate::core::state::{SelectedFirstOrderState, State};
use crate::core::termination::Termination;
use factor::Factor;
use least_squares::{Lsei, Matrix, dot, norm, number};

/// Numerical failure reported alongside [`crate::TerminationCode::SolverFailed`].
/// User callback errors propagate separately, unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SlsqpFailure {
    /// More equality rows than free variables.
    TooManyEqualities,
    /// The equality Jacobian is numerically rank deficient.
    RankDeficientEqualities,
    /// The constrained least-squares factorization is singular.
    SingularSubproblem,
    /// The linearized constraints remain incompatible after slack recovery.
    IncompatibleConstraints,
    /// NNLS exhausted its active-set iteration limit.
    SubproblemIterationLimit,
    /// Hessian resets could not produce descent in the merit function.
    NonDescentDirection,
    /// No finite trial could be accepted by the line search.
    LineSearchFailed,
    /// An objective, derivative, constraint value, or model calculation is not finite.
    NonFiniteEvaluation,
}

/// Sequential least-squares programming for smooth constrained optimization.
///
/// Implements Kraft's Han–Powell SLSQP with a positive-definite, damped BFGS
/// approximation to the Lagrangian Hessian, constrained least-squares QP
/// subproblems, and an inexact L1 merit line search. Inconsistent linearizations
/// use Kraft's additional slack variable. Dense storage is quadratic in the
/// numbers of variables/constraints; this is intended for small and medium
/// dense problems. Exact line search and the alternative BVLS kernel are not
/// exposed.
///
/// # Problem and progress
///
/// Supply [`Gradient`] and the canonical [`Constraints`](crate::Constraints)
/// declaration. Present nonlinear blocks additionally require
/// [`crate::ConstraintJacobian`]. Derivatives can be analytic or synthesized
/// with [`crate::FiniteDiff`] or [`crate::BoundedFiniteDiff`]. Native equalities are `h(x) = 0` and public
/// inequalities are `c(x) ≤ 0`. Linear blocks are evaluated exactly. Constraint
/// counts, shapes, bounds, and linear coefficients must remain fixed throughout
/// the solve. Malformed constraint data returns [`ConstraintSolveError`].
///
/// Nonlinear feasibility is not required at the start. Initial and trial points
/// are clipped to the box, and fixed coordinates are eliminated internally.
/// Negative-infinite lower and positive-infinite upper bounds mean an unbounded
/// side. NaN, wrong-sign infinities, and inverted bounds are invalid.
/// Numerical differentiation respects the box only when explicitly configured
/// with the bounded adapter. Every accepted point has a matching cost and
/// objective gradient, even at termination. [`SelectedFirstOrderState`] publishes the latest
/// accepted point; its `best_*` readers do not select by objective alone.
///
/// # Convergence and safeguards
///
/// [`with_absolute_accuracy_tolerance`](Self::with_absolute_accuracy_tolerance)
/// controls Kraft's composite tests (default `1e-6`): the sum of constraint
/// violations must be small, together with either the QP directional optimality
/// measure, absolute objective change, or Euclidean step norm. After five
/// Hessian resets the reference permits the objective/step test at ten times
/// this accuracy. These tests are not a strict KKT certificate; inspect the
/// solver's feasibility, projected Lagrangian-gradient, and complementarity
/// diagnostics. `None` disables convergence tests; zero requests exact zero.
/// Executor controls own iteration/evaluation/time budgets and cancellation.
///
/// The original NNLS iteration limit is three times its number of columns;
/// [`with_max_subproblem_iterations`](Self::with_max_subproblem_iterations)
/// overrides it. The inexact line search permits eleven trials, as in the
/// reference, but never accepts non-finite values. Failed subproblems, exhausted
/// recovery, and invalid derivatives return `SolverFailed` with details on the
/// solver. Typed callback errors abort immediately without promising rollback.
/// Use [`crate::EvaluationKind::ConstraintValues`] for nonlinear block callbacks
/// and [`crate::EvaluationKind::ConstraintJacobian`] for requests for the
/// combined nonlinear Jacobian.
///
/// # Lifecycle and diagnostics
///
/// Construct [`SelectedFirstOrderState::new`] or use [`crate::Executor::from_start`].
/// `current()` provides the matching point, objective, objective gradient, and
/// [`crate::ViolationReport`]. Each accepted iterate is an explicit selection event;
/// failed trials preserve the previous record and its publication metadata.
/// The violation is the sum of absolute equality residuals and positive
/// inequality violations, tagged [`crate::ViolationMeasure::L1`] and unscaled. Bounds
/// contribute zero at the clipped accepted points. The transformation is
/// [`crate::ViolationTransformation::NonFiniteToInfinity`]: any non-finite constraint
/// residual makes the reported aggregate positive infinity.
/// [`crate::ConstraintViolationState`] borrows current and incumbent reports
/// without evaluations. Category readers report raw objective and gradient
/// calls. Read nonlinear value and Jacobian counts through `state.counts()`.
///
/// Fresh initialization reevaluates the clipped seed and rebuilds the Hessian
/// approximation, constraint layout, and line-search history. Exact continuation
/// retains a [`crate::Checkpoint`] and skips initialization. With `serde`,
/// the solver and shared state support serialization; disposable numerical
/// scratch is rebuilt on demand. Legacy `SlsqpState` payloads are incompatible.
///
/// Read [`stationarity`](Self::stationarity), [`complementarity`](Self::complementarity),
/// [`failure`](Self::failure), and multiplier estimates through the retained
/// solver after [`crate::Executor::run_with_solver`] or between steps through
/// [`crate::Stepper::solver`]. They return `None` until available. Native accuracy
/// tests retain their composite constrained meaning; an objective gradient alone
/// does not certify constrained optimality. The shared state's selection does
/// not implement [`crate::ObjectiveIncumbentState`].
///
/// # Backends
///
/// `Vec<F>`/[`crate::DenseMatrix<F>`], nalgebra `DVector<F>`/`DMatrix<F>`,
/// ndarray `Array1<F>`/`Array2<F>`, and faer `Col<F>`/`Mat<F>`, with `F = f64`
/// or `f32`, for every supported backend release. Choose an accuracy appropriate to the scalar precision and
/// constraint scales; `f32` generally needs a looser accuracy. Only vector indexing and dense matrix shape/entry access are
/// required from the backend. All factorizations are pure Rust and work on
/// WASM without BLAS/LAPACK. The reference fixtures use `f64`.
///
/// # Benchmarks
///
/// [SLSQP benchmarks](https://basin.rs/guide/solvers/general-constrained/slsqp/#benchmarks)
///
/// # References
///
/// Kraft, D. (1988). *A software package for sequential quadratic programming*.
/// Technical Report DFVLR-FB 88-28, Institut für Dynamik der Flugsysteme,
/// Oberpfaffenhofen. [Report](https://degenerateconic.com/uploads/2018/03/DFVLR_FB_88_28.pdf).
/// Implements §§2.2 and 3.2 and Lawson–Hanson constrained least squares.
/// The executable reference is Jacob Williams's SLSQP 1.6.1, commit
/// `97884f98042624007f736dc536fa5636906ff26a`, using the original NNLS and
/// inexact line search. Applicable notices are retained in `COPYRIGHT`.
///
/// # Examples
///
/// Minimize `x²` with the nonlinear equality `x - 1 = 0`:
/// ```
/// use basin::{CostFunction, DenseMatrix, Executor, FiniteDiff,
///     Slsqp, SelectedFirstOrderState, State};
/// struct Example;
/// impl basin::Constraints for Example  {
///     type Set = basin::ConstraintSet<basin::NoBounds, basin::NoLinearConstraints, basin::NonlinearBlocks<basin::NonlinearBlock, basin::NoNonlinearBlock>>;
///     fn constraints(&self) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> { basin::ConstraintSet::new().with_nonlinear_equalities(1) }
/// }
/// impl CostFunction for Example {
///     type Param = Vec<f64>;
///     type Output = f64;
///     type Error = std::convert::Infallible;
///     fn cost(&self, x: &Vec<f64>) -> Result<f64, Self::Error> { Ok(x[0]*x[0]) }
/// }
/// impl basin::NonlinearEqualityValues for Example  {
///     type Param = Vec<f64>; type Values = Vec<f64>; type Error = std::convert::Infallible;
///     fn nonlinear_equalities(&self, x: &Self::Param) -> Result<Self::Values, basin::ConstraintSolveError<Self::Error>> {
///         (|| -> Result<Option<Vec<f64>>, std::convert::Infallible> { Ok(Some(vec![x[0]-1.0])) })().map_err(basin::ConstraintSolveError::Evaluation)?.ok_or(basin::ConstraintSolveError::InvalidConstraints(basin::ConstraintError::DimensionMismatch { block: basin::ConstraintBlock::NonlinearEqualities, axis: basin::ConstraintAxis::Length, expected: 1, actual: 0 }))
///     }
/// }
///
/// let result = Executor::new(FiniteDiff::new(Example), Slsqp::new(),
///     SelectedFirstOrderState::new(vec![0.0])).max_iter(100).run().unwrap();
/// assert!((result.state.param()[0]-1.0).abs() < 1e-6);
/// ```
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Slsqp<F: Scalar = f64, V = Vec<F>> {
    accuracy: Option<F>,
    max_subproblem_iterations: Option<usize>,
    work: Option<Work<F>>,
    #[cfg_attr(feature = "serde", serde(skip, default = "Option::default"))]
    gradient_buffer: Option<V>,
}

impl<F: Scalar, V> Default for Slsqp<F, V> {
    fn default() -> Self {
        Slsqp::new()
    }
}
impl<F: Scalar> Slsqp<F> {
    /// Construct SLSQP with absolute accuracy `1e-6` and automatic NNLS limits.
    pub fn new<V>() -> Slsqp<F, V> {
        Slsqp {
            accuracy: Some(number(1e-6)),
            max_subproblem_iterations: None,
            work: None,
            gradient_buffer: None,
        }
    }
}
impl<F: Scalar, V> Slsqp<F, V> {
    /// Set the native composite accuracy. `None` disables convergence and
    /// zero requests exact-zero tests. Negative or non-finite values panic.
    pub fn with_absolute_accuracy_tolerance(
        mut self,
        value: impl Into<Option<F>>,
    ) -> Self {
        self.accuracy = crate::core::convergence::optional_tolerance(value);
        self
    }
    /// Set a positive NNLS active-set iteration limit per QP subproblem.
    pub fn with_max_subproblem_iterations(mut self, limit: usize) -> Self {
        assert!(
            limit > 0,
            "SLSQP subproblem iteration limit must be positive"
        );
        self.max_subproblem_iterations = Some(limit);
        self
    }
    /// Sum of absolute equality residuals and positive inequality violations.
    /// Includes box violations, which are zero at accepted clipped points.
    pub fn constraint_violation(&self) -> Option<F> {
        self.work.as_ref().map(Work::reported_violation)
    }
    /// Infinity norm of the projected Lagrangian gradient, using QP multipliers.
    pub fn stationarity(&self) -> Option<F> {
        self.work.as_ref()?.stationarity()
    }
    /// Maximum absolute inequality multiplier times its constraint residual.
    /// Bound multipliers are excluded; stationarity accounts for box bounds.
    pub fn complementarity(&self) -> Option<F> {
        self.work.as_ref()?.complementarity()
    }
    /// Numerical failure detail when the solver reports `SolverFailed`.
    pub fn failure(&self) -> Option<SlsqpFailure> {
        self.work.as_ref()?.failure
    }

    /// Latest QP equality multipliers, linear rows before nonlinear rows.
    /// Signs use `L = f + λᵀh + μᵀc` with public `c ≤ 0` inequalities.
    pub fn equality_multipliers(&self) -> Option<&[F]> {
        self.work
            .as_ref()
            .filter(|w| w.have_multipliers)
            .map(|w| &w.public_multipliers[..w.meq()])
    }
    /// Latest QP inequality multipliers, linear rows before nonlinear rows.
    /// Bound multipliers are excluded, as in the reference SLSQP interface.
    pub fn inequality_multipliers(&self) -> Option<&[F]> {
        self.work
            .as_ref()
            .filter(|w| w.have_multipliers)
            .map(|w| &w.public_multipliers[w.meq()..])
    }
}

impl<V: Clone, F: Scalar> InitialState<V> for Slsqp<F, V> {
    type State = SelectedFirstOrderState<V, F>;
    fn seed(&self, x: &V) -> Self::State {
        SelectedFirstOrderState::new(x.clone())
    }
}

// Keep QP evidence inline until the executor asks for the owned report.
#[derive(Clone, Debug)]
enum StopEvidence<F: Scalar> {
    QpOptimality {
        optimality: F,
        violation: F,
        accuracy: F,
    },
    Report(Termination<F>),
}

impl<F: Scalar> StopEvidence<F> {
    fn report(&self) -> Termination<F> {
        let (optimality, violation, accuracy) = match *self {
            Self::QpOptimality {
                optimality,
                violation,
                accuracy,
            } => (optimality, violation, accuracy),
            Self::Report(ref report) => return report.clone(),
        };
        Termination::custom(
            "slsqp.qp_optimality",
            "The QP is consistent. Optimality = |g dot step| + sum |multiplier * residual|. Optimality and violation are each < accuracy, or exactly zero when accuracy is zero.",
            vec![
                crate::Measurement {
                    name: "optimality".into(),
                    value: optimality,
                },
                crate::Measurement {
                    name: "violation".into(),
                    value: violation,
                },
                crate::Measurement {
                    name: "accuracy".into(),
                    value: accuracy,
                },
            ],
        )
    }
}

// Checkpoints still encode this field as a Termination.
#[cfg(feature = "serde")]
impl<F: Scalar + serde::Serialize> serde::Serialize for StopEvidence<F> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match self {
            Self::Report(report) => report.serialize(serializer),
            _ => self.report().serialize(serializer),
        }
    }
}

#[cfg(feature = "serde")]
impl<'de, F: Scalar + serde::Deserialize<'de>> serde::Deserialize<'de>
    for StopEvidence<F>
{
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Self, D::Error> {
        Termination::deserialize(deserializer).map(Self::Report)
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(remote = "Work"))]
struct Work<F: Scalar> {
    free: Vec<usize>,
    lower: Vec<F>,
    upper: Vec<F>,
    linear_eq: Matrix<F>,
    rhs_eq: Vec<F>,
    linear_ineq: Matrix<F>,
    rhs_ineq: Vec<F>,
    nonlinear_eq: usize,
    nonlinear_ineq: usize,
    c: Vec<F>,
    a: Matrix<F>,
    g: Vec<F>,
    factor: Factor<F>,
    multipliers: Vec<F>,
    public_multipliers: Vec<F>,
    have_multipliers: bool,
    penalties: Vec<F>,
    direction: Vec<F>,
    derivative: F,
    inconsistent: bool,
    resets: usize,
    last_change: Option<F>,
    last_step: Option<F>,
    converged: bool,
    convergence: Option<StopEvidence<F>>,
    failure: Option<SlsqpFailure>,
    #[cfg_attr(feature = "serde", serde(getter = "Work::stationarity"))]
    stationarity: Option<F>,
    #[cfg_attr(feature = "serde", serde(getter = "Work::complementarity"))]
    complementarity: Option<F>,
    // Scratch is overwritten before use, so checkpoints need only the model.
    #[cfg_attr(feature = "serde", serde(skip))]
    scratch: Scratch<F>,
}

// Store the resolved diagnostics in the existing checkpoint fields.
#[cfg(feature = "serde")]
impl<F: Scalar + serde::Serialize> serde::Serialize for Work<F> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        Work::serialize(self, serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, F: Scalar + serde::Deserialize<'de>> serde::Deserialize<'de>
    for Work<F>
{
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Self, D::Error> {
        Work::deserialize(deserializer)
    }
}

#[derive(Clone, Debug)]
enum DiagnosticPoint<F> {
    Unbounded,
    Bounded(Vec<F>),
}

#[derive(Clone, Debug, Default)]
struct Scratch<F> {
    diagnostic_point: Option<DiagnosticPoint<F>>,
    y: Vec<F>,
    bs: Vec<F>,
    rank_one: Vec<F>,
    eq: Matrix<F>,
    eq_rhs: Vec<F>,
    ls: Matrix<F>,
    ls_rhs: Vec<F>,
    ineq: Matrix<F>,
    ineq_rhs: Vec<F>,
    least_squares: least_squares::Workspace<F>,
}

fn below<F: Scalar>(value: F, tolerance: Option<F>) -> bool {
    tolerance.is_some_and(|t| {
        value.is_finite()
            && (value < t || (t == F::zero() && value == F::zero()))
    })
}

fn linear_block<F: Scalar>(
    rows: Vec<(Vec<F>, F)>,
    n: usize,
) -> (Matrix<F>, Vec<F>) {
    let mut matrix = Matrix::zeros(rows.len(), n);
    let mut rhs = Vec::with_capacity(rows.len());
    for (i, (row, b)) in rows.into_iter().enumerate() {
        for (j, value) in row.into_iter().enumerate() {
            matrix.set(i, j, value)
        }
        rhs.push(b);
    }
    (matrix, rhs)
}

impl<F: Scalar> Work<F> {
    fn meq(&self) -> usize {
        self.linear_eq.rows + self.nonlinear_eq
    }
    fn violation(&self) -> F {
        self.c
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if i < self.meq() {
                    v.abs()
                } else {
                    (-v).max(F::zero())
                }
            })
            .sum()
    }
    fn weighted_violation(&self) -> F {
        self.c
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                self.penalties[i]
                    * if i < self.meq() {
                        v.abs()
                    } else {
                        (-v).max(F::zero())
                    }
            })
            .sum()
    }
    fn lagrangian_component(&self, g: F, a: &Matrix<F>, j: usize) -> F {
        g - (0..self.c.len())
            .map(|i| a.get(i, j) * self.multipliers[i])
            .sum::<F>()
    }
    fn qp<V: VectorIndex<F>>(
        &mut self,
        x: &V,
        slack: Option<F>,
        limit: Option<usize>,
    ) -> Result<(), SlsqpFailure> {
        let meq = self.meq();
        let n = self.free.len() + usize::from(slack.is_some());
        let scratch = &mut self.scratch;
        let (eq, iq) = (&mut scratch.eq, &mut scratch.ineq);
        eq.resize_zeroed(meq, n);
        iq.resize_zeroed(self.c.len() - meq, n);
        for i in 0..self.c.len() {
            let matrix = if i < meq { &mut *eq } else { &mut *iq };
            let row = if i < meq { i } else { i - meq };
            for j in 0..self.free.len() {
                matrix.set(row, j, self.a.get(i, j));
            }
            if slack.is_some() {
                matrix.set(
                    row,
                    n - 1,
                    if i < meq {
                        -self.c[i]
                    } else {
                        (-self.c[i]).max(F::zero())
                    },
                );
            }
        }
        let (d, h) = (&mut scratch.eq_rhs, &mut scratch.ineq_rhs);
        d.clear();
        d.extend(self.c[..meq].iter().map(|v| -*v));
        h.clear();
        h.extend(self.c[meq..].iter().map(|v| -*v));
        for lower in [true, false] {
            for (j, &index) in self.free.iter().enumerate() {
                let bound = if lower {
                    self.lower[index]
                } else {
                    self.upper[index]
                };
                if bound.is_finite() {
                    let sign = if lower { F::one() } else { -F::one() };
                    iq.data.extend(
                        (0..n).map(|k| if k == j { sign } else { F::zero() }),
                    );
                    iq.rows += 1;
                    h.push(sign * (bound - x.get_scalar(index)));
                }
            }
        }
        if slack.is_some() {
            for (sign, bound) in [(F::one(), F::zero()), (-F::one(), -F::one())]
            {
                iq.data.extend(
                    (0..n).map(|k| if k == n - 1 { sign } else { F::zero() }),
                );
                iq.rows += 1;
                h.push(bound);
            }
        }
        self.factor.least_squares(
            &self.g,
            slack,
            &mut scratch.ls,
            &mut scratch.ls_rhs,
        );
        if meq == 0 && iq.rows == 0 {
            // The previous direction is exhausted before the next QP, so its
            // allocation can hold the unconstrained least-squares solution.
            std::mem::swap(
                &mut scratch.least_squares.solution,
                &mut self.direction,
            );
        }
        Lsei {
            c: eq,
            d,
            e: &mut scratch.ls,
            f: &scratch.ls_rhs,
            g: iq,
            h,
        }
        .solve(limit, &mut scratch.least_squares)?;
        scratch.least_squares.multipliers.truncate(self.c.len());
        let step = &mut scratch.least_squares.solution;
        for (j, &index) in self.free.iter().enumerate() {
            step[j] = step[j]
                .max(self.lower[index] - x.get_scalar(index))
                .min(self.upper[index] - x.get_scalar(index));
        }
        Ok(())
    }
    fn prepare<V: VectorIndex<F>>(
        &mut self,
        x: &V,
        accuracy: Option<F>,
        limit: Option<usize>,
    ) {
        if self
            .c
            .iter()
            .chain(&self.g)
            .chain(&self.a.data)
            .any(|v| !v.is_finite())
        {
            self.failure = Some(SlsqpFailure::NonFiniteEvaluation);
            return;
        }
        if self.free.is_empty() {
            let feasible =
                below(self.violation(), Some(accuracy.unwrap_or_else(F::zero)));
            self.converged = accuracy.is_some() && feasible;
            self.convergence = self.converged.then(|| {
                StopEvidence::Report(Termination::custom(
                    "slsqp.fixed_feasible",
                    "All parameters are fixed. Violation < accuracy, or violation == accuracy == 0.",
                    vec![
                        crate::Measurement {
                            name: "violation".into(),
                            value: self.violation(),
                        },
                        crate::Measurement {
                            name: "accuracy".into(),
                            value: accuracy.unwrap(),
                        },
                    ],
                ))
            });
            if !feasible {
                self.failure = Some(SlsqpFailure::IncompatibleConstraints);
            }
            self.have_multipliers = true;
            return;
        }
        loop {
            self.inconsistent = false;
            let mut result = self.qp(x, None, limit);
            if matches!(result, Err(SlsqpFailure::RankDeficientEqualities))
                && self.meq() == self.free.len()
            {
                result = Err(SlsqpFailure::IncompatibleConstraints);
            }
            if matches!(result, Err(SlsqpFailure::IncompatibleConstraints)) {
                self.inconsistent = true;
                let mut weight = number(100.0);
                for _ in 0..6 {
                    result = self.qp(x, Some(weight), limit);
                    if !matches!(
                        result,
                        Err(SlsqpFailure::IncompatibleConstraints)
                    ) {
                        break;
                    }
                    weight = weight * number(10.0);
                }
            }
            if let Err(e) = result {
                self.failure = Some(e);
                return;
            }
            let ls = &mut self.scratch.least_squares;
            let slack_factor = if self.inconsistent {
                F::one() - ls.solution.pop().unwrap()
            } else {
                F::one()
            };
            std::mem::swap(&mut self.multipliers, &mut ls.multipliers);
            let meq = self.meq();
            self.public_multipliers.clear();
            self.public_multipliers.extend(
                self.multipliers
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| if i < meq { -v } else { v }),
            );
            self.have_multipliers = true;
            let gs = dot(&self.g, &self.scratch.least_squares.solution);
            let optimality = gs.abs()
                + self
                    .multipliers
                    .iter()
                    .zip(&self.c)
                    .map(|(&r, &c)| (r * c).abs())
                    .sum::<F>();
            if !optimality.is_finite() || !self.violation().is_finite() {
                self.failure = Some(SlsqpFailure::NonFiniteEvaluation);
                return;
            }
            for i in 0..self.c.len() {
                let r = self.multipliers[i].abs();
                self.penalties[i] =
                    r.max((self.penalties[i] + r) / number(2.0));
            }
            std::mem::swap(
                &mut self.direction,
                &mut self.scratch.least_squares.solution,
            );
            if !self.inconsistent
                && below(optimality, accuracy)
                && below(self.violation(), accuracy)
            {
                self.converged = true;
                self.convergence = Some(StopEvidence::QpOptimality {
                    optimality,
                    violation: self.violation(),
                    accuracy: accuracy.unwrap(),
                });
                return;
            }
            self.derivative = gs - self.weighted_violation() * slack_factor;
            if !self.derivative.is_finite() {
                self.failure = Some(SlsqpFailure::NonFiniteEvaluation);
                return;
            }
            if self.derivative < F::zero() {
                return;
            }
            if !self.reset_factor(accuracy) {
                return;
            }
        }
    }
    fn change_convergence(
        &self,
        accuracy: Option<F>,
        relaxed: bool,
    ) -> Option<Termination<F>> {
        let accuracy = accuracy?;
        if self.inconsistent || !below(self.violation(), Some(accuracy)) {
            return None;
        }
        [
            ("cost_change", self.last_change),
            ("step_norm", self.last_step),
        ]
        .into_iter()
        .filter_map(|(name, value)| {
            let value = value.filter(|&v| below(v, Some(accuracy)))?;
            Some(Termination::custom(
                format!("slsqp.{name}"),
                "The QP is consistent. Violation and this change metric are each < effective_accuracy, or exactly zero when effective_accuracy is zero.",
                vec![
                    crate::Measurement {
                        name: name.into(),
                        value,
                    },
                    crate::Measurement {
                        name: "violation".into(),
                        value: self.violation(),
                    },
                    crate::Measurement {
                        name: "effective_accuracy".into(),
                        value: accuracy,
                    },
                    crate::Measurement {
                        name: "relaxed".into(),
                        value: if relaxed { F::one() } else { F::zero() },
                    },
                ],
            ))
        })
        .reduce(Termination::merge)
    }

    fn reset_factor(&mut self, accuracy: Option<F>) -> bool {
        self.resets += 1;
        if self.resets > 5 {
            let relaxed = accuracy.map(|a| a * number(10.0));
            self.converged = !self.inconsistent
                && below(self.violation(), relaxed)
                && (self.last_change.is_some_and(|v| below(v, relaxed))
                    || self.last_step.is_some_and(|v| below(v, relaxed)));
            self.convergence = self
                .change_convergence(relaxed, true)
                .map(StopEvidence::Report);
            if !self.converged {
                self.failure = Some(SlsqpFailure::NonDescentDirection);
            }
            false
        } else {
            self.factor = Factor::identity(self.free.len());
            true
        }
    }
    fn values<P, V>(
        &self,
        problem: &mut Problem<P>,
        x: &V,
    ) -> Result<Vec<F>, ConstraintSolveError<P::Error>>
    where
        P: CostFunction<Param = V, Output = F>,
        P: crate::Constraints,
        P::Set: SlsqpSet<P, V, F>,
        V: VectorLen + VectorIndex<F>,
    {
        let expected = (self.nonlinear_eq, self.nonlinear_ineq);
        if P::Set::counts(problem.inner().constraints()) != expected {
            return Err(invalid(ConstraintError::LayoutChanged));
        }
        let mut c = vec![F::zero(); self.c.len()];
        for (i, value) in c.iter_mut().take(self.linear_eq.rows).enumerate() {
            *value = (0..x.vec_len())
                .map(|j| self.linear_eq.get(i, j) * x.get_scalar(j))
                .sum::<F>()
                - self.rhs_eq[i];
        }
        let meq = self.meq();
        for (i, value) in c
            .iter_mut()
            .skip(meq)
            .take(self.linear_ineq.rows)
            .enumerate()
        {
            *value = self.rhs_ineq[i]
                - (0..x.vec_len())
                    .map(|j| self.linear_ineq.get(i, j) * x.get_scalar(j))
                    .sum::<F>();
        }
        let (equalities, inequalities) = c.split_at_mut(meq);
        let mut counts = crate::EvalCounts::default();
        let result = P::Set::write_values(
            problem.inner(),
            x,
            &mut counts,
            &mut equalities[self.linear_eq.rows..],
            &mut inequalities[self.linear_ineq.rows..],
        );
        problem.counts_mut().add(&counts);
        result?;
        for value in &mut inequalities[self.linear_ineq.rows..] {
            *value = -*value;
        }
        Ok(c)
    }
    fn jacobian<P, V>(
        &mut self,
        problem: &mut Problem<P>,
        x: &V,
    ) -> Result<Matrix<F>, ConstraintSolveError<P::Error>>
    where
        P: CostFunction<Param = V, Output = F>,
        P: crate::Constraints,
        P::Set: SlsqpSet<P, V, F>,
        V: VectorLen,
    {
        let mut a = Matrix::zeros(self.c.len(), self.free.len());
        for i in 0..self.linear_eq.rows {
            for (j, &k) in self.free.iter().enumerate() {
                a.set(i, j, self.linear_eq.get(i, k));
            }
        }
        for i in 0..self.linear_ineq.rows {
            for (j, &k) in self.free.iter().enumerate() {
                a.set(self.meq() + i, j, -self.linear_ineq.get(i, k));
            }
        }
        let mut counts = crate::EvalCounts::default();
        let result = P::Set::jacobian(
            problem.inner(),
            x,
            x.vec_len(),
            self.nonlinear_eq + self.nonlinear_ineq,
            &mut counts,
        );
        problem.counts_mut().add(&counts);
        let Some(jac) = result? else {
            return Ok(a);
        };
        // Validate the whole callback matrix, including fixed coordinates.
        if (0..jac.matrix_rows()).any(|i| {
            (0..jac.matrix_cols()).any(|j| !jac.matrix_entry(i, j).is_finite())
        }) {
            self.failure = Some(SlsqpFailure::NonFiniteEvaluation);
        }
        for i in 0..jac.matrix_rows() {
            let (row, sign) = if i < self.nonlinear_eq {
                (self.linear_eq.rows + i, F::one())
            } else {
                (
                    self.meq() + self.linear_ineq.rows + i - self.nonlinear_eq,
                    -F::one(),
                )
            };
            for (j, &k) in self.free.iter().enumerate() {
                a.set(row, j, sign * jac.matrix_entry(i, k));
            }
        }
        Ok(a)
    }
    fn reported_violation(&self) -> F {
        if self.c.iter().all(|v| v.is_finite()) {
            self.violation()
        } else {
            F::infinity()
        }
    }
    fn record_diagnostic_point<V: VectorIndex<F>>(&mut self, param: &V) {
        if !self.have_multipliers {
            return;
        }
        let point = self.scratch.diagnostic_point.get_or_insert_with(|| {
            if self.free.iter().any(|&i| {
                self.lower[i].is_finite() || self.upper[i].is_finite()
            }) {
                DiagnosticPoint::Bounded(Vec::with_capacity(self.free.len()))
            } else {
                DiagnosticPoint::Unbounded
            }
        });
        if let DiagnosticPoint::Bounded(coordinates) = point {
            coordinates.clear();
            coordinates.extend(self.free.iter().map(|&i| param.get_scalar(i)));
        }
    }

    fn stationarity(&self) -> Option<F> {
        let Some(point) = &self.scratch.diagnostic_point else {
            return self.stationarity;
        };
        let mut stationarity = F::zero();
        for (j, &i) in self.free.iter().enumerate() {
            let lag = self.lagrangian_component(self.g[j], &self.a, j);
            if !lag.is_finite() {
                return Some(F::infinity());
            }
            let projected = match point {
                DiagnosticPoint::Unbounded => lag,
                DiagnosticPoint::Bounded(coordinates) => {
                    // Clip the displacement directly to retain small gradients
                    // at large-magnitude parameters.
                    let x = coordinates[j];
                    lag.max(x - self.upper[i]).min(x - self.lower[i])
                }
            };
            stationarity = stationarity.max(projected.abs());
        }
        Some(stationarity)
    }

    fn complementarity(&self) -> Option<F> {
        if self.scratch.diagnostic_point.is_none() {
            return self.complementarity;
        }
        Some(
            (self.meq()..self.c.len())
                .map(|i| (self.c[i] * self.multipliers[i]).abs())
                .fold(F::zero(), F::max),
        )
    }
}

impl<P, V, F> Solver<P, SelectedFirstOrderState<V, F>> for Slsqp<F, V>
where
    F: Scalar,
    P: CostFunction<Param = V, Output = F> + Gradient<Gradient = V>,
    P: crate::Constraints,
    P::Set: SlsqpSet<P, V, F>,
    V: Clone + VectorLen + VectorIndex<F>,
{
    type Error = ConstraintSolveError<P::Error>;
    fn init(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut SelectedFirstOrderState<V, F>,
    ) -> Result<crate::SolverInit<F>, ConstraintSolveError<P::Error>> {
        self.work = None;
        let mut param = state.param().clone();

        state.reset();
        let n = param.vec_len();
        assert!(n > 0, "SLSQP requires at least one parameter");
        let data =
            P::Set::data(problem.inner().constraints(), n).map_err(invalid)?;
        let lower = data
            .bounds
            .lower
            .unwrap_or_else(|| vec![F::neg_infinity(); n]);
        let upper = data.bounds.upper.unwrap_or_else(|| vec![F::infinity(); n]);

        for i in 0..n {
            assert!(
                lower[i] <= upper[i],
                "SLSQP lower bound exceeds upper bound"
            );
            assert!(
                param.get_scalar(i).is_finite(),
                "SLSQP initial parameters must be finite"
            );
            param
                .set_scalar(i, param.get_scalar(i).max(lower[i]).min(upper[i]));
        }
        let free: Vec<_> = (0..n).filter(|&i| lower[i] != upper[i]).collect();
        let nf = free.len();
        let (linear_eq, rhs_eq) = linear_block(data.equalities, n);
        let (linear_ineq, rhs_ineq) = linear_block(data.inequalities, n);
        let (nonlinear_eq, nonlinear_ineq) =
            P::Set::counts(problem.inner().constraints());
        let m = linear_eq
            .rows
            .checked_add(linear_ineq.rows)
            .and_then(|m| m.checked_add(nonlinear_eq))
            .and_then(|m| m.checked_add(nonlinear_ineq))
            .ok_or_else(|| invalid(ConstraintError::CountOverflow))?;
        let mut work = Work {
            free,
            lower,
            upper,
            linear_eq,
            rhs_eq,
            linear_ineq,
            rhs_ineq,
            nonlinear_eq,
            nonlinear_ineq,
            c: vec![F::zero(); m],
            a: Matrix::zeros(m, nf),
            g: vec![],
            factor: Factor::identity(nf),
            multipliers: vec![F::zero(); m],
            public_multipliers: vec![F::zero(); m],
            have_multipliers: false,
            penalties: vec![F::zero(); m],
            direction: vec![],
            derivative: F::zero(),
            inconsistent: false,
            resets: 1,
            last_change: None,
            last_step: None,
            converged: false,
            convergence: None,
            failure: None,
            stationarity: None,
            complementarity: None,
            scratch: Scratch::default(),
        };
        let mut gradient =
            self.gradient_buffer.take().unwrap_or_else(|| param.clone());
        let cost = problem.cost_and_gradient_into(&param, &mut gradient)?;
        assert_eq!(
            gradient.vec_len(),
            n,
            "SLSQP objective gradient length mismatch"
        );
        work.g = work.free.iter().map(|&i| gradient.get_scalar(i)).collect();
        work.c = work.values(problem, &param)?;
        work.a = work.jacobian(problem, &param)?;
        if work.failure.is_some()
            || !cost.is_finite()
            || (0..gradient.vec_len())
                .any(|i| !gradient.get_scalar(i).is_finite())
        {
            work.failure = Some(SlsqpFailure::NonFiniteEvaluation);
        } else {
            work.prepare(&param, self.accuracy, self.max_subproblem_iterations);
        }
        work.record_diagnostic_point(&param);
        state
            .replace(
                param,
                cost,
                gradient,
                ViolationReport::unscaled_l1_nonfinite(
                    work.reported_violation(),
                ),
            )
            .expect("SLSQP gradient dimensions were checked");
        state.select_current();
        self.work = Some(work);
        Ok(crate::SolverInit::Ready)
    }
    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        state: &mut SelectedFirstOrderState<V, F>,
    ) -> Result<crate::SolverStep<F>, ConstraintSolveError<P::Error>> {
        let work = self.work.as_mut().expect("SLSQP must be initialized");
        if work.failure.is_some() {
            work.record_diagnostic_point(state.param());
            return Ok(crate::SolverStep::stopped(
                Termination::numerical_failure(format!(
                    "SLSQP numerical failure: {:?}.",
                    work.failure
                )),
            ));
        }
        if work.free.is_empty() {
            // No step is possible, so disabled convergence leaves termination
            // to executor controls without attempting empty BFGS updates.
            return Ok(crate::SolverStep::completed());
        }
        let old_cost = state.current_record().unwrap().cost.unwrap();
        let merit = old_cost + work.weighted_violation();
        if !merit.is_finite() {
            work.failure = Some(SlsqpFailure::NonFiniteEvaluation);
            work.record_diagnostic_point(state.param());
            return Ok(crate::SolverStep::stopped(
                Termination::numerical_failure(format!(
                    "SLSQP numerical failure: {:?}.",
                    work.failure
                )),
            ));
        }
        let mut alpha = F::one();
        let mut accepted = None;
        let mut param = state.param().clone();
        for trial in 0..11 {
            for (j, &i) in work.free.iter().enumerate() {
                param.set_scalar(
                    i,
                    (state.param().get_scalar(i) + alpha * work.direction[j])
                        .max(work.lower[i])
                        .min(work.upper[i]),
                );
            }
            let cost = problem.cost(&param)?;
            let c = work.values(problem, &param)?;
            if cost.is_finite() && c.iter().all(|v| v.is_finite()) {
                let penalty = c
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        work.penalties[i]
                            * if i < work.meq() {
                                v.abs()
                            } else {
                                (-v).max(F::zero())
                            }
                    })
                    .sum::<F>();
                let change = cost + penalty - merit;
                if !change.is_finite() {
                    alpha = alpha * number(0.5);
                    continue;
                }
                if change <= alpha * work.derivative / number(10.0)
                    || trial == 10
                {
                    accepted = Some((param, cost, c));
                    break;
                }
                let scaled = alpha * work.derivative;
                alpha = alpha
                    * (scaled / (number::<F>(2.0) * (scaled - change)))
                        .max(number(0.1))
                        .min(F::one());
            } else {
                alpha = alpha * number(0.5);
            }
        }
        let Some((param, cost, c)) = accepted else {
            work.failure = Some(SlsqpFailure::LineSearchFailed);
            work.record_diagnostic_point(state.param());
            return Ok(crate::SolverStep::stopped(
                Termination::numerical_failure(format!(
                    "SLSQP numerical failure: {:?}.",
                    work.failure
                )),
            ));
        };
        let mut gradient =
            self.gradient_buffer.take().unwrap_or_else(|| param.clone());
        problem.gradient_into(&param, &mut gradient)?;
        assert_eq!(
            gradient.vec_len(),
            state.param().vec_len(),
            "SLSQP objective gradient length mismatch"
        );
        let a = work.jacobian(problem, &param)?;
        if work.failure.is_some()
            || (0..gradient.vec_len())
                .any(|i| !gradient.get_scalar(i).is_finite())
            || a.data.iter().any(|v| !v.is_finite())
        {
            work.failure = Some(SlsqpFailure::NonFiniteEvaluation);
            work.record_diagnostic_point(state.param());
            return Ok(crate::SolverStep::stopped(
                Termination::numerical_failure(format!(
                    "SLSQP numerical failure: {:?}.",
                    work.failure
                )),
            ));
        }
        work.scratch.y.resize(work.free.len(), F::zero());
        for (j, &i) in work.free.iter().enumerate() {
            let g = gradient.get_scalar(i);
            work.scratch.y[j] = work.lagrangian_component(g, &a, j)
                - work.lagrangian_component(work.g[j], &work.a, j);
            work.g[j] = g;
            // The accepted displacement replaces the exhausted search direction.
            work.direction[j] =
                param.get_scalar(i) - state.param().get_scalar(i);
        }
        work.c = c;
        work.a = a;
        work.last_change = Some((cost - old_cost).abs());
        let step_norm = norm(&work.direction);
        work.last_step = Some(step_norm);
        work.converged = !work.inconsistent
            && below(work.violation(), self.accuracy)
            && (below((cost - old_cost).abs(), self.accuracy)
                || below(step_norm, self.accuracy));
        work.convergence = work
            .change_convergence(self.accuracy, false)
            .map(StopEvidence::Report);
        if !work.converged
            && (work.factor.update(
                &work.direction,
                &mut work.scratch.y,
                &mut work.scratch.bs,
                &mut work.scratch.rank_one,
            ) || work.reset_factor(self.accuracy))
        {
            work.prepare(&param, self.accuracy, self.max_subproblem_iterations);
        }
        work.record_diagnostic_point(&param);
        let previous = state
            .replace_reusing(
                param,
                cost,
                gradient,
                ViolationReport::unscaled_l1_nonfinite(
                    work.reported_violation(),
                ),
            )
            .expect("SLSQP gradient dimensions were checked");
        self.gradient_buffer = previous;
        state.select_current();
        Ok(crate::SolverStep::completed())
    }
    fn check_convergence(
        &mut self,
        _: &Problem<P>,
        _state: &SelectedFirstOrderState<V, F>,
    ) -> Option<Termination<F>> {
        self.work
            .as_ref()
            .filter(|w| w.converged)
            .and_then(|w| w.convergence.as_ref())
            .map(StopEvidence::report)
    }
}
