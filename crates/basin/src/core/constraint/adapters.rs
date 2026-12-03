//! Explicit problem and local-search transformations.

use super::evaluation::{BoxOnly, BoxProblem, invalid};
use super::*;
use crate::Scalar;
use crate::core::inner::{InitialState, WarmStart};
use crate::core::problem::{
    CostFunction, Gradient, Hessian, HessianProduct, Jacobian, JacobianProduct,
    MiniBatchGradient, Problem, Residual, TransposeJacobianProduct,
};
use crate::core::solver::{Solver, SolverStep};
use crate::core::state::State;
use crate::core::termination::Termination;

/// A sampling domain used by algorithms whose local search can leave the box.
///
/// Sampling bounds do not declare mathematical constraints. Algorithms using
/// this capability may explore and accept points outside the sampling box.
pub trait SamplingBounds: CostFunction {
    /// Borrow both sampling endpoints, reporting missing data explicitly.
    fn sampling_bounds(
        &self,
    ) -> Result<(&Self::Param, &Self::Param), ConstraintError>;
    /// Borrow the lower endpoint after validating the sampling box.
    fn sampling_lower(&self) -> &Self::Param {
        self.sampling_bounds().expect("validated sampling bounds").0
    }
    /// Borrow the upper endpoint after validating the sampling box.
    fn sampling_upper(&self) -> &Self::Param {
        self.sampling_bounds().expect("validated sampling bounds").1
    }
}

impl<P: SamplingBounds + ?Sized> SamplingBounds for &P {
    fn sampling_bounds(
        &self,
    ) -> Result<(&Self::Param, &Self::Param), ConstraintError> {
        <P as SamplingBounds>::sampling_bounds(*self)
    }

    fn sampling_lower(&self) -> &Self::Param {
        <P as SamplingBounds>::sampling_lower(*self)
    }

    fn sampling_upper(&self) -> &Self::Param {
        <P as SamplingBounds>::sampling_upper(*self)
    }
}

/// Explicitly reinterpret a box-constrained objective's bounds as a sampling domain.
///
/// The objective and its derivatives are unchanged. Mathematical bounds are
/// removed, so local searches and accepted results may lie outside the box.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SamplingDomain<P> {
    problem: P,
}
impl<P> SamplingDomain<P> {
    /// Own the problem. Evaluation capabilities require a box-only declaration.
    pub fn new(problem: P) -> Self {
        Self { problem }
    }
    /// Borrow the original problem.
    pub fn inner(&self) -> &P {
        &self.problem
    }
    /// Recover the original problem.
    pub fn into_inner(self) -> P {
        self.problem
    }
}
impl<P> Constraints for SamplingDomain<P> {
    type Set = NoConstraints;
    fn constraints(&self) -> NoConstraints {
        NoConstraints::EMPTY
    }
}
impl<P, V> CostFunction for SamplingDomain<P>
where
    P: CostFunction<Param = V> + BoxProblem<Param = V>,
{
    type Param = V;
    type Output = P::Output;
    type Error = P::Error;
    fn cost(&self, x: &V) -> Result<Self::Output, Self::Error> {
        self.problem.cost(x)
    }
}
impl<P, V> SamplingBounds for SamplingDomain<P>
where
    P: CostFunction<Param = V> + BoxProblem<Param = V>,
{
    fn sampling_bounds(&self) -> Result<(&V, &V), ConstraintError> {
        self.problem.box_bounds()
    }
}
/// Explicitly run an unconstrained local solver on a box-constrained problem's objective.
///
/// Use this inside bounded CMA or DE injection when the outer algorithm repairs
/// the local result. This adapter permits exploratory and returned points outside
/// the box. It preserves callback errors and every evaluation category.
/// Robust least-squares solvers retain the loss function and residual scale.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RelaxedInner<I> {
    inner: I,
}
impl<I> RelaxedInner<I> {
    /// Select an unconstrained local relaxation explicitly.
    pub fn new(inner: I) -> Self {
        Self { inner }
    }
    /// Borrow the local solver.
    pub fn inner(&self) -> &I {
        &self.inner
    }
    /// Recover the local solver.
    pub fn into_inner(self) -> I {
        self.inner
    }
}

pub(crate) struct RelaxedProblem<'a, P> {
    pub(crate) problem: &'a P,
}
impl<P> Constraints for RelaxedProblem<'_, P> {
    type Set = NoConstraints;
    fn constraints(&self) -> NoConstraints {
        NoConstraints::EMPTY
    }
}
impl<P: CostFunction> CostFunction for RelaxedProblem<'_, P> {
    type Param = P::Param;
    type Output = P::Output;
    type Error = P::Error;
    fn cost(&self, x: &Self::Param) -> Result<Self::Output, Self::Error> {
        self.problem.cost(x)
    }
}
macro_rules! forward_derivatives {
    ($wrapper:ty,$($bound:tt)*)=>{
        impl<P> MiniBatchGradient for $wrapper where P:MiniBatchGradient,$($bound)* {
            type Gradient=P::Gradient;
            fn n_samples(&self)->usize{self.problem.n_samples()}
            fn batch_gradient(&self,x:&Self::Param,batch:&[usize])->Result<Self::Gradient,Self::Error>{self.problem.batch_gradient(x,batch)}
    fn batch_gradient_into(&self, x: &Self::Param, batch: &[usize], out: &mut Self::Gradient) -> Result<(), Self::Error> { self.problem.batch_gradient_into(x, batch, out) }
        }
        impl<P> Gradient for $wrapper where P:Gradient,$($bound)* {
            type Gradient=P::Gradient;
            fn gradient(&self,x:&Self::Param)->Result<Self::Gradient,Self::Error>{self.problem.gradient(x)}
    fn gradient_into(&self, x: &Self::Param, out: &mut Self::Gradient) -> Result<(), Self::Error> { self.problem.gradient_into(x, out) }
            fn cost_and_gradient(&self,x:&Self::Param)->Result<(Self::Output,Self::Gradient),Self::Error>{self.problem.cost_and_gradient(x)}
    fn cost_and_gradient_into(&self, x: &Self::Param, out: &mut Self::Gradient) -> Result<Self::Output, Self::Error> { self.problem.cost_and_gradient_into(x, out) }
        }
        impl<P> Hessian for $wrapper where P:Hessian,$($bound)* {
            type Hessian=P::Hessian;
            fn hessian(&self,x:&Self::Param)->Result<Self::Hessian,Self::Error>{self.problem.hessian(x)}
    fn hessian_into(&self, x: &Self::Param, out: &mut Self::Hessian) -> Result<(), Self::Error> { self.problem.hessian_into(x, out) }
            fn cost_and_gradient_and_hessian(&self,x:&Self::Param)->Result<(Self::Output,Self::Gradient,Self::Hessian),Self::Error>{self.problem.cost_and_gradient_and_hessian(x)}
    fn cost_and_gradient_and_hessian_into(&self, x: &Self::Param, grad: &mut Self::Gradient, hess: &mut Self::Hessian) -> Result<Self::Output, Self::Error> { self.problem.cost_and_gradient_and_hessian_into(x, grad, hess) }
        }
        impl<P> HessianProduct for $wrapper where P:HessianProduct,$($bound)* {
            fn hessian_product(&self,x:&Self::Param,v:&Self::Param)->Result<Self::Gradient,Self::Error>{self.problem.hessian_product(x,v)}
    fn hessian_product_into(&self, x: &Self::Param, v: &Self::Param, out: &mut Self::Gradient) -> Result<(), Self::Error> { self.problem.hessian_product_into(x, v, out) }
        }
    }
}
forward_derivatives!(RelaxedProblem<'_, P>,);
forward_derivatives!(SamplingDomain<P>,P:BoxProblem<Param=<P as CostFunction>::Param>,);
macro_rules! forward_residuals {
    ($wrapper:ty,$($bound:tt)*)=>{
        impl<P> Residual for $wrapper where P:Residual,$($bound)* {
            type Param=<P as Residual>::Param;type Output=P::Output;type Error=P::Error;
            fn residual(&self,x:&Self::Param)->Result<Self::Output,Self::Error>{self.problem.residual(x)}
            fn residual_into(&self,x:&Self::Param,out:&mut Self::Output)->Result<(),Self::Error>{self.problem.residual_into(x,out)}
        }
        impl<P> Jacobian for $wrapper where P:Jacobian,$($bound)* {
            type Jacobian=P::Jacobian;
            fn jacobian(&self,x:&Self::Param)->Result<Self::Jacobian,Self::Error>{self.problem.jacobian(x)}
    fn jacobian_into(&self, x: &Self::Param, out: &mut Self::Jacobian) -> Result<(), Self::Error> { self.problem.jacobian_into(x, out) }
            fn residual_and_jacobian(&self,x:&Self::Param)->Result<(Self::Output,Self::Jacobian),Self::Error>{self.problem.residual_and_jacobian(x)}
    fn residual_and_jacobian_into(&self, x: &Self::Param, res: &mut Self::Output, jac: &mut Self::Jacobian) -> Result<(), Self::Error> { self.problem.residual_and_jacobian_into(x, res, jac) }
        }
    }
}
forward_residuals!(RelaxedProblem<'_, P>,);
forward_residuals!(SamplingDomain<P>, P:BoxProblem<Param=<P as Residual>::Param>,);

macro_rules! forward_jacobian_products {
    ([$problem:ident $(, $generic:ident)*] $wrapper:ty, $($bound:tt)*) => {
        impl<$problem $(, $generic)*> JacobianProduct for $wrapper
        where
            $problem: JacobianProduct,
            $($bound)*
        {
            fn jacobian_product(
                &self,
                x: &Self::Param,
                v: &Self::Param,
            ) -> Result<Self::Output, Self::Error> {
                self.problem.jacobian_product(x, v)
            }

            fn jacobian_product_into(
                &self,
                x: &Self::Param,
                v: &Self::Param,
                out: &mut Self::Output,
            ) -> Result<(), Self::Error> {
                self.problem.jacobian_product_into(x, v, out)
            }
        }

        impl<$problem $(, $generic)*> TransposeJacobianProduct for $wrapper
        where
            $problem: TransposeJacobianProduct,
            $($bound)*
        {
            fn transpose_jacobian_product(
                &self,
                x: &Self::Param,
                v: &Self::Output,
            ) -> Result<Self::Param, Self::Error> {
                self.problem.transpose_jacobian_product(x, v)
            }

            fn transpose_jacobian_product_into(
                &self,
                x: &Self::Param,
                v: &Self::Output,
                out: &mut Self::Param,
            ) -> Result<(), Self::Error> {
                self.problem.transpose_jacobian_product_into(x, v, out)
            }
        }
    };
}
forward_jacobian_products!([P] RelaxedProblem<'_, P>,);
forward_jacobian_products!([P] SamplingDomain<P>, P: BoxProblem<Param = <P as Residual>::Param>,);
forward_jacobian_products!([P, C] Constrained<P, C>, C: ConstraintDescription,);

impl<I, V> InitialState<V> for RelaxedInner<I>
where
    I: InitialState<V>,
{
    type State = I::State;
    fn seed(&self, x: &V) -> Self::State {
        self.inner.seed(x)
    }
}
impl<I, V> WarmStart<V> for RelaxedInner<I> where I: WarmStart<V> {}
impl<I, V, F: Scalar> crate::solver::cma_inject::MemeticInner<V, F>
    for RelaxedInner<I>
where
    I: crate::solver::cma_inject::MemeticInner<V, F>,
{
    fn seed_scaled(&mut self, x: &V, sigma: F) -> Self::State {
        self.inner.seed_scaled(x, sigma)
    }
}

impl<P, S, I> Solver<P, S> for RelaxedInner<I>
where
    P: CostFunction,
    P: crate::Constraints,
    P::Set: BoxOnly<P::Param>,
    S: State,
    I: for<'a> Solver<RelaxedProblem<'a, P>, S, Error = P::Error>,
{
    type Error = ConstraintSolveError<P::Error>;
    fn init(&mut self, p: &mut Problem<P>, state: S) -> Result<S, Self::Error> {
        let mut view = Problem::new(RelaxedProblem { problem: p.inner() });
        *view.counts_mut() = *p.counts();
        let result = self.inner.init(&mut view, state);
        let counts = *view.counts();
        *p.counts_mut() = counts;
        result.map_err(ConstraintSolveError::Evaluation)
    }
    fn next_iter(
        &mut self,
        p: &mut Problem<P>,
        state: &mut S,
    ) -> Result<SolverStep<S::Float>, Self::Error> {
        let mut view = Problem::new(RelaxedProblem { problem: p.inner() });
        *view.counts_mut() = *p.counts();
        let result = self.inner.next_iter(&mut view, state);
        let counts = *view.counts();
        *p.counts_mut() = counts;
        result.map_err(ConstraintSolveError::Evaluation)
    }
    fn terminate(&self, state: &S) -> Option<Termination<S::Float>> {
        <I as Solver<RelaxedProblem<'_, P>, S>>::terminate(&self.inner, state)
    }
    fn reset_convergence(&mut self) {
        <I as Solver<RelaxedProblem<'_, P>, S>>::reset_convergence(
            &mut self.inner,
        )
    }
    fn should_check_iterate_change(&self) -> bool {
        <I as Solver<RelaxedProblem<'_, P>, S>>::should_check_iterate_change(
            &self.inner,
        )
    }
    fn check_convergence(
        &mut self,
        p: &Problem<P>,
        state: &S,
    ) -> Option<Termination<S::Float>> {
        let mut view = Problem::new(RelaxedProblem { problem: p.inner() });
        *view.counts_mut() = *p.counts();
        self.inner.check_convergence(&view, state)
    }
}

pub(crate) fn validate_sampling<P, V, F>(
    p: &P,
    n: Option<usize>,
) -> Result<(), ConstraintSolveError<P::Error>>
where
    P: SamplingBounds<Param = V, Output = F>,
    V: crate::VectorLen + std::ops::Index<usize, Output = F>,
    F: Scalar,
{
    let (lower, upper) = p.sampling_bounds().map_err(invalid)?;
    let n = n.unwrap_or_else(|| lower.vec_len());
    super::model::dimension(
        ConstraintBlock::Bounds,
        ConstraintAxis::Length,
        n,
        lower.vec_len(),
    )
    .map_err(invalid)?;
    super::model::dimension(
        ConstraintBlock::Bounds,
        ConstraintAxis::Length,
        n,
        upper.vec_len(),
    )
    .map_err(invalid)?;
    for i in 0..n {
        super::model::validate_bound(lower[i], BoundSide::Lower, i)
            .map_err(invalid)?;
        super::model::validate_bound(upper[i], BoundSide::Upper, i)
            .map_err(invalid)?;
        if lower[i] > upper[i] {
            return Err(invalid(ConstraintError::InvertedBounds {
                coordinate: i,
            }));
        }
        if !lower[i].is_finite() || !upper[i].is_finite() {
            return Err(invalid(ConstraintError::NonFiniteInterval {
                coordinate: i,
            }));
        }
    }
    Ok(())
}

/// Attach a canonical constraint set to an objective or residual problem.
///
/// Evaluation capabilities are forwarded without copying the problem data. The
/// supplied set is the complete declaration of the wrapped problem, replacing
/// any declaration on the inner problem. To combine constraint blocks, build
/// them in the same [`ConstraintSet`] value before wrapping the problem.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Constrained<P, C> {
    problem: P,
    constraints: C,
}
impl<P, C> Constrained<P, C>
where
    C: ConstraintDescription,
{
    /// Own the objective and its complete constraint declaration.
    pub fn new(problem: P, constraints: C) -> Self {
        Self {
            problem,
            constraints,
        }
    }
    /// Borrow the original problem.
    pub fn inner(&self) -> &P {
        &self.problem
    }
    /// Recover the problem and constraint set.
    pub fn into_parts(self) -> (P, C) {
        (self.problem, self.constraints)
    }
}
impl<P, C: ConstraintDescription> Constraints for Constrained<P, C> {
    type Set = C;
    fn constraints(&self) -> C::Borrowed<'_> {
        self.constraints.borrowed()
    }
}
impl<P, C> CostFunction for Constrained<P, C>
where
    P: CostFunction,
    C: ConstraintDescription,
{
    type Param = P::Param;
    type Output = P::Output;
    type Error = P::Error;
    fn cost(&self, x: &Self::Param) -> Result<Self::Output, Self::Error> {
        self.problem.cost(x)
    }
}
impl<P, C> Residual for Constrained<P, C>
where
    P: Residual,
    C: ConstraintDescription,
{
    type Param = P::Param;
    type Output = P::Output;
    type Error = P::Error;
    fn residual(&self, x: &Self::Param) -> Result<Self::Output, Self::Error> {
        self.problem.residual(x)
    }
    fn residual_into(
        &self,
        x: &Self::Param,
        out: &mut Self::Output,
    ) -> Result<(), Self::Error> {
        self.problem.residual_into(x, out)
    }
}
impl<P, C> Jacobian for Constrained<P, C>
where
    P: Jacobian,
    C: ConstraintDescription,
{
    type Jacobian = P::Jacobian;
    fn jacobian(&self, x: &Self::Param) -> Result<Self::Jacobian, Self::Error> {
        self.problem.jacobian(x)
    }
    fn jacobian_into(
        &self,
        x: &Self::Param,
        out: &mut Self::Jacobian,
    ) -> Result<(), Self::Error> {
        self.problem.jacobian_into(x, out)
    }
    fn residual_and_jacobian(
        &self,
        x: &Self::Param,
    ) -> Result<(Self::Output, Self::Jacobian), Self::Error> {
        self.problem.residual_and_jacobian(x)
    }
    fn residual_and_jacobian_into(
        &self,
        x: &Self::Param,
        res: &mut Self::Output,
        jac: &mut Self::Jacobian,
    ) -> Result<(), Self::Error> {
        self.problem.residual_and_jacobian_into(x, res, jac)
    }
}
macro_rules! constrained_values {
    ($cap:ident,$method:ident,$value:ident) => {
        impl<P, C> $cap for Constrained<P, C>
        where
            P: $cap,
            C: ConstraintDescription,
        {
            type Param = P::Param;
            type $value = P::$value;
            type Error = P::Error;
            fn $method(
                &self,
                x: &Self::Param,
            ) -> Result<Self::$value, ConstraintSolveError<Self::Error>> {
                self.problem.$method(x)
            }
        }
    };
}
constrained_values!(NonlinearEqualityValues, nonlinear_equalities, Values);
constrained_values!(NonlinearInequalityValues, nonlinear_inequalities, Values);
constrained_values!(ConstraintJacobian, constraint_jacobian, Jacobian);

impl<P, C> MiniBatchGradient for Constrained<P, C>
where
    P: MiniBatchGradient,
    C: ConstraintDescription,
{
    type Gradient = P::Gradient;
    fn n_samples(&self) -> usize {
        self.problem.n_samples()
    }
    fn batch_gradient(
        &self,
        x: &Self::Param,
        batch: &[usize],
    ) -> Result<Self::Gradient, Self::Error> {
        self.problem.batch_gradient(x, batch)
    }
    fn batch_gradient_into(
        &self,
        x: &Self::Param,
        batch: &[usize],
        out: &mut Self::Gradient,
    ) -> Result<(), Self::Error> {
        self.problem.batch_gradient_into(x, batch, out)
    }
}

impl<P, C> Gradient for Constrained<P, C>
where
    P: Gradient,
    C: ConstraintDescription,
{
    type Gradient = P::Gradient;
    fn gradient(&self, x: &Self::Param) -> Result<Self::Gradient, Self::Error> {
        self.problem.gradient(x)
    }
    fn gradient_into(
        &self,
        x: &Self::Param,
        out: &mut Self::Gradient,
    ) -> Result<(), Self::Error> {
        self.problem.gradient_into(x, out)
    }
    fn cost_and_gradient(
        &self,
        x: &Self::Param,
    ) -> Result<(Self::Output, Self::Gradient), Self::Error> {
        self.problem.cost_and_gradient(x)
    }
    fn cost_and_gradient_into(
        &self,
        x: &Self::Param,
        out: &mut Self::Gradient,
    ) -> Result<Self::Output, Self::Error> {
        self.problem.cost_and_gradient_into(x, out)
    }
}
impl<P, C> Hessian for Constrained<P, C>
where
    P: Hessian,
    C: ConstraintDescription,
{
    type Hessian = P::Hessian;
    fn hessian(&self, x: &Self::Param) -> Result<Self::Hessian, Self::Error> {
        self.problem.hessian(x)
    }
    fn hessian_into(
        &self,
        x: &Self::Param,
        out: &mut Self::Hessian,
    ) -> Result<(), Self::Error> {
        self.problem.hessian_into(x, out)
    }
    fn cost_and_gradient_and_hessian(
        &self,
        x: &Self::Param,
    ) -> Result<(Self::Output, Self::Gradient, Self::Hessian), Self::Error>
    {
        self.problem.cost_and_gradient_and_hessian(x)
    }
    fn cost_and_gradient_and_hessian_into(
        &self,
        x: &Self::Param,
        grad: &mut Self::Gradient,
        hess: &mut Self::Hessian,
    ) -> Result<Self::Output, Self::Error> {
        self.problem
            .cost_and_gradient_and_hessian_into(x, grad, hess)
    }
}
impl<P, C> HessianProduct for Constrained<P, C>
where
    P: HessianProduct,
    C: ConstraintDescription,
{
    fn hessian_product(
        &self,
        x: &Self::Param,
        v: &Self::Param,
    ) -> Result<Self::Gradient, Self::Error> {
        self.problem.hessian_product(x, v)
    }
    fn hessian_product_into(
        &self,
        x: &Self::Param,
        v: &Self::Param,
        out: &mut Self::Gradient,
    ) -> Result<(), Self::Error> {
        self.problem.hessian_product_into(x, v, out)
    }
}
impl<I: crate::NativeConvergenceDiagnostics> crate::NativeConvergenceDiagnostics
    for RelaxedInner<I>
{
    fn native_convergence_tests(&self) -> &[crate::NativeConvergenceTest] {
        self.inner.native_convergence_tests()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Products;

    impl Residual for Products {
        type Param = Vec<f64>;
        type Output = [f64; 2];
        type Error = &'static str;

        fn residual(
            &self,
            x: &Self::Param,
        ) -> Result<Self::Output, Self::Error> {
            Ok([x[0], 2.0 * x[0]])
        }
    }

    impl JacobianProduct for Products {
        fn jacobian_product(
            &self,
            _: &Self::Param,
            v: &Self::Param,
        ) -> Result<Self::Output, Self::Error> {
            self.residual(v)
        }

        fn jacobian_product_into(
            &self,
            x: &Self::Param,
            v: &Self::Param,
            out: &mut Self::Output,
        ) -> Result<(), Self::Error> {
            if x.is_empty() {
                return Err("product failed");
            }
            *out = self.jacobian_product(x, v)?;
            Ok(())
        }
    }

    impl TransposeJacobianProduct for Products {
        fn transpose_jacobian_product(
            &self,
            _: &Self::Param,
            v: &Self::Output,
        ) -> Result<Self::Param, Self::Error> {
            Ok(vec![v[0] + 2.0 * v[1]])
        }

        fn transpose_jacobian_product_into(
            &self,
            x: &Self::Param,
            v: &Self::Output,
            out: &mut Self::Param,
        ) -> Result<(), Self::Error> {
            if x.is_empty() {
                return Err("transpose product failed");
            }
            out[0] = v[0] + 2.0 * v[1];
            Ok(())
        }
    }

    fn check_products<P>(inner: P)
    where
        P: Residual<Param = Vec<f64>, Output = [f64; 2], Error = &'static str>
            + JacobianProduct
            + TransposeJacobianProduct,
    {
        let mut problem = Problem::new(inner);
        let x = vec![0.0];
        let v = vec![3.0];
        let u = [1.0, 2.0];
        assert_eq!(problem.jacobian_product(&x, &v), Ok([3.0, 6.0]));
        assert_eq!(problem.transpose_jacobian_product(&x, &u), Ok(vec![5.0]));

        let mut residual = [0.0; 2];
        let mut param = vec![0.0];
        problem
            .jacobian_product_into(&x, &v, &mut residual)
            .unwrap();
        problem
            .transpose_jacobian_product_into(&x, &u, &mut param)
            .unwrap();
        assert_eq!(residual, [3.0, 6.0]);
        assert_eq!(param, vec![5.0]);

        let invalid = Vec::new();
        assert_eq!(
            problem.jacobian_product_into(&invalid, &v, &mut residual),
            Err("product failed")
        );
        assert_eq!(
            problem.transpose_jacobian_product_into(&invalid, &u, &mut param),
            Err("transpose product failed")
        );
        let counts = problem.counts();
        assert_eq!(counts.jacobian_product_evals, 3);
        assert_eq!(counts.transpose_jacobian_product_evals, 3);
        assert_eq!(counts.total_work(), 6);
    }

    #[test]
    fn constraint_adapters_preserve_counted_jacobian_products() {
        let constrained = || {
            Constrained::new(
                Products,
                ConstraintSet::new().with_bounds(BoxBounds::new(
                    Some(vec![-1.0]),
                    Some(vec![1.0]),
                )),
            )
        };
        check_products(constrained());
        check_products(SamplingDomain::new(constrained()));
        check_products(RelaxedProblem {
            problem: &constrained(),
        });
    }
}
