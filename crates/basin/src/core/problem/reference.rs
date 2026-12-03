//! Forward every callback so shared references preserve optional overrides.

use super::{
    CostFunction, Gradient, Hessian, HessianProduct, Jacobian, JacobianProduct,
    MiniBatchGradient, Residual, TransposeJacobianProduct,
};

impl<P: CostFunction + ?Sized> CostFunction for &P {
    type Param = P::Param;
    type Output = P::Output;
    type Error = P::Error;

    fn cost(&self, param: &Self::Param) -> Result<Self::Output, Self::Error> {
        <P as CostFunction>::cost(*self, param)
    }
}

impl<P: Gradient + ?Sized> Gradient for &P {
    type Gradient = P::Gradient;

    fn gradient(
        &self,
        param: &Self::Param,
    ) -> Result<Self::Gradient, Self::Error> {
        <P as Gradient>::gradient(*self, param)
    }

    fn gradient_into(
        &self,
        param: &Self::Param,
        out: &mut Self::Gradient,
    ) -> Result<(), Self::Error> {
        <P as Gradient>::gradient_into(*self, param, out)
    }

    fn cost_and_gradient(
        &self,
        param: &Self::Param,
    ) -> Result<(Self::Output, Self::Gradient), Self::Error> {
        <P as Gradient>::cost_and_gradient(*self, param)
    }

    fn cost_and_gradient_into(
        &self,
        param: &Self::Param,
        gradient: &mut Self::Gradient,
    ) -> Result<Self::Output, Self::Error> {
        <P as Gradient>::cost_and_gradient_into(*self, param, gradient)
    }
}

impl<P: MiniBatchGradient + ?Sized> MiniBatchGradient for &P {
    type Gradient = P::Gradient;

    fn n_samples(&self) -> usize {
        <P as MiniBatchGradient>::n_samples(*self)
    }

    fn batch_gradient(
        &self,
        param: &Self::Param,
        batch: &[usize],
    ) -> Result<Self::Gradient, Self::Error> {
        <P as MiniBatchGradient>::batch_gradient(*self, param, batch)
    }

    fn batch_gradient_into(
        &self,
        param: &Self::Param,
        batch: &[usize],
        out: &mut Self::Gradient,
    ) -> Result<(), Self::Error> {
        <P as MiniBatchGradient>::batch_gradient_into(*self, param, batch, out)
    }
}

impl<P: Residual + ?Sized> Residual for &P {
    type Param = P::Param;
    type Output = P::Output;
    type Error = P::Error;

    fn residual(
        &self,
        param: &Self::Param,
    ) -> Result<Self::Output, Self::Error> {
        <P as Residual>::residual(*self, param)
    }

    fn residual_into(
        &self,
        param: &Self::Param,
        out: &mut Self::Output,
    ) -> Result<(), Self::Error> {
        <P as Residual>::residual_into(*self, param, out)
    }
}

impl<P: Jacobian + ?Sized> Jacobian for &P {
    type Jacobian = P::Jacobian;

    fn jacobian(
        &self,
        param: &Self::Param,
    ) -> Result<Self::Jacobian, <Self as Residual>::Error> {
        <P as Jacobian>::jacobian(*self, param)
    }

    fn jacobian_into(
        &self,
        param: &Self::Param,
        out: &mut Self::Jacobian,
    ) -> Result<(), <Self as Residual>::Error> {
        <P as Jacobian>::jacobian_into(*self, param, out)
    }

    fn residual_and_jacobian(
        &self,
        param: &Self::Param,
    ) -> Result<
        (<Self as Residual>::Output, Self::Jacobian),
        <Self as Residual>::Error,
    > {
        <P as Jacobian>::residual_and_jacobian(*self, param)
    }

    fn residual_and_jacobian_into(
        &self,
        param: &Self::Param,
        residual: &mut <Self as Residual>::Output,
        jacobian: &mut Self::Jacobian,
    ) -> Result<(), <Self as Residual>::Error> {
        <P as Jacobian>::residual_and_jacobian_into(
            *self, param, residual, jacobian,
        )
    }
}

impl<P: Hessian + ?Sized> Hessian for &P {
    type Hessian = P::Hessian;

    fn hessian(
        &self,
        param: &Self::Param,
    ) -> Result<Self::Hessian, <Self as CostFunction>::Error> {
        <P as Hessian>::hessian(*self, param)
    }

    fn hessian_into(
        &self,
        param: &Self::Param,
        out: &mut Self::Hessian,
    ) -> Result<(), <Self as CostFunction>::Error> {
        <P as Hessian>::hessian_into(*self, param, out)
    }

    #[allow(clippy::type_complexity)]
    fn cost_and_gradient_and_hessian(
        &self,
        param: &Self::Param,
    ) -> Result<
        (
            <Self as CostFunction>::Output,
            <Self as Gradient>::Gradient,
            Self::Hessian,
        ),
        <Self as CostFunction>::Error,
    > {
        <P as Hessian>::cost_and_gradient_and_hessian(*self, param)
    }

    fn cost_and_gradient_and_hessian_into(
        &self,
        param: &Self::Param,
        gradient: &mut Self::Gradient,
        hessian: &mut Self::Hessian,
    ) -> Result<<Self as CostFunction>::Output, <Self as CostFunction>::Error>
    {
        <P as Hessian>::cost_and_gradient_and_hessian_into(
            *self, param, gradient, hessian,
        )
    }
}

impl<P: HessianProduct + ?Sized> HessianProduct for &P {
    fn hessian_product(
        &self,
        param: &Self::Param,
        v: &Self::Param,
    ) -> Result<<Self as Gradient>::Gradient, <Self as CostFunction>::Error>
    {
        <P as HessianProduct>::hessian_product(*self, param, v)
    }

    fn hessian_product_into(
        &self,
        param: &Self::Param,
        v: &Self::Param,
        out: &mut <Self as Gradient>::Gradient,
    ) -> Result<(), <Self as CostFunction>::Error> {
        <P as HessianProduct>::hessian_product_into(*self, param, v, out)
    }
}

impl<P: JacobianProduct + ?Sized> JacobianProduct for &P {
    fn jacobian_product(
        &self,
        x: &Self::Param,
        v: &Self::Param,
    ) -> Result<Self::Output, Self::Error> {
        <P as JacobianProduct>::jacobian_product(*self, x, v)
    }

    fn jacobian_product_into(
        &self,
        x: &Self::Param,
        v: &Self::Param,
        out: &mut Self::Output,
    ) -> Result<(), Self::Error> {
        <P as JacobianProduct>::jacobian_product_into(*self, x, v, out)
    }
}

impl<P: TransposeJacobianProduct + ?Sized> TransposeJacobianProduct for &P {
    fn transpose_jacobian_product(
        &self,
        x: &Self::Param,
        v: &Self::Output,
    ) -> Result<Self::Param, Self::Error> {
        <P as TransposeJacobianProduct>::transpose_jacobian_product(*self, x, v)
    }

    fn transpose_jacobian_product_into(
        &self,
        x: &Self::Param,
        v: &Self::Output,
        out: &mut Self::Param,
    ) -> Result<(), Self::Error> {
        <P as TransposeJacobianProduct>::transpose_jacobian_product_into(
            *self, x, v, out,
        )
    }
}
