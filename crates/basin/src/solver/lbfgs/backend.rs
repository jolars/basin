//! Backend-agnostic slice views over the parameter vector.
//!
//! L-BFGS-B's inner numerics (cauchy, subsm, formk, compact-form
//! helpers) operate on `&[F]`/`&mut [F]` for the solver's scalar
//! `F: Scalar`. To stay generic over the user-chosen parameter backend
//! (`Vec<F>`, nalgebra `DVector<F>`, faer `Col<F>`, ndarray
//! `Array1<F>`), the top-level solver views each vector as a
//! contiguous `F` slice at iteration boundaries. The two tiny traits
//! below capture that view and allow custom contiguous backends.
//!
//! The trait carries an `F = f64` default so existing call sites
//! resolve unchanged.

use crate::core::math::{Scalar, try_update_and_dot};

/// Read-only view of a parameter vector as a contiguous `&[F]`.
pub trait AsFloatSlice<F = f64> {
    /// Borrow the underlying storage as a contiguous slice.
    fn as_float_slice(&self) -> &[F];
}

/// Mutable companion to [`AsFloatSlice`].
pub trait AsFloatSliceMut<F = f64>: AsFloatSlice<F> {
    /// Borrow the underlying storage as a contiguous mutable slice.
    fn as_float_slice_mut(&mut self) -> &mut [F];

    /// Attempt a scaled update followed by the backend's `next.dot(self)`.
    /// Subtract the scaled update when `SUBTRACT` is true. Returning `None`
    /// leaves `self` intact so the caller can perform both operations.
    #[doc(hidden)]
    fn try_update_and_dot<const SUBTRACT: bool>(
        &mut self,
        _scalar: F,
        _update: &[F],
        _next: &Self,
    ) -> Option<F>
    where
        Self: Sized,
        F: Scalar,
    {
        None
    }
}

impl<F> AsFloatSlice<F> for &[F] {
    fn as_float_slice(&self) -> &[F] {
        self
    }
}

impl<F> AsFloatSlice<F> for Vec<F> {
    fn as_float_slice(&self) -> &[F] {
        self.as_slice()
    }
}
impl<F> AsFloatSliceMut<F> for Vec<F> {
    fn as_float_slice_mut(&mut self) -> &mut [F] {
        self.as_mut_slice()
    }

    fn try_update_and_dot<const SUBTRACT: bool>(
        &mut self,
        scalar: F,
        update: &[F],
        next: &Self,
    ) -> Option<F>
    where
        F: Scalar,
    {
        try_update_and_dot::<F, SUBTRACT>(self, scalar, update, next)
    }
}

impl<F, const N: usize> AsFloatSlice<F> for [F; N] {
    fn as_float_slice(&self) -> &[F] {
        self
    }
}

impl<F, const N: usize> AsFloatSliceMut<F> for [F; N] {
    fn as_float_slice_mut(&mut self) -> &mut [F] {
        self
    }
}

#[cfg(feature = "nalgebra_all")]
mod nalgebra_slices {
    use super::*;
    crate::backend_macros::nalgebra_versions!(
        nalgebra,
        nalgebra_sparse,
        nalgebra_lapack,
        {
            use super::{AsFloatSlice, AsFloatSliceMut};
            impl<F: nalgebra::Scalar, const N: usize> AsFloatSlice<F>
                for nalgebra::SVector<F, N>
            {
                fn as_float_slice(&self) -> &[F] {
                    self.as_slice()
                }
            }
            impl<F: nalgebra::Scalar, const N: usize> AsFloatSliceMut<F>
                for nalgebra::SVector<F, N>
            {
                fn as_float_slice_mut(&mut self) -> &mut [F] {
                    self.as_mut_slice()
                }
            }
            impl<F: nalgebra::Scalar> AsFloatSlice<F> for nalgebra::DVector<F> {
                fn as_float_slice(&self) -> &[F] {
                    self.as_slice()
                }
            }
            impl<F: nalgebra::Scalar> AsFloatSliceMut<F> for nalgebra::DVector<F> {
                fn as_float_slice_mut(&mut self) -> &mut [F] {
                    self.as_mut_slice()
                }
            }
        }
    );
}

#[cfg(feature = "faer_all")]
mod faer_slices {
    use super::*;
    crate::backend_macros::faer_versions!(faer, faer_traits, {
        use super::{AsFloatSlice, AsFloatSliceMut};
        impl<F: faer_traits::ComplexField> AsFloatSlice<F> for faer::Col<F> {
            fn as_float_slice(&self) -> &[F] {
                self.try_as_col_major()
                    .expect("faer::Col<F> backing storage must be col-major contiguous")
                    .as_slice()
            }
        }
        impl<F: faer_traits::ComplexField> AsFloatSliceMut<F> for faer::Col<F> {
            fn as_float_slice_mut(&mut self) -> &mut [F] {
                self.try_as_col_major_mut()
                    .expect("faer::Col<F> backing storage must be col-major contiguous")
                    .as_slice_mut()
            }
        }
    });
}

#[cfg(feature = "ndarray_all")]
mod ndarray_slices {
    use super::*;
    crate::backend_macros::ndarray_versions!(ndarray, {
        use super::{AsFloatSlice, AsFloatSliceMut};
        impl<F> AsFloatSlice<F> for ndarray::Array1<F> {
            fn as_float_slice(&self) -> &[F] {
                self.as_slice().expect("Array1 is contiguous")
            }
        }
        impl<F> AsFloatSliceMut<F> for ndarray::Array1<F> {
            fn as_float_slice_mut(&mut self) -> &mut [F] {
                self.as_slice_mut().expect("Array1 is contiguous")
            }
        }
    });
}
