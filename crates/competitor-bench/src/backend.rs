//! Owned dense vectors used by the published benchmark adapters.

use basin::solver::lbfgs::{AsFloatSlice, AsFloatSliceMut};

#[derive(Clone, Copy)]
pub enum Backend {
    Vec,
    Nalgebra,
    Ndarray,
    Faer,
}

impl Backend {
    pub const ALL: [Self; 4] =
        [Self::Vec, Self::Nalgebra, Self::Ndarray, Self::Faer];

    pub fn name(self) -> &'static str {
        match self {
            Self::Vec => "vec",
            Self::Nalgebra => "nalgebra",
            Self::Ndarray => "ndarray",
            Self::Faer => "faer",
        }
    }
}

pub trait BenchVector: Clone {
    fn from_values(values: Vec<f64>) -> Self;
    fn zeros(len: usize) -> Self;
    fn values(&self) -> &[f64];
    fn values_mut(&mut self) -> &mut [f64];
}

macro_rules! basin_vector {
    ($vector:ty, $from_vec:expr, $zeros:expr) => {
        impl BenchVector for $vector {
            fn from_values(values: Vec<f64>) -> Self {
                ($from_vec)(values)
            }
            fn zeros(len: usize) -> Self {
                ($zeros)(len)
            }
            fn values(&self) -> &[f64] {
                self.as_float_slice()
            }
            fn values_mut(&mut self) -> &mut [f64] {
                self.as_float_slice_mut()
            }
        }
    };
}

basin_vector!(Vec<f64>, std::convert::identity, |len| vec![0.0; len]);
basin_vector!(
    nalgebra_latest::DVector<f64>,
    nalgebra_latest::DVector::from_vec,
    nalgebra_latest::DVector::zeros
);
basin_vector!(
    nalgebra::DVector<f64>,
    nalgebra::DVector::from_vec,
    nalgebra::DVector::zeros
);
basin_vector!(
    ndarray::Array1<f64>,
    ndarray::Array1::from_vec,
    ndarray::Array1::zeros
);
basin_vector!(
    faer::Col<f64>,
    |values: Vec<f64>| faer::Col::from_fn(values.len(), |i| values[i]),
    faer::Col::zeros
);

impl BenchVector for ndarray_reference::Array1<f64> {
    fn from_values(values: Vec<f64>) -> Self {
        Self::from_vec(values)
    }
    fn zeros(len: usize) -> Self {
        Self::zeros(len)
    }
    fn values(&self) -> &[f64] {
        self.as_slice().unwrap()
    }
    fn values_mut(&mut self) -> &mut [f64] {
        self.as_slice_mut().unwrap()
    }
}

// argmin-math represents a faer parameter as an n × 1 matrix.
impl BenchVector for faer_reference::Mat<f64> {
    fn from_values(values: Vec<f64>) -> Self {
        Self::from_fn(values.len(), 1, |i, _| values[i])
    }
    fn zeros(len: usize) -> Self {
        Self::zeros(len, 1)
    }
    fn values(&self) -> &[f64] {
        self.col_as_slice(0)
    }
    fn values_mut(&mut self) -> &mut [f64] {
        self.col_as_slice_mut(0)
    }
}

#[macro_export]
macro_rules! with_basin_backend {
    ($backend:expr, $vector:ident => $run:expr) => {{
        use $crate::backend::Backend;
        match $backend {
            Backend::Vec => {
                type $vector = Vec<f64>;
                $run
            }
            Backend::Nalgebra => {
                type $vector = nalgebra_latest::DVector<f64>;
                $run
            }
            Backend::Ndarray => {
                type $vector = ndarray::Array1<f64>;
                $run
            }
            Backend::Faer => {
                type $vector = faer::Col<f64>;
                $run
            }
        }
    }};
}

#[macro_export]
macro_rules! with_argmin_backend {
    ($backend:expr, $vector:ident => $run:expr) => {{
        use $crate::backend::Backend;
        match $backend {
            Backend::Vec => {
                type $vector = Vec<f64>;
                $run
            }
            Backend::Nalgebra => {
                type $vector = nalgebra::DVector<f64>;
                $run
            }
            Backend::Ndarray => {
                type $vector = ndarray_reference::Array1<f64>;
                $run
            }
            Backend::Faer => {
                type $vector = faer_reference::Mat<f64>;
                $run
            }
        }
    }};
}
