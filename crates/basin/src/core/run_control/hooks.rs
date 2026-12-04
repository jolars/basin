use crate::{ApplicationStop, CheckpointSink, ObserveSolver, State};
use std::marker::PhantomData;

/// Hook storage that permits ownership transfer when the rest of the run is `Send`.
pub struct SendHooks;

/// Hook storage that accepts thread-local captures such as `Rc`.
pub struct LocalHooks;

/// Hook storage for callbacks that borrow data for the lifetime of a run.
///
/// Use [`Executor::into_scoped`](crate::Executor::into_scoped) or
/// [`RunControl::into_scoped`](crate::RunControl::into_scoped) to select it.
pub struct ScopedHooks<'scope>(PhantomData<&'scope ()>);

/// Selects the callback storage used by an executor and its run controls.
///
/// Use this bound on the hook mode parameter of wrappers that support
/// [`SendHooks`], [`LocalHooks`], and [`ScopedHooks`]. To require thread transfer, bound
/// the complete wrapped type by [`Send`].
pub trait HookMode: sealed::Sealed {
    #[doc(hidden)]
    type Stop<S: State>: StopHook<S> + ?Sized;
    #[doc(hidden)]
    type SolverStop<S: State, So>: FnMut(&S, &So) -> Option<ApplicationStop>
        + ?Sized;
    #[doc(hidden)]
    type Observer<S: State, So>: ObserveSolver<S, So> + ?Sized;
    #[doc(hidden)]
    type Sink<S: State, So>: CheckpointSink<So, S> + ?Sized;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::SendHooks {}
    impl Sealed for super::LocalHooks {}
    impl Sealed for super::ScopedHooks<'_> {}
}

#[doc(hidden)]
pub trait StoreStop<S: State, T>: HookMode {
    fn store_stop(hook: T) -> Box<Self::Stop<S>>;
}

#[doc(hidden)]
pub trait StoreSolverStop<S: State, So, T>: HookMode {
    fn store_solver_stop(hook: T) -> Box<Self::SolverStop<S, So>>;
}

#[doc(hidden)]
pub trait StoreObserver<S: State, So, T>: HookMode {
    fn store_observer(hook: T) -> Box<Self::Observer<S, So>>;
}

#[doc(hidden)]
pub trait StoreSink<S: State, So, T>: HookMode {
    fn store_sink(hook: T) -> Box<Self::Sink<S, So>>;
}

macro_rules! storage {
    ($mode:ident $(<$scope:lifetime>)?, $lifetime:lifetime $(, $send:ident)?) => {
        impl $(<$scope>)? HookMode for $mode $(<$scope>)? {
            type Stop<S: State> = dyn StopHook<S> + $lifetime $(+ $send)?;
            type SolverStop<S: State, So> = dyn FnMut(&S, &So) -> Option<ApplicationStop> + $lifetime $(+ $send)?;
            type Observer<S: State, So> = dyn ObserveSolver<S, So> + $lifetime $(+ $send)?;
            type Sink<S: State, So> = dyn CheckpointSink<So, S> + $lifetime $(+ $send)?;
        }

        impl<$($scope,)? S: State, T: StopHook<S> + $lifetime $(+ $send)?>
            StoreStop<S, T> for $mode $(<$scope>)?
        {
            fn store_stop(hook: T) -> Box<Self::Stop<S>> {
                Box::new(hook)
            }
        }

        impl<$($scope,)? S: State, So, T: FnMut(&S, &So) -> Option<ApplicationStop> + $lifetime $(+ $send)?>
            StoreSolverStop<S, So, T> for $mode $(<$scope>)?
        {
            fn store_solver_stop(hook: T) -> Box<Self::SolverStop<S, So>> {
                Box::new(hook)
            }
        }

        impl<$($scope,)? S: State, So, T: ObserveSolver<S, So> + $lifetime $(+ $send)?>
            StoreObserver<S, So, T> for $mode $(<$scope>)?
        {
            fn store_observer(hook: T) -> Box<Self::Observer<S, So>> {
                Box::new(hook)
            }
        }

        impl<$($scope,)? S: State, So, T: CheckpointSink<So, S> + $lifetime $(+ $send)?>
            StoreSink<S, So, T> for $mode $(<$scope>)?
        {
            fn store_sink(hook: T) -> Box<Self::Sink<S, So>> {
                Box::new(hook)
            }
        }
    };
}

storage!(SendHooks, 'static, Send);
storage!(LocalHooks, 'static);
storage!(ScopedHooks<'scope>, 'scope);

#[doc(hidden)]
pub trait StopHook<S> {
    fn reset(&mut self) {}
    fn check(&mut self, state: &S) -> Option<ApplicationStop>;
}

#[doc(hidden)]
pub struct StopCallback<C>(pub(crate) C);

impl<S, C: FnMut(&S) -> Option<ApplicationStop>> StopHook<S>
    for StopCallback<C>
{
    fn check(&mut self, state: &S) -> Option<ApplicationStop> {
        (self.0)(state)
    }
}

#[doc(hidden)]
pub struct StopFactory<M, C> {
    make: M,
    current: Option<C>,
}

impl<M, C> StopFactory<M, C> {
    pub(crate) fn new(make: M) -> Self {
        Self {
            make,
            current: None,
        }
    }
}

impl<S, M, C> StopHook<S> for StopFactory<M, C>
where
    M: FnMut() -> C,
    C: FnMut(&S) -> Option<ApplicationStop>,
{
    fn reset(&mut self) {
        self.current = Some((self.make)());
    }

    fn check(&mut self, state: &S) -> Option<ApplicationStop> {
        self.current.get_or_insert_with(&mut self.make)(state)
    }
}
