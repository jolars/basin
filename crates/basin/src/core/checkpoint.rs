//! Solver-aware checkpoints for exact continuation.
//!
//! An exact checkpoint captures the solver, state, and authoritative
//! evaluation counters at one coherent iteration boundary. To save just the
//! state for a later warm start, use `StateSnapshotWriter`.
//!
//! On native targets, enable `checkpoint-postcard` for built-in
//! Postcard file readers and writers.
//!
//! [`Stepper::into_checkpoint`](crate::Stepper::into_checkpoint) consumes a
//! paused or cleanly stopped run without cloning or serialization. For a
//! completed run, use [`Executor::run_with_solver`](crate::Executor::run_with_solver)
//! followed by [`OptimizationResultWithSolver::into_checkpoint`](crate::OptimizationResultWithSolver::into_checkpoint).
//! Both extraction methods return `None` if initialization stopped before
//! the solver was ready to step. The returned state can seed a fresh run.

use crate::core::problem::EvalCounts;

/// An owned solver, state, and evaluation-counter snapshot.
///
/// Pass a restored checkpoint to
/// [`Executor::resume_from_checkpoint`](crate::Executor::resume_from_checkpoint)
/// to continue without calling [`Solver::init`](crate::Solver::init) again.
/// Owned extraction from [`Stepper`](crate::Stepper::into_checkpoint) or
/// [`OptimizationResultWithSolver`](crate::OptimizationResultWithSolver::into_checkpoint)
/// keeps the solver and state together with the authoritative counts and
/// requires neither `Clone` nor serialization. A checkpoint does not retain
/// the problem, top-level execution controls, or termination reason.
///
/// # Application-managed serialization
///
/// With the `serde` feature, serialize the checkpoint with a Serde codec of
/// your choice. Choose a codec that preserves all values your solver and state
/// can contain, including non-finite floats if applicable.
///
/// When storing the bytes, record and check the codec and its settings, the
/// format version, the exact Basin version, and the concrete solver and state
/// types, including the scalar and numerical backend. Check that the reader
/// uses compatible builds of the solver, state, and their dependencies. Use a
/// decoder that can reject malformed and trailing data. Basin's built-in
/// `read_checkpoint` checks its file format, Basin version, and concrete
/// solver and state type names before decoding the payload.
///
/// Supply the same problem, including any inputs that affect its evaluations,
/// and reapply the execution policy on resume.
/// Solvers can recreate disposable evaluation buffers after deserialization.
/// For example, a least-squares solver can call
/// [`Jacobian::jacobian`](crate::Jacobian::jacobian) while rebuilding a buffer
/// it would otherwise pass to [`Jacobian::jacobian_into`](crate::Jacobian::jacobian_into).
#[cfg_attr(
    feature = "serde",
    doc = r#"
This example uses `serde_json` as an application dependency and starts with
finite values.

```
use basin::{Checkpoint, CostFunction, Executor, NelderMead, SimplexProgress, State};
use std::convert::Infallible;

struct Sphere;
impl CostFunction for Sphere {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &Vec<f64>) -> Result<f64, Self::Error> {
        Ok(x.iter().map(|v| v * v).sum())
    }
}

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let mut stepper = Executor::from_start(Sphere, NelderMead::new(), vec![2.0, 1.0])
    .max_iter(10)
    .into_stepper()?;
stepper.step()?;
let checkpoint = stepper.into_checkpoint().unwrap();
assert_eq!(checkpoint.state().iter(), 1);

let bytes = serde_json::to_vec(&checkpoint)?;
let restored: Checkpoint<NelderMead<Vec<f64>>, SimplexProgress<Vec<f64>>> =
    serde_json::from_slice(&bytes)?;
assert_eq!(restored.state().iter(), 1);
let result = Executor::resume_from_checkpoint(Sphere, restored)
    .max_iter(10)
    .run()?;
assert_eq!(result.iter(), 10);
# Ok(())
# }
```
"#
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug)]
pub struct Checkpoint<So, S> {
    solver: So,
    state: S,
    counts: EvalCounts,
}

impl<So, S> Checkpoint<So, S> {
    /// Build a checkpoint from its complete parts.
    ///
    /// Callers constructing checkpoints manually are responsible for ensuring
    /// that all three parts describe the same iteration boundary.
    pub fn from_parts(solver: So, state: S, counts: EvalCounts) -> Self {
        Self {
            solver,
            state,
            counts,
        }
    }

    /// Solver snapshot carried by this checkpoint.
    pub fn solver(&self) -> &So {
        &self.solver
    }

    /// Mutable solver access, for reattaching execution policy that is not
    /// part of a serialized checkpoint.
    pub fn solver_mut(&mut self) -> &mut So {
        &mut self.solver
    }

    /// State snapshot carried by this checkpoint.
    pub fn state(&self) -> &S {
        &self.state
    }

    /// Authoritative evaluation counters at the snapshot boundary.
    pub fn counts(&self) -> &EvalCounts {
        &self.counts
    }

    /// Consume the checkpoint into `(solver, state, counts)`.
    pub fn into_parts(self) -> (So, S, EvalCounts) {
        (self.solver, self.state, self.counts)
    }
}

/// A destination for solver-aware checkpoints.
///
/// The callback is infallible so attaching a sink does not change a solver's
/// typed application error. Implementations must record or otherwise handle
/// persistence failures themselves.
pub trait CheckpointSink<So, S> {
    /// Save one coherent solver/state/counter snapshot.
    fn save(&mut self, solver: &So, state: &S, counts: &EvalCounts);

    /// Save a snapshot with the selection change published at this boundary.
    fn save_with_selection(
        &mut self,
        solver: &So,
        state: &S,
        counts: &EvalCounts,
        _change: Option<crate::SelectionChange>,
    ) {
        self.save(solver, state, counts);
    }
}

#[cfg(all(feature = "checkpoint-postcard", not(target_arch = "wasm32")))]
mod file {
    use std::any::type_name;
    use std::ffi::OsString;
    use std::fmt;
    use std::fs::{self, File};
    use std::io::{self, Write};
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, MutexGuard};

    use serde::Serialize;
    use serde::de::DeserializeOwned;

    use super::{Checkpoint, CheckpointSink, EvalCounts};

    const MAGIC: &[u8; 8] = b"BASINEX\0";
    const FORMAT_VERSION: u32 = 7;
    const PREFIX_LEN: usize = MAGIC.len() + 2 * size_of::<u32>();
    const MAX_HEADER_LEN: usize = 64 * 1024;

    #[derive(serde::Serialize, serde::Deserialize)]
    struct Header {
        basin_version: String,
        solver_type: String,
        state_type: String,
    }

    #[derive(serde::Serialize)]
    struct PayloadRef<'a, So, S> {
        solver: &'a So,
        state: &'a S,
        counts: EvalCounts,
    }

    #[derive(serde::Deserialize)]
    struct Payload<So, S> {
        solver: So,
        state: S,
        counts: EvalCounts,
    }

    fn invalid_data(message: impl Into<String>) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, message.into())
    }

    fn temporary_path(path: &Path) -> PathBuf {
        let mut temporary: OsString = path.as_os_str().to_owned();
        temporary.push(".tmp");
        temporary.into()
    }

    fn encode_checkpoint<So, S>(
        solver: &So,
        state: &S,
        counts: &EvalCounts,
    ) -> io::Result<Vec<u8>>
    where
        So: Serialize,
        S: Serialize,
    {
        let header = Header {
            basin_version: env!("CARGO_PKG_VERSION").to_owned(),
            solver_type: type_name::<So>().to_owned(),
            state_type: type_name::<S>().to_owned(),
        };
        let header =
            postcard::to_allocvec(&header).map_err(io::Error::other)?;
        if header.len() > MAX_HEADER_LEN {
            return Err(invalid_data("exact checkpoint header is too large"));
        }
        let header_len = u32::try_from(header.len()).map_err(|_| {
            invalid_data("exact checkpoint header is too large")
        })?;
        let payload = PayloadRef {
            solver,
            state,
            counts: *counts,
        };
        let payload =
            postcard::to_allocvec(&payload).map_err(io::Error::other)?;

        let mut bytes =
            Vec::with_capacity(PREFIX_LEN + header.len() + payload.len());
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&header_len.to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&payload);
        Ok(bytes)
    }

    fn decode_checkpoint_part<T: DeserializeOwned>(
        bytes: &[u8],
        part: &str,
    ) -> io::Result<T> {
        let (value, remaining) = postcard::take_from_bytes(bytes)
            .map_err(|error| invalid_data(error.to_string()))?;
        if !remaining.is_empty() {
            return Err(invalid_data(format!(
                "trailing data in exact checkpoint {part}"
            )));
        }
        Ok(value)
    }

    /// A recorded exact-checkpoint write failure.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct CheckpointWriteError {
        path: PathBuf,
        iteration: u64,
        kind: io::ErrorKind,
        message: String,
    }

    impl CheckpointWriteError {
        /// Destination whose write failed.
        pub fn path(&self) -> &Path {
            &self.path
        }

        /// Iteration represented by the attempted checkpoint.
        pub fn iteration(&self) -> u64 {
            self.iteration
        }

        /// Standard I/O error category.
        pub fn kind(&self) -> io::ErrorKind {
            self.kind
        }

        /// Original error message.
        ///
        /// Postcard reports custom Serde serialization errors without retaining
        /// their application-provided messages.
        pub fn message(&self) -> &str {
            &self.message
        }
    }

    impl fmt::Display for CheckpointWriteError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "failed to write exact checkpoint {} at iteration {}: {}",
                self.path.display(),
                self.iteration,
                self.message
            )
        }
    }

    impl std::error::Error for CheckpointWriteError {}

    #[derive(Debug, Default)]
    struct StatusInner {
        last_successful_iter: Option<u64>,
        failure_count: u64,
        last_error: Option<CheckpointWriteError>,
    }

    /// Shared health information for a [`CheckpointWriter`].
    ///
    /// Clone this handle before moving the writer into an executor to inspect
    /// checkpoint health from another thread or after the run completes.
    #[derive(Clone, Debug, Default)]
    pub struct CheckpointStatus {
        inner: Arc<Mutex<StatusInner>>,
    }

    impl CheckpointStatus {
        fn lock(&self) -> MutexGuard<'_, StatusInner> {
            self.inner.lock().unwrap_or_else(|err| err.into_inner())
        }

        /// Most recent iteration written successfully, if any.
        pub fn last_successful_iter(&self) -> Option<u64> {
            self.lock().last_successful_iter
        }

        /// Number of writes that have failed.
        pub fn failure_count(&self) -> u64 {
            self.lock().failure_count
        }

        /// Most recent write failure, if any.
        pub fn last_error(&self) -> Option<CheckpointWriteError> {
            self.lock().last_error.clone()
        }

        fn record_success(&self, iteration: u64) {
            self.lock().last_successful_iter = Some(iteration);
        }

        fn record_failure(&self, error: CheckpointWriteError) {
            let mut status = self.lock();
            status.failure_count = status.failure_count.saturating_add(1);
            status.last_error = Some(error);
        }
    }

    /// Solver-aware exact-checkpoint file writer.
    ///
    /// Available on native targets with `checkpoint-postcard`.
    ///
    /// Attach with [`Executor::checkpoint_with`](crate::Executor::checkpoint_with).
    /// Writes use a temporary sibling and atomic rename. Failures are reported
    /// to stderr and through [`status`](Self::status), but do not stop the run.
    /// Read the result with [`read_checkpoint`] and pass it to
    /// [`Executor::resume_from_checkpoint`](crate::Executor::resume_from_checkpoint).
    ///
    /// Writes format version 7 with postcard-encoded metadata and payload,
    /// including the evaluation counts for nonlinear constraints.
    /// The file records the exact Basin version and the solver and state types.
    #[derive(Clone, Debug)]
    pub struct CheckpointWriter {
        path: PathBuf,
        status: CheckpointStatus,
    }

    impl CheckpointWriter {
        /// Write exact checkpoints to `path`.
        pub fn new(path: impl Into<PathBuf>) -> Self {
            Self {
                path: path.into(),
                status: CheckpointStatus::default(),
            }
        }

        /// Cloneable status handle for observing write health.
        pub fn status(&self) -> CheckpointStatus {
            self.status.clone()
        }

        fn write<So, S>(
            &self,
            solver: &So,
            state: &S,
            counts: &EvalCounts,
        ) -> io::Result<()>
        where
            So: Serialize,
            S: Serialize,
        {
            let bytes = encode_checkpoint(solver, state, counts)?;
            let temporary = temporary_path(&self.path);
            let write_result = (|| {
                let mut file = File::create(&temporary)?;
                file.write_all(&bytes)?;
                file.sync_all()?;
                fs::rename(&temporary, &self.path)?;
                #[cfg(unix)]
                {
                    let parent = self
                        .path
                        .parent()
                        .filter(|path| !path.as_os_str().is_empty())
                        .unwrap_or_else(|| Path::new("."));
                    File::open(parent)?.sync_all()?;
                }
                Ok(())
            })();
            if write_result.is_err() {
                let _ = fs::remove_file(temporary);
            }
            write_result
        }
    }

    impl<So, S> CheckpointSink<So, S> for CheckpointWriter
    where
        So: Serialize,
        S: Serialize + crate::core::state::State,
    {
        fn save(&mut self, solver: &So, state: &S, counts: &EvalCounts) {
            let iteration = state.iter();
            match self.write(solver, state, counts) {
                Ok(()) => self.status.record_success(iteration),
                Err(error) => {
                    let error = CheckpointWriteError {
                        path: self.path.clone(),
                        iteration,
                        kind: error.kind(),
                        message: error.to_string(),
                    };
                    eprintln!("CheckpointWriter: {error}");
                    self.status.record_failure(error);
                }
            }
        }
    }

    /// Read and validate an exact checkpoint.
    ///
    /// The format, exact Basin version, and concrete solver/state type names
    /// must match before the payload is deserialized.
    /// Reads only postcard format version 7 without modifying the file.
    /// Unsupported formats, mismatched metadata, malformed data, and trailing
    /// bytes return [`io::ErrorKind::InvalidData`].
    ///
    /// See the [migration guide](https://basin.rs/guide/migrating-to-v4/#existing-files)
    /// for using files from older versions of Basin.
    pub fn read_checkpoint<So, S>(
        path: impl AsRef<Path>,
    ) -> io::Result<Checkpoint<So, S>>
    where
        So: DeserializeOwned,
        S: DeserializeOwned,
    {
        let bytes = fs::read(path)?;
        if bytes.len() < PREFIX_LEN {
            return Err(invalid_data("truncated exact checkpoint prefix"));
        }
        if &bytes[..MAGIC.len()] != MAGIC {
            return Err(invalid_data("invalid exact checkpoint magic"));
        }

        let version_start = MAGIC.len();
        let version_end = version_start + size_of::<u32>();
        let format_version = u32::from_le_bytes(
            bytes[version_start..version_end]
                .try_into()
                .expect("version slice has fixed length"),
        );
        if format_version != FORMAT_VERSION {
            return Err(invalid_data(format!(
                "unsupported exact checkpoint format version {format_version}; expected {FORMAT_VERSION}"
            )));
        }

        let header_len = u32::from_le_bytes(
            bytes[version_end..PREFIX_LEN]
                .try_into()
                .expect("header-length slice has fixed length"),
        ) as usize;
        if header_len > MAX_HEADER_LEN {
            return Err(invalid_data("exact checkpoint header is too large"));
        }
        let header_end = PREFIX_LEN
            .checked_add(header_len)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| invalid_data("truncated exact checkpoint header"))?;
        let header: Header =
            decode_checkpoint_part(&bytes[PREFIX_LEN..header_end], "header")?;
        if header.basin_version != env!("CARGO_PKG_VERSION") {
            return Err(invalid_data(format!(
                "exact checkpoint was written by Basin {}; expected {}",
                header.basin_version,
                env!("CARGO_PKG_VERSION")
            )));
        }
        if header.solver_type != type_name::<So>() {
            return Err(invalid_data(format!(
                "exact checkpoint solver type is {}; expected {}",
                header.solver_type,
                type_name::<So>()
            )));
        }
        if header.state_type != type_name::<S>() {
            return Err(invalid_data(format!(
                "exact checkpoint state type is {}; expected {}",
                header.state_type,
                type_name::<S>()
            )));
        }

        let payload_bytes = &bytes[header_end..];
        if payload_bytes.is_empty() {
            return Err(invalid_data("missing exact checkpoint payload"));
        }
        let payload: Payload<So, S> =
            decode_checkpoint_part(payload_bytes, "payload")?;
        Ok(Checkpoint::from_parts(
            payload.solver,
            payload.state,
            payload.counts,
        ))
    }
}

#[cfg(all(feature = "checkpoint-postcard", not(target_arch = "wasm32")))]
pub use file::{
    CheckpointStatus, CheckpointWriteError, CheckpointWriter, read_checkpoint,
};
