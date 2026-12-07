//! Phase timings and allocation counts for small dense Basin workspaces.

mod kernels;
mod solvers;

use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt::Debug;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use basin::core::state::CountsMirror;
use basin::{EvalCounts, Solver, State, Stepper, TerminationCode, VectorIndex};

const COUNT_ALLOCATIONS: bool =
    option_env!("BASIN_SMALL_DENSE_ALLOCATIONS").is_some();
static REQUESTS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

struct Allocations;

#[global_allocator]
static ALLOCATOR: Allocations = Allocations;

fn charge(pointer: *mut u8, size: usize) {
    if COUNT_ALLOCATIONS && !pointer.is_null() {
        REQUESTS.fetch_add(1, Relaxed);
        BYTES.fetch_add(size, Relaxed);
    }
}

// SAFETY: Each operation delegates to the same System allocator with the
// caller's arguments. Counter updates cannot allocate or unwind.
unsafe impl GlobalAlloc for Allocations {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        charge(pointer, layout.size());
        pointer
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        charge(pointer, layout.size());
        pointer
    }
    unsafe fn realloc(
        &self,
        ptr: *mut u8,
        layout: Layout,
        size: usize,
    ) -> *mut u8 {
        let pointer = unsafe { System.realloc(ptr, layout, size) };
        charge(pointer, size);
        pointer
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Check,
    Measure,
    Profile,
}

struct Run {
    mode: Mode,
    filter: String,
}

impl Run {
    fn includes(&self, name: &str) -> bool {
        if self.mode == Mode::Profile {
            name == self.filter
        } else {
            name.contains(&self.filter)
        }
    }

    fn kernel(&self, name: &str, mut work: impl FnMut()) {
        if !self.includes(name) {
            return;
        }
        match self.mode {
            Mode::Check => work(),
            Mode::Measure => {
                let batch = 2048;
                for round in 0..=11 {
                    phase(name, "kernel", round, batch, || {
                        for _ in 0..batch {
                            work();
                        }
                    });
                }
            }
            Mode::Profile => repeat(|| {
                for _ in 0..512 {
                    work();
                }
            }),
        }
    }

    fn solver<P, S, So>(
        &self,
        name: &str,
        initialize: impl Fn() -> Stepper<P, S, So>,
    ) where
        S: State<Float = f64> + CountsMirror,
        So: Solver<P, S>,
        So::Error: Debug,
    {
        if !self.includes(name) {
            return;
        }
        match self.mode {
            Mode::Check => {}
            Mode::Measure => {
                let batch = 128;
                let mut runs = Vec::with_capacity(batch);
                for round in 0..=11 {
                    phase(name, "initialize", round, batch, || {
                        runs.extend((0..batch).map(|_| initialize()));
                    });
                    phase(name, "first", round, batch, || {
                        for run in &mut runs {
                            first_step(run);
                        }
                    });
                    phase(name, "remaining", round, batch, || {
                        for run in &mut runs {
                            finish(run);
                        }
                    });
                    phase(name, "drop", round, batch, || runs.clear());
                }
            }
            Mode::Profile => repeat(|| {
                for _ in 0..128 {
                    let mut run = initialize();
                    first_step(&mut run);
                    finish(&mut run);
                    black_box(run);
                }
            }),
        }
    }
}

fn phase(
    name: &str,
    phase: &str,
    round: usize,
    batch: usize,
    work: impl FnOnce(),
) {
    let (value, bytes) = if COUNT_ALLOCATIONS {
        let requests = REQUESTS.load(Relaxed);
        let bytes = BYTES.load(Relaxed);
        work();
        (
            (REQUESTS.load(Relaxed) - requests) as f64 / batch as f64,
            (BYTES.load(Relaxed) - bytes) as f64 / batch as f64,
        )
    } else {
        let start = Instant::now();
        work();
        (start.elapsed().as_nanos() as f64 / batch as f64, 0.0)
    };
    if round != 0 {
        println!("{name},{phase},{round},{value:.3},{bytes:.3}");
    }
}

fn repeat(mut work: impl FnMut()) {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(3) {
        work();
    }
}

#[inline(never)]
fn first_step<P, S: State + CountsMirror, So: Solver<P, S>>(
    run: &mut Stepper<P, S, So>,
) where
    So::Error: Debug,
{
    if run.finished().is_none() {
        black_box(run.step().unwrap());
    }
}

#[inline(never)]
fn finish<P, S: State + CountsMirror, So: Solver<P, S>>(
    run: &mut Stepper<P, S, So>,
) where
    So::Error: Debug,
{
    while run.finished().is_none() {
        black_box(run.step().unwrap());
    }
}

#[derive(Debug, PartialEq)]
struct Outcome<const N: usize> {
    point: [f64; N],
    cost: f64,
    iterations: u64,
    counts: EvalCounts,
    stop: TerminationCode,
    trajectory: u64,
}

fn audit<P, S, So, const N: usize>(
    name: &str,
    mut run: Stepper<P, S, So>,
) -> Outcome<N>
where
    S: State<Float = f64> + CountsMirror,
    S::Param: VectorIndex,
    So: Solver<P, S>,
    So::Error: Debug,
{
    let mut trajectory = DefaultHasher::new();
    loop {
        if let Some(record) = run.state().current_record() {
            for i in 0..N {
                record.param.get_scalar(i).to_bits().hash(&mut trajectory);
            }
            record.cost.map(f64::to_bits).hash(&mut trajectory);
        }
        run.iter().hash(&mut trajectory);
        if run.finished().is_some() {
            break;
        }
        run.step().unwrap();
    }
    let point = run.state().selected_record().expect("selected point");
    let outcome = Outcome {
        point: std::array::from_fn(|i| point.param.get_scalar(i)),
        cost: point.cost.expect("selected cost"),
        iterations: run.iter(),
        counts: *run.counts(),
        stop: run.finished().unwrap().termination.code(),
        trajectory: trajectory.finish(),
    };
    eprintln!("{name} {outcome:?}");
    outcome
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = match args.next().as_deref() {
        Some("--test" | "--check") | None => Mode::Check,
        Some("--profile") => Mode::Profile,
        Some("--bench") => Mode::Measure,
        Some(arg) => panic!("unknown mode {arg}"),
    };
    let filter = args.next().unwrap_or_default();
    assert!(
        mode != Mode::Profile || (!filter.is_empty() && !COUNT_ALLOCATIONS)
    );
    assert!(args.next().is_none(), "expected at most one case filter");
    let run = Run { mode, filter };
    if mode == Mode::Measure {
        let unit = if COUNT_ALLOCATIONS { "requests" } else { "ns" };
        println!("case,phase,round,{unit},bytes");
    }
    kernels::run(&run);
    solvers::run(&run);
}
