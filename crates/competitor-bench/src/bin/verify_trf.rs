//! Verify and time native bounded least-squares solves through their Rust APIs.

use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::process::{Command, ExitCode};
use std::time::Instant;

use serde::Serialize;

#[path = "support/trf_fit.rs"]
mod trf_fit;

use trf_fit::{BasinFit, Case, MpFit, Run};

const SAMPLES: usize = 25;

#[derive(Serialize)]
struct Timing {
    median_us: f64,
    p25_us: f64,
    p75_us: f64,
}

#[derive(Serialize)]
struct Measurement {
    #[serde(flatten)]
    run: Run,
    meets_target: bool,
    timing: Option<Timing>,
}

impl Measurement {
    fn new(run: Run, timing: Option<Timing>) -> Self {
        Self {
            meets_target: run.meets_target(),
            run,
            timing,
        }
    }
}

#[derive(Serialize)]
struct Comparison {
    name: &'static str,
    reference_rss: f64,
    results: [Measurement; 2],
}

fn time_batch(solve: &mut impl FnMut(), count: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..count {
        solve();
    }
    start.elapsed().as_secs_f64() * 1e6 / count as f64
}

fn batch_size(solve: &mut impl FnMut()) -> usize {
    let estimate_us = time_batch(solve, 32);
    (10_000.0 / estimate_us).ceil().clamp(1.0, 100_000.0) as usize
}

fn measure(case: &Case) -> [Timing; 2] {
    let mut basin = || {
        let _ = black_box(BasinFit::solve(black_box(case), None));
    };
    let mut rmpfit = || {
        let _ = black_box(MpFit::<false>::solve(black_box(case), None));
    };
    for _ in 0..5 {
        basin();
        rmpfit();
    }
    let basin_batch = batch_size(&mut basin);
    let rmpfit_batch = batch_size(&mut rmpfit);
    let mut samples = [[0.0; SAMPLES]; 2];
    for i in 0..SAMPLES {
        if i % 2 == 0 {
            samples[0][i] = time_batch(&mut basin, basin_batch);
            samples[1][i] = time_batch(&mut rmpfit, rmpfit_batch);
        } else {
            samples[1][i] = time_batch(&mut rmpfit, rmpfit_batch);
            samples[0][i] = time_batch(&mut basin, basin_batch);
        }
    }
    samples.map(|mut times| {
        times.sort_unstable_by(f64::total_cmp);
        Timing {
            median_us: times[SAMPLES / 2],
            p25_us: times[SAMPLES / 4],
            p75_us: times[3 * SAMPLES / 4],
        }
    })
}

fn command_output(
    command: &str,
    args: &[&str],
) -> Result<String, Box<dyn Error>> {
    let output = Command::new(command).args(args).output()?;
    if !output.status.success() {
        return Err(format!("{command} {} failed", args.join(" ")).into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

fn locked_version(package: &str) -> &'static str {
    include_str!("../../../../Cargo.lock")
        .split("[[package]]")
        .find_map(|entry| {
            let version = entry.strip_prefix(&format!(
                "\nname = \"{package}\"\nversion = \""
            ))?;
            version.split('"').next()
        })
        .expect("benchmark dependency must be in Cargo.lock")
}

fn proc_field(path: &str, field: &str) -> Option<String> {
    let contents = fs::read_to_string(path).ok()?;
    contents.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        (key.trim() == field).then(|| value.trim().to_owned())
    })
}

fn write_results(
    out: PathBuf,
    comparisons: &[Comparison],
) -> Result<(), Box<dyn Error>> {
    let revision = command_output("git", &["rev-parse", "HEAD"])?;
    let dirty = !command_output("git", &["status", "--short"])?.is_empty();
    let compiler = command_output("rustc", &["--version"])?;
    let data = serde_json::json!({
        "versions": {
            "basin": locked_version("basin"),
            "rmpfit": locked_version("rmpfit"),
        },
        "environment": {
            "revision": revision,
            "dirty": dirty,
            "compiler": compiler,
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "cpu": proc_field("/proc/cpuinfo", "model name"),
            "cpu_affinity": proc_field("/proc/self/status", "Cpus_allowed_list"),
            "threads": 1,
        },
        "samples": SAMPLES,
        "comparisons": comparisons,
    });
    fs::write(out, format!("{}\n", serde_json::to_string_pretty(&data)?))?;
    Ok(())
}

fn main() -> Result<ExitCode, Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let out = match args.as_slice() {
        [flag] if flag == "--verify-only" => None,
        [flag, path] if flag == "--out" => Some(PathBuf::from(path)),
        _ => return Err("Usage: verify_trf --verify-only | --out PATH".into()),
    };
    if out.is_some() && cfg!(debug_assertions) {
        return Err(
            "Build verify_trf with --release to measure solve times".into()
        );
    }

    let mut all_passed = true;
    let mut comparisons = Vec::new();
    for case in Case::all() {
        let [basin, rmpfit] = case.verify();
        let passed = basin.meets_target() && rmpfit.meets_target();
        all_passed &= passed;
        let [basin_time, rmpfit_time] = if passed && out.is_some() {
            measure(&case).map(Some)
        } else {
            [None, None]
        };
        let results = [
            Measurement::new(basin, basin_time),
            Measurement::new(rmpfit, rmpfit_time),
        ];
        for result in &results {
            let Run {
                solver,
                stop,
                calls,
                quality,
                ..
            } = &result.run;
            let rss = quality.as_ref().map_or_else(
                || "unavailable".into(),
                |q| format!("{:.6e}", q.rss),
            );
            let target = if result.meets_target {
                "passed"
            } else {
                "failed"
            };
            println!(
                "{} | {solver}: target {target}, RSS {rss}, {} residual and {} Jacobian calls, {stop}",
                case.name, calls.residual_calls, calls.jacobian_calls
            );
        }
        comparisons.push(Comparison {
            name: case.name,
            reference_rss: case.rss,
            results,
        });
    }
    if let Some(path) = out {
        write_results(path, &comparisons)?;
    }
    Ok(if all_passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
