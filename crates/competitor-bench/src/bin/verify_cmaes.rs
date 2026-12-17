//! Verify CMA-ES with the published seed and refresh period.
//! `--untraced` disables intermediate samples.
//! `--ndarray` runs only Basin, using its ndarray backend.
//! Investigation options: `--dimension N`, `--eigen-update-period N`,
//! `--generations N` (fixed work), and `--repetitions N` (positive and odd).

use competitor_bench::{
    backend::Backend,
    cmaes::{self, Case, Configuration, Library},
    convergence,
};

fn main() {
    assert!(!cfg!(feature = "parallel") && !cfg!(feature = "basin-latest"));
    if std::env::args().nth(1).as_deref() == Some("--refresh-sweep") {
        let mut args = std::env::args().skip(2);
        let mut repetitions = 3;
        let mut regression_only = false;
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--repetitions" => {
                    repetitions = args.next().unwrap().parse().unwrap()
                }
                "--regression-only" => regression_only = true,
                _ => panic!("unknown sweep argument: {arg}"),
            }
        }
        cmaes::refresh::sweep(repetitions, regression_only);
        return;
    }
    let mut tracing = true;
    let mut ndarray = false;
    let mut config = Configuration::default();
    let mut repetitions = 11;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--untraced" => tracing = false,
            "--ndarray" => ndarray = true,
            "--dimension" => {
                config.dimension = args.next().unwrap().parse().unwrap()
            }
            "--eigen-update-period" => {
                config.eigen_update_period =
                    args.next().unwrap().parse().unwrap()
            }
            "--generations" => {
                config.generations = Some(args.next().unwrap().parse().unwrap())
            }
            "--repetitions" => {
                repetitions = args.next().unwrap().parse().unwrap()
            }
            _ => panic!("unknown argument: {arg}"),
        }
    }
    eprintln!("{config:?}, repetitions={repetitions}, tracing={tracing}");
    let libraries = if ndarray {
        &[Library::Basin][..]
    } else {
        eprintln!(
            "reference eigen update period={}",
            cmaes::reference_eigen_update_period(config.dimension)
        );
        &[Library::Basin, Library::Reference][..]
    };
    let seed = cmaes::SEED;
    for case in [Case::RotatedEllipsoid, Case::Ackley] {
        for &library in libraries {
            let name = if ndarray {
                "basin-ndarray"
            } else {
                library.name()
            };
            let mut times = Vec::new();
            let run = convergence::median_run(
                || {
                    let run = if ndarray {
                        cmaes::run_basin_configured(
                            Backend::Ndarray,
                            case,
                            seed,
                            config,
                            tracing,
                        )
                    } else {
                        cmaes::run_configured(
                            library, case, seed, config, tracing,
                        )
                    };
                    times.push(run.points.last().unwrap().0);
                    run
                },
                repetitions,
            );
            times.remove(0);
            times.sort_unstable();
            eprintln!(
                "{}/{name} seed={seed} samples_ns={times:?}",
                case.name()
            );
            println!(
                "{}/{name} seed={seed}: {:.3} ms (range {:.3}–{:.3}), f={:.6e}, generations={}, calls={}, status={}, verified={}",
                case.name(),
                times[times.len() / 2] as f64 / 1e6,
                times[0] as f64 / 1e6,
                *times.last().unwrap() as f64 / 1e6,
                run.summary.cost,
                run.summary.iterations.unwrap(),
                run.summary.objective_calls,
                run.summary.status,
                run.summary.verified,
            );
        }
    }
}
