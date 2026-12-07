use std::hint::black_box;
use std::time::Duration;

use competitor_bench::backend::Backend;
use competitor_bench::nonlinear_cg::{DIMENSION, Library, run_on_backend};
use criterion::{Criterion, criterion_group, criterion_main};

fn benchmark(c: &mut Criterion) {
    faer::set_global_parallelism(faer::Par::Seq);
    faer_reference::set_global_parallelism(faer_reference::Par::Seq);
    let mut group = c.benchmark_group("nonlinear_cg_pr_plus_rosenbrock_n100");
    for backend in Backend::ALL {
        for library in [Library::Basin, Library::Argmin] {
            let solve = || run_on_backend(library, backend, DIMENSION, false);
            let check = solve();
            assert!(check.summary.verified, "{:?}", check.summary);
            let name = match backend {
                Backend::Vec => library.name().to_owned(),
                _ => format!("{}/{}", library.name(), backend.name()),
            };
            group.bench_function(name, |b| {
                b.iter_custom(|iterations| {
                    let mut elapsed = Duration::ZERO;
                    for _ in 0..iterations {
                        let result = black_box(solve());
                        assert!(
                            result.summary.verified,
                            "{:?}",
                            result.summary
                        );
                        let (nanos, _) = result.points[0];
                        elapsed +=
                            Duration::from_nanos(u64::try_from(nanos).unwrap());
                    }
                    elapsed
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, benchmark);
criterion_main!(benches);
