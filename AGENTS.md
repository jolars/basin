# AGENTS.md

This file is the operational repository guide for AI agents. For changes to
state or execution, read the rustdoc for [shared progress
states](crates/basin/src/core/state/progress.rs),
[`Solver`](crates/basin/src/core/solver.rs), and
[`Executor`](crates/basin/src/core/executor.rs). Read the [composition
contracts](crates/basin/src/core/inner.rs) for changes to inner solves.

Follow the [compatibility rules](CONTRIBUTING.md#compatibility) when changing
public APIs, dependencies, or platform support, and the [maintenance and
release procedures](CONTRIBUTING.md#maintenance-and-releases) for backports
and releases.

## Project priorities

Basin is a semver-stable Rust numerical-optimization library with a generic
`Executor`/`Solver`/`State` core and support for `Vec<f64>`, nalgebra, ndarray,
and faer backends.

- Preserve public API compatibility within each major release. Treat changes to
  public signatures, required trait methods, enum variants, generic defaults,
  feature semantics, and re-exports as potentially breaking. Prefer additive
  changes and default-bodied trait methods for compatible updates. Breaking
  changes require a major release. Document replacement types, signatures,
  settings, and behavior in a migration guide as part of each change.
- Schema, policy, and file format changes can share the current version until
  that version ships in a release. Apply the documented compatibility rules to
  released versions.
- Preserve the default `wasm32-unknown-unknown` build. Gate file I/O, threads,
  rayon, and BLAS/LAPACK-linked math behind non-default features. Use `web-time`
  rather than `std::time::Instant` in default paths.
- Do not bump the package MSRV casually. Check the current CRAN toolchain before
  changing `rust-version`. The development toolchain may be newer when a
  versioned opt-in backend requires it. Every dependency selected by the
  MSRV-compatible features, including dev dependencies used during publishing
  and CI, must compile on the MSRV. Document the reason beside any MSRV-driven
  pin or feature-specific exception.

## Verification

Run focused tests while developing, then the checks matching the changed scope:

- Rust formatting: run all three formatting commands in the `fmt` job in
  [`.github/workflows/ci.yml`](.github/workflows/ci.yml). In addition to
  `cargo fmt --all -- --check`, it checks shared sources expanded with
  `include!` and the separate backend fixture workspace, which Cargo's root
  formatting command skips. The devenv hooks cover the same three scopes.
- Routine pure-Rust tests:
  `cargo test -p basin --features nalgebra,ndarray,faer,problems,parallel`.
- Workspace lint: `cargo clippy --workspace --all-targets --all-features -- -D warnings`.
- Public documentation:
  `cargo doc --no-deps -p basin --features nalgebra-lapack,ndarray-blas,faer,parallel,problems,serde`.
- WASM-sensitive changes:
  `cargo build --target wasm32-unknown-unknown` and
  `cargo build --target wasm32-unknown-unknown --no-default-features`.
- Web changes, from `web/`: `pnpm format:check`, `pnpm lint`, `pnpm check`, and
  `pnpm build`.

Do not assume `cargo test --all-features` links without a BLAS/LAPACK provider.
The `nalgebra-lapack` and `ndarray-blas` features intentionally select no
provider. Supply one through linker flags when those tests are required; clippy
and rustdoc only check and do not link. The workspace `Cargo.toml` declares the
package MSRV; CI checks it separately. `rust-toolchain.toml` pins the development
toolchain. The dev environment supplies the WASM target and project tooling and
runs all-feature clippy and rustfmt in pre-commit.

## Architecture and repository shape

- `crates/basin/src/lib.rs` defines the documented public surface through module
  declarations and re-exports.
- `crates/basin/src/core/problem.rs` defines user-implemented cost, gradient,
  residual, Jacobian, and Hessian traits;
  `crates/basin/src/core/numdiff.rs` provides finite differences.
- `crates/basin/src/core/state.rs` and `crates/basin/src/core/state/` define
  `State`, concrete states, and the minimum-shape extension traits used by
  convergence checks and run controls.
- `crates/basin/src/core/solver.rs` defines `Solver`;
  `crates/basin/src/core/executor.rs` owns the driver loop; and
  `crates/basin/src/core/convergence.rs` shares solver convergence checks;
  `crates/basin/src/core/run_control.rs` owns execution limits and hooks; and
  `crates/basin/src/core/termination.rs` defines stopping reasons.
- Problem-side constraints and adapters live under `crates/basin/src/core/` in
  `constraint.rs`, `barrier.rs`, and `augmented_lagrangian.rs`; composition
  contracts live in `inner.rs`.
- `crates/basin/src/core/math.rs` and `crates/basin/src/core/math/` implement the
  tiered backend layer.
- `crates/basin/src/solver.rs` and `crates/basin/src/solver/` contain concrete
  solvers; `crates/basin/src/core/rng.rs` supports stochastic algorithms.

Use `src/foo.rs` plus `src/foo/bar.rs`; never introduce `mod.rs`.

`crates/basin-python` provides development bindings. In a Python virtual
environment, run `python -m pip install .` and
`python -m unittest discover -s crates/basin-python/tests` from the root.
The SciPy benchmark harness and baseline are in `crates/basin-python/benchmarks`.

The root workspace contains `crates/basin`, `crates/basin-wasm`, and
`crates/competitor-bench`. `web/` is a separate Svelte project. Keep optional
backend, parallel, and problem integrations as features on `basin`. Add a
workspace crate only for heavy or platform-specific dependencies that do not
belong in the core crate.

## Design constraints

1. Preserve conventional optimization-framework vocabulary and the generic
   driver-loop shape unless another constraint requires divergence.
2. Each supported backend release has an exact version feature. The
   unversioned aliases move to the newest supported release, while deprecated
   `*_latest` features forward to them. Implement every enabled backend version
   independently; enabling another version must preserve existing implementations.
   BFGS uses `FirstOrderState<V, F>` and infers its matrix through
   `DenseBackend`.
3. Numerical convergence settings belong on the solver, with one owner per
   test and shared internal calculations. Execution budgets, targets, stalls,
   cancellation, and application stops belong to the executor. Bind optional
   checks to the minimum state shape and backend capabilities they need. Use
   explicit `with_absolute_*_tolerance` / `with_relative_*_tolerance` names
   where applicable; `None` disables optional checks and zero means exact-zero.
   Keep algorithm controls distinct, and preserve deprecated behavior within a
   major release. Follow the [solver-owned convergence policy](CONTRIBUTING.md#convergence)
   for default stationarity thresholds and relative checks.
4. Constraints optionally describe problems: keep them problem-side, never on
   state or as executor configuration. Evaluation traits stand alone. Constrained
   solvers require a complete typed declaration and reject unsupported blocks;
   unconstrained solvers ignore declarations. Projection, barrier, and penalty
   adapters remain explicit opt-ins.
5. Keep the universal vector math tier small and the richer linear-algebra tier
   capability-based. Missing operations must fail at compile time.

Public types that store or expose scalar-valued state should use `F: Scalar`
with an `F = f64` default. Carry that generic through state, solver,
termination, and math implementations when the surface requires it; do not add
a scalar parameter to a type that does not need one. Preserve the `f32`
round-trip coverage in `crates/basin/tests/f32_round_trip.rs`.

## Numerical code and backend math

- Add a regression test for behavioral fixes and analytic or reference checks
  for new numerical algorithms. Use deterministic seeds in stochastic tests,
  scale-appropriate approximate comparisons, and explicit coverage of relevant
  degenerate or non-finite inputs.
- New vector-based solvers must support all four dense backends (`Vec`,
  nalgebra, ndarray, and faer), with tests for both `f32` and `f64` on each.
  Scalar algorithms do not require a linear-algebra backend.
- Test every backend claimed in public rustdoc. Every solver rustdoc must include
  a `# Backends` note listing supported parameter types.
- Keep shared vector traits limited to operations every backend implements well.
  First-order and derivative-free solvers should remain generic over this tier.
- Put richer matrix operations in `crates/basin/src/core/math/linalg.rs`.
  Linear-algebra-heavy solvers must bound only the capabilities they need.
- Add backend operations only when they can be implemented honestly in pure
  Rust and without a BLAS/LAPACK link or fake stub. Implement any missing dense
  capabilities as part of the new solver. Sparse support is optional and must
  be documented separately.

## Change-specific synchronization

### Test problems

For a new corpus problem, use the `add_test_problem` project subagent. Its
instructions in `.codex/agents/add-test-problem.toml` own the full file layout,
metadata, backend, testing, visualizer, and verification workflow. Add exactly
one problem per task; do not replace symbolic production gradients with finite
differences or omit a supported backend.

### Web documentation

The static VitePress site at `https://basin.rs/` signposts to the authoritative
docs.rs API rather than copying it. When a top-level section is added, removed,
or renamed, update the hand-maintained `web/src/public/llms.txt`;
keep it a link-oriented signpost with absolute `https://basin.rs/` URLs and trailing
slashes. The sitemap discovers pages automatically.

### Solver catalogue

When a solver is added, removed, renamed, or changes backend support or
references, update `web/src/guide/solvers/index.md` in the same change:

- The prose catalogue must equal the public solver re-exports in
  `crates/basin/src/lib.rs`.
- Keep backend caveats beside the relevant solver entry and consistent with
  its rustdoc `# Backends` section, including requirements imposed by custom
  inner solvers or strategies.
- Each bullet must link to docs.rs and reproduce the solver rustdoc reference.

Canonical docs.rs links include the defining snake-case submodule:
`https://docs.rs/basin/latest/basin/solver/<module>/struct.<Name>.html` or the
equivalent `line_search/<module>/...`. Root-module struct links fail. Aliases
link to the defining type—for example, both `Lbfgs` and `Lbfgsb` link to
`solver/lbfgs/struct.LimitedMemoryBfgs.html`. A new solver may legitimately be
absent from `/latest/` until the next release.

## Performance investigations

Use the [benchmark protocol](crates/basin/benches/benchmarking.md) to choose
the harness and compare equivalent accuracy or work. Pin the numeric backend
and preserve evaluation counts, stopping policy, and failure records. See the
[profiling guide](crates/basin/benches/profiling.md) for the profiling build.
Use the direct benchmark harness for investigations. The `task bench:*`
commands also regenerate published website data.
