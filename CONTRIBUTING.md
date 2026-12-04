# Contributing

## Commands

[`rust-toolchain.toml`](rust-toolchain.toml) pins the development toolchain.
The optional [devenv setup](devenv.nix) also supplies the WASM target and
development tools.

- Run `cargo test -p basin` with the default features, or pass a test name to
  narrow the run.
- Run `cargo test -p basin --features nalgebra,ndarray,faer,problems,parallel`
  to test the pure-Rust backends and standard test problems. Examples and
  benchmarks that use the test problems must declare
  `required-features = ["problems"]` in [the crate manifest](crates/basin/Cargo.toml).
- Run `cargo fmt --all -- --check` and the additional checks in the
  [CI formatting job][ci], which covers shared sources and fixture workspaces.
- Run `cargo clippy --workspace --all-targets --all-features -- -D warnings`
  to lint the workspace.
- Run `cargo doc --no-deps -p basin --features nalgebra-lapack,ndarray-blas,faer,parallel,problems,serde`
  for public documentation changes. The build rejects broken and ambiguous
  intra-doc links.
- Run `task coverage` to generate `target/coverage/html/index.html`. See the
  [Taskfile](Taskfile.yml) for tool-specific commands and the
  [benchmark guide](crates/basin/benches/benchmarking.md) for performance tests.
- From `web/`, run `pnpm format:check`, `pnpm lint`, `pnpm check`, and
  `pnpm build` for website changes. The [Website workflow][website] checks
  links in the rendered site and resolves API links against local rustdoc.
  On NixOS, devenv configures pnpm to use the Nix-managed executable.

### BLAS and LAPACK

Tests with `nalgebra-lapack` or `ndarray-blas`, including
`cargo test --all-features`, need a BLAS/LAPACK provider at link time. Clippy
and rustdoc can check these features without a provider. To test with OpenBLAS,
point the linker at its library directory.

```sh
RUSTFLAGS="-L /path/to/openblas/lib -l openblas" cargo test -p basin --all-features
```

## Architecture

[`Executor`][executor] drives a [`Solver`][solver] over a [`State`][state].
See the [shared state rustdoc][progress] for ownership and lifecycle contracts
and [`InnerExecutor`][inner] for solver composition.

The workspace contains the library (`crates/basin`), its browser bindings
(`crates/basin-wasm`), and the competitor benchmark harness
(`crates/competitor-bench`). The website in `web/` is a separate project.
Keep optional integrations in `basin` behind features. Use a separate crate
when heavy or platform-specific dependencies need to stay outside the library.
Use `foo.rs` with `foo/bar.rs` for submodules.

## Compatibility

Basin follows [semantic versioning](https://semver.org/). New solvers, backends,
and opt-in features can ship in minor releases. Breaking changes require a
major release and a migration guide under `web/src/guide/`.

- Preserve existing public constructors, enum variant payloads, and exhaustive
  types. Give new optional fields on extensible records defaults that preserve
  constructor behavior. Consider source, serialization, and checkpoint
  compatibility separately.
- You can fold changes to a versioned schema, policy, or file format into the
  current version if that version has never shipped in a release. Once it
  ships, follow the applicable compatibility and migration rules.
- Give each supported backend release its own Cargo feature and implementation.
  Unversioned aliases select the newest supported release, and deprecated
  `*_latest` features forward to those aliases. Test simultaneous versions
  using their dependency aliases.
- Keep the default `wasm32-unknown-unknown` build working. Gate file I/O,
  threads, rayon, and BLAS/LAPACK behind opt-in features. Use `web-time` for
  timing in default paths. For WASM-sensitive changes, run
  `cargo build --target wasm32-unknown-unknown` both with and without
  `--no-default-features`.
- Require the `parallel` feature and an explicit call-site opt-in for
  Basin's threaded work. Cargo unifies features across dependencies, so
  default to serial execution and apply thread-safety bounds only to the
  threaded operations.
- Check CRAN's Rust toolchain before raising the minimum supported Rust version
  (`rust-version` in [the workspace manifest](Cargo.toml)). Dependencies,
  including dev dependencies, must build on that version for the feature set
  covered by the [MSRV job][ci]. Document any feature that needs a newer compiler
  alongside its dependency.

## Solver changes

Add a regression test for behavioral fixes. For new algorithms, check against
known solutions or a reference implementation. Use deterministic seeds in
stochastic tests and cover relevant degenerate and non-finite inputs.

New vector-based solvers must support `Vec`, nalgebra, ndarray, and faer on
both `f32` and `f64`. Test each dense backend on both precisions and each
sparse backend the solver claims to support. Keep the required operations in
pure Rust and WASM-compatible. Document supported types in the solver's
`# Backends` section. Update the [solver catalog](web/src/guide/solvers/index.md)
when adding, removing, or renaming a solver or changing its backend support or
references.

### Convergence

Put numerical convergence settings on the solver and execution limits on the
executor. Use explicit `with_absolute_*_tolerance` and
`with_relative_*_tolerance` names. Document the norm, scaling, defaults, how
tests combine, and any change to the convergence evidence a solver emits.
Optional tolerances accept a finite nonnegative value or `None`. Use `None`
to disable a check and zero for an exact-zero threshold.

Choose defaults that balance runtime and accuracy. For gradient-based
stationarity, prefer the infinity norm of the gradient,
projected gradient, or scaled gradient, as appropriate. For an absolute
stationarity check enabled by default, use `default_gradient_infinity_tolerance`
(`1e-8` for `f64`, `1e-6` for `f32`). Make relative checks opt-in and
preserve existing behavior, including the relative checks for barrier and
augmented-Lagrangian inner subproblems. Choose separate defaults for composite
tests such as SLSQP's accuracy test and for derivative-free criteria.

## Maintenance and releases

### Supported release lines

New features land on `main`. The `v1` and `v3` branches receive correctness,
regression, and security fixes for the latest 1.x and 3.x releases. The 1.x line
receives fixes through at least April 19, 2027, and for at least six months after
the first stable 2.0.0 release, whichever is later. We announce the end of
support in the release notes.

Each maintenance branch preserves its public API, convergence defaults,
backend feature meanings, Rust 1.87-compatible feature set, and default WASM
build. Keep older published versions available when releasing a new major
version.

### Backporting fixes

1. Land the fix and its regression test on `main` first in the usual case.
2. Start from `origin/v1` or `origin/v3` and use `git cherry-pick -x <commit>`
   for the relevant source changes and tests. Adapt them to the branch's API
   and run the [relevant checks](#commands).
3. Open a PR targeting that maintenance branch. Use a conventional `fix:`
   commit or PR title so Versionary proposes a patch. Port fixes developed on a
   maintenance branch to `main` and the other maintenance line when applicable.

### Release automation

Versionary opens release PRs after [CI][ci] passes. Check that each maintenance
release PR proposes a patch on its branch. Let Versionary generate the version,
changelog, and release manifest for each branch independently. Releases from
`main` are marked Latest on GitHub.

Merging a release PR creates a tag and a GitHub Release. The
[Publish Crates workflow](.github/workflows/publish-crates.yml) publishes the
tagged crate to crates.io. The `RELEASE_TOKEN` must allow release events and tag
pushes to trigger downstream workflows. See the
[hosting guide](web/worker/README.md) for website deployments.

[ci]: .github/workflows/ci.yml
[website]: .github/workflows/web.yml
[executor]: https://docs.rs/basin/latest/basin/core/executor/struct.Executor.html
[solver]: https://docs.rs/basin/latest/basin/core/solver/trait.Solver.html
[state]: https://docs.rs/basin/latest/basin/core/state/trait.State.html
[progress]: https://docs.rs/basin/latest/basin/core/state/progress/index.html
[inner]: https://docs.rs/basin/latest/basin/core/inner/struct.InnerExecutor.html#composition-contracts
