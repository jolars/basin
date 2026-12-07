# Scalar methods

Basin and argmin 0.11.0 solve two scalar minimization and two root-finding
problems in `f64` with supplied intervals and a limit of 200 iterations.
Each pair uses the same objective or equation.
[Argmin's Brent methods](https://docs.rs/argmin/latest/argmin/solver/brent/)
and [argmin's golden-section search](https://docs.rs/argmin/latest/argmin/solver/goldensectionsearch/struct.GoldenSectionSearch.html)

## Problems and settings

| Problem | Objective or equation | Interval | Solution |
| --- | --- | --- | --- |
| Shifted quadratic | Minimize $(x-2)^2$ | $[0,5]$ | $2$ |
| Asymmetric quartic | Minimize $d^2(1+d+d^2)$ with $d=x-1.25$ | $[-1,4]$ | $1.25$ |
| Square root of two | Solve $x^2-2=0$ | $[0,2]$ | $\sqrt{2}$ |
| Cosine fixed point | Solve $\cos(x)-x=0$ | $[0,1]$ | $0.7390851332151607$ |

- [Brent minimization](../../solvers/scalar-minimization/brent/) starts at the
  lower golden-section point in both libraries and uses absolute tolerance
  $10^{-12}$ and relative tolerance $\sqrt{\epsilon}$, where $\epsilon$ is
  machine epsilon.
- [Golden-section search](../../solvers/scalar-minimization/golden-section/)
  uses the lower golden-section point as the argmin seed to align the initial
  probes with Basin. Basin stops at a width of $2(10^{-12}+\sqrt{\epsilon}|x|)$,
  where $x$ is its best interior point. Argmin stops at a width of
  $\sqrt{\epsilon}(|x_1|+|x_2|)$, where $x_1$ and $x_2$ are its interior points.
- [Brent root finding](../../solvers/root-finding/brent/) uses a width tolerance
  of $10^{-12}+4\epsilon|x|$ in both implementations, with $x$ the current root
  estimate. Both can also stop on an exact zero.
  [Argmin's root-finding source](https://docs.rs/argmin/latest/src/argmin/solver/brent/brentroot.rs.html)

## Results

All runs converged. The minimizers returned a point within $10^{-7}$ of the
known minimum with an objective gap at most $10^{-14}$. Both root finders
returned a point within $10^{-10}$ of the reference root with an absolute
residual at most $10^{-10}$. The verifier reevaluates each returned point
outside the timing loop. Counts include the initial probes or endpoint checks.

| Problem | Method | Library | Calls | Position error | Objective gap or absolute residual | Median µs (25th–75th percentile) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Shifted quadratic | Brent minimization | Basin | 6 | 0.00e0 | 0.00e0 | 0.194 (0.194–0.195) |
| Shifted quadratic | Brent minimization | argmin | 6 | 0.00e0 | 0.00e0 | 0.249 (0.249–0.250) |
| Shifted quadratic | Golden-section search | Basin | 40 | 8.74e-9 | 7.64e-17 | 0.629 (0.628–0.631) |
| Shifted quadratic | Golden-section search | argmin | 40 | 8.74e-9 | 7.64e-17 | 1.255 (1.252–1.257) |
| Asymmetric quartic | Brent minimization | Basin | 15 | 2.71e-10 | 7.36e-20 | 0.367 (0.366–0.369) |
| Asymmetric quartic | Brent minimization | argmin | 15 | 2.71e-10 | 7.36e-20 | 0.513 (0.511–0.514) |
| Asymmetric quartic | Golden-section search | Basin | 41 | 1.89e-9 | 3.57e-18 | 0.642 (0.634–0.645) |
| Asymmetric quartic | Golden-section search | argmin | 41 | 1.89e-9 | 3.57e-18 | 1.278 (1.273–1.280) |
| Square root of two | Brent root finding | Basin | 9 | 4.13e-14 | 1.17e-13 | 0.063 (0.063–0.063) |
| Square root of two | Brent root finding | argmin | 9 | 4.13e-14 | 1.17e-13 | 0.315 (0.310–0.316) |
| Cosine fixed point | Brent root finding | Basin | 8 | 4.77e-15 | 7.99e-15 | 0.111 (0.111–0.112) |
| Cosine fixed point | Brent root finding | argmin | 8 | 4.77e-15 | 7.99e-15 | 0.330 (0.328–0.332) |

Each pair used the same number of evaluations and reached the same accuracy
to the precision shown. Brent minimization used 6 and 15 evaluations where
golden-section search used 40 and 41. Timings cover the complete public solve,
including setup, callbacks, and teardown. Basin's root finder uses a direct
callback API, while argmin's root finder runs through its optimizer executor.

## Reproduce the comparison

The benchmark uses the workspace release profile with Rust 1.89.0 on one
logical CPU of an AMD Ryzen 7 8700G. After warm-up, it alternates solver order
across 25 paired batches of 4,096 fresh solves per library. From the repository
root in the development shell, choose an available CPU in place of `7`.

```sh
cargo build --locked --release -p competitor-bench --bin verify_scalar
target/release/verify_scalar --verify-only
taskset -c 7 target/release/verify_scalar
```
