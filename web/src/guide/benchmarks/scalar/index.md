# Scalar methods

Basin and argmin 0.11.0 solve two scalar minimization and two root-finding
problems in `f64` with supplied intervals and a limit of 200 iterations.
Each pair uses the same objective or equation.
[Argmin's Brent methods](https://docs.rs/argmin/latest/argmin/solver/brent/)
and [argmin's golden-section search](https://docs.rs/argmin/latest/argmin/solver/goldensectionsearch/struct.GoldenSectionSearch.html)

## Problems and settings

The minimization problems are $(x-2)^2$ on $[0,5]$, with its minimum at
$2$, and $d^2(1+d+d^2)$ on $[-1,4]$, where $d=x-1.25$ and the minimum is
at $1.25$. The root-finding problems are $x^2-2=0$ on $[0,2]$, with root
$\sqrt{2}$, and $\cos(x)-x=0$ on $[0,1]$, with root $0.7390851332151607$.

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

On the quadratic and quartic, Basin's Brent minimizer took median times
of 0.194 and 0.367 µs. Argmin took 0.249 and 0.513 µs. Basin's golden-section
search took 0.629 and 0.642 µs, compared with 1.255 and 1.278 µs for argmin.

For the square root and cosine equations, Basin's Brent root finder took
0.063 and 0.111 µs, compared with 0.315 and 0.330 µs for argmin.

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
