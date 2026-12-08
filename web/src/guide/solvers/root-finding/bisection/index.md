<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Bisection root finding

Bisection finds a zero of a continuous function by halving an interval
whose endpoints have opposite signs.

[API
reference](https://docs.rs/basin/latest/basin/root/bisection/struct.BisectionRoot.html)

| Property | Requirement |
| --- | --- |
| Equation | A continuous, deterministic scalar function |
| Evaluations | A fallible function-value callback |
| Search | One root inside a supplied bracket |
| Interval | Finite, strictly ordered endpoints with a sign change |
| Parameters | Scalar `f32` or `f64`, without optional features |

## When to use it

Use bisection when you already have a bracket and want predictable
progress. After $k$ steps, the bracket has shrunk by a factor of $2^k$,
up to rounding. For a method that uses interpolation to take larger
strides, try [Brent root finding](../brent/).

## How it works

Suppose $f(a)$ is negative and $f(b)$ is positive. If the function
is continuous between them, it must cross zero somewhere in
$[a,b]$. Evaluate it at the midpoint $m=(a+b)/2$. If that value
is zero, we are done. Otherwise, its sign tells us which half
still contains a crossing.

$$
[a,b]\leftarrow
\begin{cases}
[a,m],&f(a)f(m)<0,\\
[m,b],&f(m)f(b)<0.
\end{cases}
$$

Continuity ensures the retained interval still contains a zero.
See the [GNU Scientific Library manual](#ref-gsl-2024-roots) and
[SciPy's bisection documentation](#ref-scipy-2025-bisect).

## Example

The positive zero of $x^2-2$ is in $[0,2]$. Pass the endpoints and the
function directly to the root finder.

<<< ../../../../../../crates/basin/examples/solver_guides/root_bisection.rs

[View `root_bisection.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/root_bisection.rs)

## Practical considerations

Look first for two points with opposite signs in a region where
the function is continuous. If you have an idea where the crossing
is but lack a bracket, `RootBracketer` can expand an interval
until it finds one. The [Brent example](../brent/#example) shows
how to pass the resulting endpoints to a solver.

## Implementation

Basin returns the evaluated endpoint with the smaller $|f(x)|$ as its
estimate. `RootResult` includes the signed value there and the final
bracket.

<References :entries='["gsl-2024-roots", "scipy-2025-bisect"]' />
