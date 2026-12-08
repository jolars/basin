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

Given a bracket $[a,b]$, evaluate $f(m)$ at $m=(a+b)/2$. If $f(m)=0$,
return $m$. Otherwise, keep the half whose endpoints still have opposite
signs,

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

If you need to find an interval first, see the
[Brent example](../brent/#example), which uses `RootBracketer`.

## Implementation

Basin returns the evaluated endpoint with the smaller $|f(x)|$ as its
estimate. `RootResult` includes the signed value there and the final
bracket.

<References :entries='["gsl-2024-roots", "scipy-2025-bisect"]' />
