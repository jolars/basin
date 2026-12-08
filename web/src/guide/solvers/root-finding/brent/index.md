<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Brent root finding

Brent's root finder combines interpolation with bisection to locate a
zero inside a sign-changing bracket.

[API
reference](https://docs.rs/basin/latest/basin/root/brent/struct.BrentRoot.html)

| Property | Requirement |
| --- | --- |
| Equation | A continuous, deterministic scalar function |
| Evaluations | A fallible function-value callback |
| Search | One root inside a supplied bracket |
| Interval | Finite, strictly ordered endpoints with a sign change |
| Parameters | Scalar `f32` or `f64`, without optional features |

## When to use it

Use Brent when you have a continuous scalar function and want it to work
from values alone. For minimizing a scalar function, see
[Brent minimization](../../scalar-minimization/brent/).

## How it works

If you have function values at two points $a$ and $b$, draw a line
through the two samples and see where it crosses zero. That crossing
is a guess for the root of the original function, called the secant
proposal.

$$
x_\mathrm{sec}=b-f(b)\frac{b-a}{f(b)-f(a)}.
$$

With three distinct values, Brent can interpolate a quadratic $q$ through
the pairs $(f(x_i),x_i)$ and try $q(0)$. This interpolates the inverse
relation, so evaluating the polynomial at zero estimates the root directly.
The solver bisects when the proposed step is unsafe or too large relative
to recent progress. After each trial, it keeps a bracket with opposite signs.
[Brent (1971)](#ref-brent-1971)

## Example

Start with $[0,1]$ for $f(x)=x^2-2$. `RootBracketer` expands the interval
within the supplied domain until it finds a sign change. Then
`BrentRoot::new` takes the resulting endpoints.

<<< ../../../../../../crates/basin/examples/solver_guides/root_brent.rs

[View `root_brent.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/root_brent.rs)

## Practical considerations

Choose the interval around the crossing you want. If there are
several roots, a smaller bracket that isolates one of them gives
you control over which root the solver finds. Also check that the
function is continuous throughout the interval. A sign change
across a pole, for example, can come from the function jumping from negative infinity to
positive infinity.

## Benchmarks

In this benchmark, we compare Brent root finding in Basin and
argmin on two equations. We use $[0,2]$ to find the positive
root of $x^2-2$ and $[0,1]$ to find where $\cos(x)$ crosses $x$.
Both libraries get the same bracket for each equation.

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#scalar-methods)
for details on the comparison.

## Implementation

The root finder evaluates both endpoints of the bracket unless the first
is already a root. If you also use `RootBracketer`, include its separate
evaluation count when measuring the whole search.

<References :entries='["brent-1971"]' />
