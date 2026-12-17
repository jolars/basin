<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Secant root finding

The secant method estimates a root from the slope between two recent
function values. Use the bracketed method to keep an enclosing interval, or
[start from two guesses](#solving-from-two-guesses).

[API
reference](https://docs.rs/basin/latest/basin/root/secant/struct.SecantRoot.html)

| Property | Requirement |
| --- | --- |
| Equation | A continuous, deterministic scalar function |
| Evaluations | A fallible function-value callback |
| Search | One root inside a supplied bracket |
| Interval | Finite, strictly ordered endpoints with a sign change |
| Parameters | Scalar `f32` or `f64`, without optional features |

## When to use it

The secant proposal costs one new function evaluation. If the function
is smooth and evaluations are expensive, [Brent](../brent/) and
[TOMS 748](../toms748/) can use additional samples to fit higher-order
interpolants.

## How it works

When you only know the values of a function, two nearby samples
give you an estimate of its slope. Take the line through the last
two samples $(x_{k-1},f(x_{k-1}))$ and $(x_k,f(x_k))$ and use its
crossing of the horizontal axis as the next proposal.

$$
x_{k+1}=x_k-f(x_k)\frac{x_k-x_{k-1}}{f(x_k)-f(x_{k-1})}.
$$

If that proposal is unusable, outside the bracket, or repeats the current
point, Basin uses the midpoint. It also bisects if the previous two
trials did too little to narrow the bracket. The next interval has
endpoints of opposite signs, unless the new value is exactly zero.
[SciPy's secant update](#ref-scipy-2025-newton)

## Example

Find the positive zero of $x^2-2$ in $[0,2]$. The callback returns only
the function value.

<<< ../../../../../../crates/basin/examples/solver_guides/root_secant.rs

[View `root_secant.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/root_secant.rs)

## Bracketed results

The recent samples determine the proposed step, while the two endpoints
of the bracket determine the reported estimate. Basin returns the
endpoint with the smaller absolute function value and its signed value
in `RootResult`.

## Solving from two guesses

[`UnbracketedSecantRoot`](https://docs.rs/basin/latest/basin/root/unbracketed/struct.UnbracketedSecantRoot.html)
takes two distinct finite guesses in either order. The function values can
have the same sign. The result converges when the absolute residual is
within the tolerance, which defaults to `1e-12`. Choose a tolerance in
units of the function value. Zero requires an exact zero.

```rust
use basin::UnbracketedSecantRoot;
use std::convert::Infallible;

let result = UnbracketedSecantRoot::new(3.0_f64, 2.0)
    .solve(|x| Ok::<_, Infallible>((x - 1.0).powi(2)))
    .unwrap();
assert!(result.converged());
```

Check `converged()` before using the estimate. Equal function values,
a stagnating step, a non-finite proposal, or a step limit can end the run
while the residual still exceeds the tolerance. The result gives the last
evaluated point and its signed function value. A non-finite function value
returns an error.

<References :entries='["scipy-2025-newton"]' />
