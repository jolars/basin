<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Newton root finding

Newton's root finder proposes the zero of the tangent line to the
function. Use the bracketed method to keep an enclosing interval, or
[start from a single guess](#solving-from-a-guess).

[API
reference](https://docs.rs/basin/latest/basin/root/newton/struct.NewtonRoot.html)

| Property | Requirement |
| --- | --- |
| Equation | A continuous, deterministic scalar function |
| Evaluations | Function values and first derivatives |
| Search | One root inside a supplied bracket, with an optional guess |
| Interval | Finite, strictly ordered endpoints with a sign change |
| Parameters | Scalar `f32` or `f64`, without optional features |

## When to use it

Use Newton when the first derivative is available and inexpensive.
If you only have function values, see [Brent](../brent/). If the second
derivative is also cheap, [Halley](../halley/) can use it in the proposal.

## How it works

Near the current point $x_k$, imagine replacing the curve by its
tangent line, $f(x_k)+f'(x_k)(x-x_k)$. Its intercept with the
horizontal axis is easy to compute. Newton tries that point as its
next estimate of where the curve crosses zero.

$$
x_{k+1}=x_k-\frac{f(x_k)}{f'(x_k)}.
$$

Basin tries secant interpolation if the Newton proposal is unusable,
such as when the derivative is zero or the new point would leave the
bracket. If necessary it bisects. After two trials with too little
bracket reduction, the next trial is a bisection.
[Boost.Math's derivative root-finding methods](#ref-boost-2025-roots-deriv)

## Example

Find the positive root of $x^2-2$ in $[0,2]$. Here the value and derivative
come from one callback.

<<< ../../../../../../crates/basin/examples/solver_guides/root_newton_combined.rs

[View `root_newton_combined.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/root_newton_combined.rs)

Use `solve` if you already have them as separate functions.

<<< ../../../../../../crates/basin/examples/solver_guides/root_newton_separate.rs

[View `root_newton_separate.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/root_newton_separate.rs)

## Practical considerations

The midpoint is a useful first guess if all you know is the
bracket. If you already have a plausible estimate, such as a
solution to the same equation at a nearby parameter value, pass
it with `with_initial_guess`. It must lie strictly inside the
bracket.

## Bracketed evaluations

With separate callbacks, Basin requests a derivative only when it needs
one for the next trial. With `solve_combined`, it gets the function value
and derivative together, including at the endpoints. Use the combined
form when they can share substantial work.

## Solving from a guess

[`UnbracketedNewtonRoot`](https://docs.rs/basin/latest/basin/root/unbracketed/struct.UnbracketedNewtonRoot.html)
takes one finite initial guess. It can find an even-multiplicity root such as
the zero of $(x-1)^2$. Choose an absolute residual tolerance in units of the
function value. The default is `1e-12`. Zero requires an exact zero.

```rust
use basin::UnbracketedNewtonRoot;
use std::convert::Infallible;

let result = UnbracketedNewtonRoot::new(3.0_f64)
    .solve_combined(|x| Ok::<_, Infallible>(((x - 1.0).powi(2), 2.0 * (x - 1.0))))
    .unwrap();
assert!(result.converged());
```

Check `converged()` before using the estimate. A zero derivative, a
stagnating step, a non-finite proposal, or a step limit can end the run
while the residual still exceeds the tolerance. The result gives the last
evaluated point and its signed function value. A non-finite function value
or a non-finite derivative needed for a step returns an error.
[SciPy's Newton update](#ref-scipy-2025-newton)

<References :entries='["boost-2025-roots-deriv", "scipy-2025-newton"]' />
