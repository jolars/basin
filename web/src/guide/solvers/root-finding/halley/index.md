<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Halley root finding

Halley's method uses the first and second derivatives to refine the
step from Newton's method. Basin keeps an enclosing bracket and falls
back to simpler steps when needed.

[API
reference](https://docs.rs/basin/latest/basin/root/halley/struct.HalleyRoot.html)

| Property | Requirement |
| --- | --- |
| Equation | A continuous, deterministic scalar function |
| Evaluations | Function values, first derivatives, and second derivatives |
| Search | One root inside a supplied bracket, with an optional guess |
| Interval | Finite, strictly ordered endpoints with a sign change |
| Parameters | Scalar `f32` or `f64`, without optional features |

## When to use it

Use Halley when both derivatives are cheap, for example when they reuse
intermediate calculations from the function value. For a first
derivative alone, try [Newton](../newton/).

## How it works

Newton's method estimates where the tangent line crosses zero.
If the function bends sharply, the line can give a poor guess.
Halley also uses the second derivative to account for some of that
bending. Write $\delta_k=f(x_k)/f'(x_k)$ for the correction Newton
would make at $x_k$. Halley adjusts its size as follows.

$$
x_{k+1}=x_k-\frac{\delta_k}
{1-\delta_k f''(x_k)/(2f'(x_k))}.
$$

Basin uses the second-derivative correction when its magnitude is less
than one, so it preserves the Newton direction. It can otherwise use
the Newton step. If a derivative proposal is unusable or leaves the
bracket, Basin tries secant interpolation and then bisection. It also
bisects after two trials with too little bracket reduction.
[Boost.Math's derivative root-finding methods](#ref-boost-2025-roots-deriv)

## Example

For $f(x)=x^3-2$, the value and both derivatives can share the computation
of $x^2$. Return them together in the order $f,f',f''$.

<<< ../../../../../../crates/basin/examples/solver_guides/root_halley_combined.rs

[View `root_halley_combined.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/root_halley_combined.rs)

You can also supply three separate callbacks with the same error type.

<<< ../../../../../../crates/basin/examples/solver_guides/root_halley_separate.rs

[View `root_halley_separate.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/root_halley_separate.rs)

## Implementation

A combined callback computes all three values at each trial. With
separate callbacks, Basin requests derivatives as needed for
interpolation. `callback_evals()` counts actual callback invocations,
while the derivative counters track the quantities obtained.

<References :entries='["boost-2025-roots-deriv"]' />
