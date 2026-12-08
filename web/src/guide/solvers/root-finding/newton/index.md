<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Newton root finding

Newton's root finder proposes the zero of the tangent line to the
function. Basin keeps an enclosing interval so it can recover when a
tangent step goes too far.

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

At $x_k$, the tangent model is $f(x_k)+f'(x_k)(x-x_k)$. Its root gives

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

The first interior trial is the midpoint unless you supply a guess with
`with_initial_guess`. The guess must lie strictly inside the bracket.

## Implementation

With separate callbacks, Basin requests a derivative only when it needs
one for the next trial. With `solve_combined`, it gets the function value
and derivative together, including at the endpoints. Use the combined
form when they can share substantial work.

<References :entries='["boost-2025-roots-deriv"]' />
