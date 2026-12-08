<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# TOMS 748 root finding

TOMS 748 uses several interpolation steps to narrow a sign-changing
interval. It takes only function values and retains a bracket throughout
the solve.

[API
reference](https://docs.rs/basin/latest/basin/root/toms748/struct.Toms748Root.html)

| Property | Requirement |
| --- | --- |
| Equation | A continuous, deterministic scalar function |
| Evaluations | A fallible function-value callback |
| Search | One root inside a supplied bracket |
| Interval | Finite, strictly ordered endpoints with a sign change |
| Parameters | Scalar `f32` or `f64`, without optional features |

## When to use it

Try TOMS 748 for a smooth equation when function evaluations are
expensive and you have a bracket. Its higher-order interpolation can
use more of the information in the previous samples than a single
secant step.

## How it works

TOMS 748 tries to learn the shape of the curve from several
previous evaluations. When it has four distinct values, it can
fit a cubic $q$ to the pairs $(f(x_i),x_i)$ and try $q(0)$.
Swapping the axes makes the polynomial predict a position from a
function value, which is exactly what we want at zero.

The solver starts with a secant step. Each later cycle tries two
interpolation steps and then a longer secant step. If it needs
a lower-order fit, it can model $f$ directly with a quadratic
and take Newton steps on that polynomial.

Each trial reduces the bracket by sign. If the cycle has left more than
half the starting width, Basin bisects. This follows Algorithm 4.2 with
$k=2$ and contraction factor $1/2$.
[Alefeld, Potra, and Shi (1995)](#ref-alefeld-potra-shi-1995)

## Example

Find the positive zero of $x^2-2$ from the bracket $[0,2]$.

<<< ../../../../../../crates/basin/examples/solver_guides/root_toms748.rs

[View `root_toms748.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/root_toms748.rs)

## Implementation

One iteration after startup can evaluate up to four trial points.
Use `function_evals()` to measure calls to the function, including the
endpoint evaluations.

<References :entries='["alefeld-potra-shi-1995"]' />
