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

After a startup secant step, each cycle uses two interpolation trials
followed by a longer secant step. When four distinct function values
are available, the interpolation fits a cubic $q$ to $(f(x_i),x_i)$ and
proposes $q(0)$. If lower-order interpolation is needed, the solver can
instead fit a quadratic to $(x_i,f(x_i))$ and use Newton steps on that
polynomial.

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
