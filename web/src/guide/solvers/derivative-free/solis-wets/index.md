<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Solis–Wets

Solis–Wets is a local random search that adapts how far it samples from the
current point and remembers directions that have worked.

[API
reference](https://docs.rs/basin/latest/basin/solver/solis_wets/struct.SolisWets.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function |
| Evaluations | `CostFunction` |
| Search | Random local search from one starting point |
| Constraints | Unconstrained |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

The method uses $O(n)$ storage for $n$ parameters and takes at most two
objective evaluations per iteration. Its inexpensive proposals make it
useful as a local step in a [search chain](../../memetic/ma-ls-ch-sw/).

## How it works

A random step can be useful even when it points the wrong way. In
that case, Solis–Wets gives the opposite direction a chance before
drawing again. At the current point $x$, draw a Gaussian perturbation
$\varepsilon\sim\mathcal N(0,\rho^2 I)$ and add a bias $b$ learned from
successful moves. Try $x+p$ first, where $p=b+\varepsilon$, then $x-p$
if needed. With Basin's default coefficients, the outcome changes
the bias for the next draw.

$$
b \leftarrow
\begin{cases}
0.2b+0.4p & \text{if the forward step succeeds},\\
b-0.4p & \text{if the reverse step succeeds},\\
b/2 & \text{if both steps fail}.
\end{cases}
$$

Five successes in a row double $\rho$. Three failures in a row halve it.
The next proposal then uses that new sampling scale.
[Solis and Wets (1981)](#ref-solis-wets-1981)

## Example

Minimize a quadratic with solution $(1,-2)$. A fixed seed makes the
proposals reproducible.

<<< ../../../../../../crates/basin/examples/solver_guides/solis_wets.rs

[View `solis_wets.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/solis_wets.rs)

## Practical considerations

`with_initial_step_size` sets the initial standard deviation in
every coordinate. Choose it on the scale of a useful first move.
If two coordinates have very different units, rescale them so that
the same initial spread is reasonable for both. You can limit the
work with an evaluation budget or end the search when the sampling
scale falls below `with_absolute_step_size_tolerance`.

## Implementation

Basin seeds a fresh run from the configured seed. An exact checkpoint keeps
the random stream and the adapted scale, so a resumed search continues with
the next proposal.

<References :entries='["solis-wets-1981"]' />
