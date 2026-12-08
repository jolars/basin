<script setup lang="ts">
    import References from "#lib/docs/References.vue";
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
</script>

# Nonlinear conjugate gradient

Nonlinear conjugate gradient builds a search direction from the current
gradient and the previous direction. It can make better progress along a narrow
valley than steepest descent, using only a few vectors of working memory.

[API
reference](https://docs.rs/basin/latest/basin/solver/nonlinear_cg/struct.NonlinearCg.html)

| Property | Requirement |
| --- | --- |
| Objective | A smooth scalar function |
| Evaluations | `CostFunction` and `Gradient` with the same vector type |
| Search | Local, from one starting point |
| Constraints | Unconstrained |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Try nonlinear CG for a large smooth problem when you can compute accurate
gradients but want to keep less history than [L-BFGS](../../quasi-newton/l-bfgs/).
The default update and line search are due to
[Hager and Zhang (2005)](#ref-hager-zhang-2005).

## How it works

Imagine the solver has just crossed a narrow valley. The new descent
direction may point back across it, even though the last step made some
progress along the valley. Nonlinear conjugate gradient uses some of
that previous direction in the next step.

Start with $d_0=-g_0$, where $g_k=\nabla f(x_k)$. A line search picks
$\alpha_k$ and moves to $x_{k+1}=x_k+\alpha_k d_k$. The solver then
combines $-g_{k+1}$ with the direction it just used.

$$
d_{k+1}=-g_{k+1}+\beta_k d_k.
$$

With $y_k=g_{k+1}-g_k$ and $q_k=d_k^\top y_k$, the Hager–Zhang coefficient is

$$
\beta_k^\mathrm{HZ}
= \frac{1}{q_k}\left(y_k - 2d_k\frac{y_k^\top y_k}{q_k}\right)^\top g_{k+1}.
$$

Basin bounds $\beta_k$ from below by
$-1/(\|d_k\|_2\min(\eta,\|g_k\|_2))$ for a positive constant $\eta$.

With Polak–Ribière+, the coefficient is
$\max(0,g_{k+1}^\top y_k / (g_k^\top g_k))$. Basin goes back to the negative
gradient if the new direction gives too little descent.
See [Polak and Ribière (1969)](#ref-polak-ribiere-1969) and
[Gilbert and Nocedal (1992)](#ref-gilbert-nocedal-1992).

## Example

Here is the default Hager–Zhang method on a quadratic with its minimum at
$(1,-2)$.

<<< ../../../../../../crates/basin/examples/solver_guides/nonlinear_cg.rs

[View `nonlinear_cg.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/nonlinear_cg.rs)

## Practical considerations

Start with the default Hager–Zhang update and line search. If you are
reproducing a run that uses Polak–Ribière+, select it with
`with_update(CgUpdate::PolakRibierePlus)`. That setting changes how
the solver builds its direction. Use `NonlinearCg::with_line_search`
separately if you also need to match how the reference chooses the
step length. A periodic restart via `with_restart_interval` discards
the previous direction at regular intervals.

## Benchmarks

In this benchmark, we compare the Polak–Ribière+ methods in Basin and
argmin on chained Rosenbrock. We use the same Moré–Thuente line search
settings and start both solvers at $(-1.2,1,-1.2,1,\ldots)$, on the side
of the function's narrow, curved valley.

<CompetitorFigure solver="nonlinear_cg" problem="rosenbrock" />

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#competitors)
for details on the comparison.

## Implementation

Basin saves the objective and gradient from the accepted line-search trial.
If the search fails along a conjugate direction, it tries one more search
from the same iterate, this time along the negative gradient.

<References
:entries='["hager-zhang-2005", "polak-ribiere-1969", "gilbert-nocedal-1992"]' />
