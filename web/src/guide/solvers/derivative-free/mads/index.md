<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# MADS

Mesh adaptive direct search (MADS) tests a set of directions around the
current point and adjusts the mesh as the search progresses. It can work
with a nonsmooth objective because it ranks trial points by their values.

[API
reference](https://docs.rs/basin/latest/basin/solver/mads/struct.Mads.html)

| Property | Requirement |
| --- | --- |
| Objective | A scalar function, including nonsmooth functions |
| Evaluations | `CostFunction` and nonlinear values in constrained mode |
| Search | Local and deterministic, from one starting point |
| Constraints | Unconstrained, box-only, or nonlinear-inequality-only mode |
| Parameters | All four dense backends, with `f32` or `f64` |

## When to use it

Use MADS when a local model based on derivatives or interpolation would be
hard to fit. A poll can take up to $2n$ evaluations around one point in $n$
dimensions. For expensive evaluations of a smooth objective, compare
[NEWUOA](../newuoa/) or [BOBYQA](../bobyqa/).

## How it works

Imagine laying a grid around the point you want to improve. MADS tries
a few grid points nearby and can stop the poll as soon as one is better.
Write $x$ for the center of the poll, $\Delta_m$ for the mesh spacing, and
$d_1,\ldots,d_n$ for the directions. The trials have the form
$x\pm\Delta_m d_j$. Basin builds an orthogonal basis of integer directions
using a Halton sequence and a Householder reflection, so the poll can
change orientation as the mesh gets finer.

A successful poll coarsens the mesh and a failed poll refines it. The mesh
size $\Delta_m$ can shrink faster than the poll size. This makes more
directions available as the search refines. See
[Audet and Dennis (2006)](#ref-audet-dennis-2006),
[the 2008 erratum](#ref-audet-custodio-dennis-2008), and
[Abramson et al. (2009)](#ref-abramson-audet-dennis-le-digabel-2009).

## Example

The absolute-value valley below has a corner at its minimum, $(1,2)$.
The solver searches it using objective values alone.

<<< ../../../../../../crates/basin/examples/solver_guides/mads.rs

[View `mads.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/mads.rs)

## Practical considerations

`Mads::new()` runs an unconstrained poll. Select `.bounded()` for box
bounds or `.constrained()` for a declaration containing only nonlinear
inequalities. The box mode projects the start and skips trials outside the
box. The progressive barrier can start infeasible and search around both
feasible and infeasible points. Its violation measure is

$$
h(x)=\sum_j \max(c_j(x),0)^2.
$$

As the search proceeds, the barrier lowers the amount of violation it
admits. [Audet and Dennis (2009)](#ref-audet-dennis-2009)

### Progressive barrier example

Start outside the unit disk and minimize a quadratic whose constrained
minimum is $(1,0)$.

<<< ../../../../../../crates/basin/examples/solver_guides/mads_constrained.rs

[View `mads_constrained.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/mads_constrained.rs)

## Implementation

The progressive-barrier mode reports $h(x)$ with its selected point in
`SelectedState`. Return finite constraint residuals and use the callback's
error type for failed evaluations. The unconstrained and box modes report
their incumbents through `PointState`.

<References
    :entries='[
        "audet-dennis-2006",
        "audet-custodio-dennis-2008",
        "abramson-audet-dennis-le-digabel-2009",
        "audet-dennis-2009",
    ]'
/>
