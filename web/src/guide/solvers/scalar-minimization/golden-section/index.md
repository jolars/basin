<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Golden-section search

Golden-section search narrows an interval by comparing the objective at
two interior points. The placement lets it reuse one of the values after
each reduction.

[API
reference](https://docs.rs/basin/latest/basin/solver/golden_section/struct.GoldenSection.html)

| Property | Requirement |
| --- | --- |
| Objective | A deterministic scalar function |
| Evaluations | `CostFunction` |
| Search | Local interval reduction, ideally on a unimodal function |
| Constraints | Scalar box bounds with finite `lower < upper` |
| Parameters | Scalar `f32` or `f64`, without optional features |

## When to use it

Use golden-section search for a unimodal scalar function, including one
with a kink at its minimum. For a smooth objective, [Brent](../brent/)
can take advantage of parabolic interpolation.

## How it works

Imagine the objective decreases toward a minimum and then
increases. If the left of two interior points has a smaller
value, we can discard the interval beyond the point on the right.
The trick is choosing the two points so we can reuse one of the
evaluations after cutting the interval. For $[a,b]$, let
$r=(\sqrt{5}-1)/2$ and place the points at

$$
c=a+(1-r)(b-a),\qquad d=a+r(b-a).
$$

If $f(c)\le f(d)$, retain $[a,d]$. Otherwise, retain $[c,b]$. For a
unimodal function this comparison keeps a minimum within the interval.
The width is multiplied by $r$ and one interior point falls at the
right place in the new interval because $1-r=r^2$.
See [Kiefer (1953)](#ref-kiefer-1953) and
[Press et al. (1992), Section 10.1](#ref-press-etal-1992).

## Example

Restrict $(x-2)^2$ to $[3,5]$. The minimizer is the lower endpoint, and
the search approaches it from inside the interval.

<<< ../../../../../../crates/basin/examples/solver_guides/golden_section.rs

[View `golden_section.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/golden_section.rs)

## Benchmarks

We compare golden-section search in Basin and argmin on two
functions that each have a single minimum. One is the quadratic
$(x-2)^2$. The other is $d^2(1+d+d^2)$ with $d=x-1.25$, a quartic
that rises at different rates on the two sides of the minimum.

See the [benchmark README](https://github.com/jolars/basin/blob/main/web/README.md#scalar-methods)
for details on the comparison.

## Implementation

The bounds determine the first two probes, regardless of the starting
value in `PointState`. After those two evaluations, each step needs one
more. Read `selected_record()` for the lowest objective seen during
the search.

<References :entries='["kiefer-1953", "press-etal-1992"]' />
