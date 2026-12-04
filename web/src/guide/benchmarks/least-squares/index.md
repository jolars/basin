<script setup lang="ts">
    import CompetitorFigure from "#lib/benchmarks/CompetitorFigure.vue";
    import DoglegFigure from "#lib/benchmarks/DoglegFigure.vue";
    import { COMPETITOR_BENCHMARKS as data } from "#lib/data/competitors.ts";
    import trf from "#lib/data/trf-competitor-benchmarks.json";

    const lmVersion = data.versions["levenberg-marquardt"];
</script>

# Nonlinear least squares

Compare Levenberg–Marquardt on an exponential fit, Powell dogleg on NIST’s
BoxBOD regression problem, and trust-region reflective on two bounded fits.

## Levenberg–Marquardt

Basin {{ data.versions.basin }} and
[levenberg-marquardt](https://docs.rs/levenberg-marquardt/latest/levenberg_marquardt/)
{{ lmVersion }} jointly fit 16 exponential response curves. Each curve has an
amplitude and a decay rate, giving 32 parameters. Each has 256 exact
observations at evenly spaced times in $[0,4]$, giving 4,096 residuals. For
curve $k = 0,\ldots,15$, the true parameters are $a_k = 100\,000 + 1\,000k$ and
$b_k = -1 - 0.02k$. Every pair starts at $(50\,000,-0.3)$.

Both use nalgebra {{ data.versions.nalgebra }}, the same analytic Jacobian, column
scaling, pivoted QR, and an initial scaled step-bound factor of 100. Although
curves have separate parameters, the harness supplies a single dense Jacobian
and both libraries solve the complete dense least-squares system. This tests the
dense QR path, rather than a specialized solver that exploits the blocks.

Function-reduction, orthogonality, and scaled-radius tolerances are 30 times
`f64` machine epsilon, about $6.66 \times 10^{-15}$. Basin uses trust-region
damping and disables its absolute-gradient and unscaled-step checks. Both have a
330-residual-call budget; Basin also has a 200-iteration safety cap.

<CompetitorFigure solver="lm" problem="exp_fit" />

The curve records the best objective seen at residual evaluations, including
rejected trials. Internal damping searches and acceptance rules still differ
from the reference's MINPACK path.

## Powell dogleg on NIST least squares

The plot shows the first published start for BoxBOD, one of the 27 NIST
Statistical Reference Datasets for nonlinear regression. All three
configurations use the same residuals and analytic Jacobian, with `f64` and
nalgebra 0.34.

Basin's dogleg uses the Gauss–Newton least-squares model, with Cholesky on
$J^\top J$ and a Cauchy step if the solve fails. The
[`dogleg` 0.1.1 crate](https://docs.rs/dogleg/0.1.1/dogleg/) uses an SVD of
the Jacobian. The unscaled configuration shares Basin's Euclidean trust region
and initial radius of 1. The default configuration uses the crate's own
scaling and initial radius. Each implementation applies its own acceptance
and stopping rules.

<DoglegFigure />

[Benchmark methodology and reproduction](https://github.com/jolars/basin/blob/main/web/README.md#competitors)

## Trust-region reflective

Basin is built from the source checkout at package version
{{ trf.versions.basin }} and uses its dense `Vec<f64>` backend.
[`rmpfit`](https://docs.rs/rmpfit/2.0.3/rmpfit/) {{ trf.versions.rmpfit }}
uses bounded Levenberg–Marquardt. Both solve the same problems in Rust with
analytic Jacobians and identical starting points and bounds.

- **Bounded exponential fit.** Fit $a\exp(-bt)+c$ to 80 exact observations.
  The solution lies inside the box at $(3, 0.65, 0.25)$, with residual sum
  of squares (RSS) of zero.
- **Active-bound fit.** Minimize the sum of squares of $a^2-4$, $b-a$, and
  $c-3$ with $0.25 \le a \le 1$. The minimum is at $(1,1,3)$, with RSS of 9.

TRF checks a bound-scaled gradient and relative changes in cost and
parameters. `rmpfit` checks orthogonality, relative reduction, and the scaled
step bound. The thresholds are all $10^{-10}$. Each solve has a budget of
20,000 residual evaluations and a 2,000-iteration cap. The residual counts
include evaluations inside `rmpfit`’s Jacobian callback.

<table>
    <thead>
        <tr>
            <th scope="col">Fit</th>
            <th scope="col">Solver</th>
            <th scope="col">Solve time (µs)</th>
            <th scope="col">Residual calls</th>
            <th scope="col">Jacobian calls</th>
            <th scope="col">RSS</th>
            <th scope="col">Accuracy target</th>
        </tr>
    </thead>
    <tbody>
        <template v-for="comparison in trf.comparisons" :key="comparison.name">
            <tr v-for="result in comparison.results" :key="result.solver">
                <td>{{ comparison.name }}</td>
                <th scope="row">{{ result.solver }}</th>
                <td v-if="result.timing">
                    {{ result.timing.median_us.toFixed(2) }}
                    ({{ result.timing.p25_us.toFixed(2) }}–{{ result.timing.p75_us.toFixed(2) }})
                </td>
                <td v-else>Unavailable</td>
                <td>{{ result.calls.residual_calls }}</td>
                <td>{{ result.calls.jacobian_calls }}</td>
                <td>{{ result.quality?.rss.toPrecision(3) ?? "Unavailable" }}</td>
                <td>{{ result.meets_target ? "Met" : "Missed" }}</td>
            </tr>
        </template>
    </tbody>
</table>

The time is the median per solve, with the middle 50% of samples in
parentheses. Measurements use {{ trf.samples }} paired batches on one thread
on the {{ trf.environment.cpu ?? trf.environment.arch }}. Timing includes
solver initialization and callbacks.

A fit meets the accuracy target when the independently checked parameter
error is at most $10^{-6}$, absolute RSS error is at most $10^{-8}$, bound
violation is at most $10^{-12}$, and the projected gradient infinity norm is
at most $10^{-6}$.

<details>
    <summary>Solver stop reasons</summary>
    <ul>
        <template v-for="comparison in trf.comparisons" :key="comparison.name">
            <li v-for="result in comparison.results" :key="result.solver">
                {{ comparison.name }}, {{ result.solver }} finished with <code>{{ result.stop }}</code>.
            </li>
        </template>
    </ul>
</details>

[Reproduce the TRF benchmark](https://github.com/jolars/basin/blob/main/web/README.md#trust-region-reflective)
