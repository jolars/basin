<script setup lang="ts">
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import { formatDuration } from "#lib/data/benchmarks.ts";
import { LIBRARY_COLORS } from "#lib/data/competitors.ts";
import data from "#lib/data/bobyqa-benchmarks.json";

const comparisons = data.comparisons.map((comparison) => ({
    ...comparison,
    series: comparison.results.map((result) => ({
        label: result.library,
        color:
            result.library === "Basin"
                ? LIBRARY_COLORS.basin
                : LIBRARY_COLORS.nlopt,
        points: result.points.map(([evaluation, gap]) => ({
            evaluation,
            subopt: Math.max(gap, 1e-16),
        })),
    })),
}));
</script>

<template>
    <figure
        v-for="comparison in comparisons"
        :key="comparison.name"
        class="not-prose mx-auto my-8 w-full max-w-lg"
    >
        <ConvergenceChart
            directLabels
            xScale="linear"
            xUnit="evaluations"
            xLabel="objective evaluations"
            :series="comparison.series"
            :ariaLabel="`${comparison.name}, best feasible objective gap by objective evaluation for Basin and NLopt BOBYQA`"
        />
        <figcaption class="mt-3 text-sm text-stone-500 dark:text-stone-400">
            {{ comparison.name }}. Objective gap target
            {{ comparison.target_gap.toExponential() }}.
        </figcaption>
    </figure>

    <table>
        <thead>
            <tr>
                <th scope="col">Problem</th>
                <th scope="col">Solver</th>
                <th scope="col">Solve time</th>
                <th scope="col">Objective calls</th>
                <th scope="col">Final objective gap</th>
                <th scope="col">Final bound violation</th>
                <th scope="col">Stop reason</th>
            </tr>
        </thead>
        <tbody>
            <template v-for="comparison in comparisons" :key="comparison.name">
                <tr v-for="result in comparison.results" :key="result.library">
                    <td>{{ comparison.name }}</td>
                    <th scope="row">{{ result.library }}</th>
                    <td>
                        {{ formatDuration(result.timing.median_us * 1000) }}
                        ({{ formatDuration(result.timing.p25_us * 1000) }}–{{
                            formatDuration(result.timing.p75_us * 1000)
                        }})
                    </td>
                    <td>{{ result.objective_calls }}</td>
                    <td>
                        {{
                            (result.cost - comparison.optimum).toExponential(2)
                        }}
                    </td>
                    <td>{{ result.bound_violation.toExponential(2) }}</td>
                    <td>
                        <code>{{ result.stop }}</code>
                    </td>
                </tr>
            </template>
        </tbody>
    </table>

    <p>
        Timings show the median per solve and the middle 50% of samples across
        {{ data.samples }} paired batches on the
        {{ data.environment.cpu ?? data.environment.arch }}.
    </p>
</template>
