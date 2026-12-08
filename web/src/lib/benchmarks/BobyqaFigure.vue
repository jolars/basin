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
        points: result.points.map(([tNs, gap]) => ({
            tNs,
            subopt: Math.max(gap, 1e-16),
        })),
    })),
}));
</script>

<template>
    <figure
        v-for="comparison in comparisons"
        :key="comparison.name"
        class="benchmark-figure not-prose my-8 w-full max-w-lg"
    >
        <ConvergenceChart
            directLabels
            :series="comparison.series"
            :ariaLabel="`${comparison.name}, best feasible objective gap over time for Basin and NLopt BOBYQA`"
        />
        <figcaption class="mt-3 text-sm text-stone-500 dark:text-stone-400">
            Basin and NLopt BOBYQA on {{ comparison.name }}. The curves track
            the best feasible objective gap found so far. A gap of
            {{ comparison.target_gap.toExponential() }} or less meets the
            target.
            <ul class="mt-2 space-y-1">
                <li v-for="result in comparison.results" :key="result.library">
                    <strong>{{ result.library }}</strong> took
                    {{ formatDuration(result.timing.median_us * 1000) }}
                    ({{ formatDuration(result.timing.p25_us * 1000) }}–{{
                        formatDuration(result.timing.p75_us * 1000)
                    }}) and used
                    {{ result.objective_calls.toLocaleString("en-US") }}
                    objective calls.
                </li>
            </ul>
        </figcaption>
    </figure>

    <p>
        Timings show the median per solve and the middle 50% of samples across
        {{ data.samples }} paired batches on the
        {{ data.environment.cpu ?? data.environment.arch }}.
    </p>
</template>
