<script setup lang="ts">
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import { LIBRARY_COLORS } from "#lib/data/competitors.ts";
import data from "#lib/data/bobyqa-benchmarks.json";

const comparisons = data.comparisons.map((comparison) => ({
    name: comparison.name,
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
            the best feasible objective gap found so far.
        </figcaption>
    </figure>
</template>
