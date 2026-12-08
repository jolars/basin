<script setup lang="ts">
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import { LIBRARY_COLORS } from "#lib/data/competitors.ts";
import data from "#lib/data/pso-benchmarks.json";

const charts = data.comparisons.map((comparison) => ({
    name: comparison.name,
    series: comparison.results.map((result) => ({
        label: result.library,
        dashed: result.library === "argmin",
        color:
            result.library === "Basin"
                ? LIBRARY_COLORS.basin
                : LIBRARY_COLORS.argmin,
        points: result.points.map(([tNs, gap]) => ({
            tNs,
            subopt: Math.max(gap, 1e-16),
        })),
    })),
}));
</script>

<template>
    <figure
        v-for="chart in charts"
        :key="chart.name"
        class="benchmark-figure not-prose my-8 w-full max-w-lg"
    >
        <ConvergenceChart
            directLabels
            yLabel="Median best objective gap"
            :series="chart.series"
            :ariaLabel="`${chart.name}, median best objective gap versus elapsed time for Basin and argmin particle swarm`"
        />
        <figcaption class="mt-3 text-sm text-stone-500 dark:text-stone-400">
            Particle swarm on {{ chart.name }} with {{ data.dimension }}
            parameters. Each curve shows the median across seeds of the best
            objective gap found by that time.
        </figcaption>
    </figure>
</template>
