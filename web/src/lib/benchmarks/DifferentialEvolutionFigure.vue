<script setup lang="ts">
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import { LIBRARY_COLORS } from "#lib/data/competitors.ts";
import data from "#lib/data/de-benchmarks.json";

const colors: Record<string, string> = {
    Basin: LIBRARY_COLORS.basin,
    optibo: "#14b8a6",
    "math-differential-evolution": LIBRARY_COLORS.nlopt,
};

const charts = data.comparisons.map((comparison) => ({
    ...comparison,
    series: comparison.results.map((result) => ({
        label: result.library,
        color: colors[result.library],
        dashed: result.library === "optibo",
        points: result.points.map(([tNs, gap]) => ({
            tNs,
            subopt: Math.max(gap, 1e-16),
        })),
    })),
}));
</script>

<template>
    <div class="not-prose my-8 grid gap-6 sm:grid-cols-2">
        <figure v-for="chart in charts" :key="chart.name" class="min-w-0">
            <figcaption class="text-center text-sm font-medium">
                {{ chart.name }} ({{ chart.dimension }}D)
            </figcaption>
            <ConvergenceChart
                directLabels
                xScale="linear"
                yLabel="median best objective gap"
                :series="chart.series"
                :ariaLabel="`${chart.name}, median best objective gap versus elapsed time for ${chart.series.map((series) => series.label).join(', ')}`"
            />
        </figure>
    </div>
</template>
