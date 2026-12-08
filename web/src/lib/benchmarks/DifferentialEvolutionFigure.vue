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
    <figure
        v-for="chart in charts"
        :key="chart.name"
        class="benchmark-figure not-prose my-8 w-full max-w-lg"
    >
        <ConvergenceChart
            directLabels
            yLabel="Median best objective gap"
            :series="chart.series"
            :ariaLabel="`${chart.name}, median best objective gap versus elapsed time for ${chart.series.map((series) => series.label).join(', ')}`"
        />
        <figcaption class="mt-3 text-sm text-stone-500 dark:text-stone-400">
            Differential evolution on {{ chart.name }} with
            {{ chart.dimension }} parameters. At each time, the curve takes the
            median of the best gap from each run. Once a run finishes, its final
            gap continues to count toward the median.
        </figcaption>
    </figure>
</template>
