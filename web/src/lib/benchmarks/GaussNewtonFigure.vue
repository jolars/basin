<script setup lang="ts">
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import { LIBRARY_COLORS } from "#lib/data/competitors.ts";
import data from "#lib/data/gauss-newton-benchmarks.json";

const charts = data.comparisons.map((comparison) => ({
    name: comparison.name,
    series: comparison.results.map((result) => {
        const argmin = result.library === "argmin";
        return {
            label: result.library,
            color: argmin ? LIBRARY_COLORS.argmin : LIBRARY_COLORS.basin,
            dashed: argmin,
            points: result.rss_trace.flatMap(([tNs, rss]) =>
                rss === null
                    ? []
                    : [
                          {
                              tNs,
                              subopt: Math.max(
                                  (rss - comparison.reference_rss) /
                                      Math.max(1, comparison.reference_rss),
                                  1e-14,
                              ),
                          },
                      ],
            ),
        };
    }),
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
            yLabel="Scaled RSS gap"
            :series="chart.series"
            :ariaLabel="`${chart.name}, scaled RSS gap over time for Basin and argmin Gauss–Newton`"
        />
        <figcaption class="mt-3 text-sm text-stone-500 dark:text-stone-400">
            Gauss–Newton on {{ chart.name }}. Each point compares the residual
            sum of squares (RSS) at one iterate with the reference RSS. The
            plotted gap divides that difference by the larger of 1 and the
            reference RSS.
        </figcaption>
    </figure>
</template>
