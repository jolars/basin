<script setup lang="ts">
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import { LIBRARY_COLORS } from "#lib/data/competitors.ts";
import data from "#lib/data/trf-competitor-benchmarks.json";

const charts = data.comparisons.map((comparison) => ({
    name: comparison.name,
    series: comparison.results.map((result) => ({
        label: result.solver,
        color: result.solver === "Basin TRF" ? LIBRARY_COLORS.basin : "#b45309",
        dashed: result.solver === "rmpfit",
        points: result.rss_trace.map(([tNs, rss]) => ({
            tNs,
            subopt: Math.max(rss - comparison.reference_rss, 1e-14),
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
            yLabel="Best RSS gap"
            :series="chart.series"
            :ariaLabel="`${chart.name}, best residual sum of squares gap over time for Basin TRF and rmpfit`"
        />
        <figcaption class="mt-3 text-sm text-stone-500 dark:text-stone-400">
            {{ chart.name }} with Basin TRF and rmpfit. The gap is the best
            residual sum of squares (RSS) seen so far minus the reference RSS.
            Gaps below 10⁻¹⁴ appear at 10⁻¹⁴.
        </figcaption>
    </figure>
</template>
