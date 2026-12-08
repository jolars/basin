<script setup lang="ts">
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import data from "#lib/data/augmented-lagrangian-benchmarks.json";
import { LIBRARY_COLORS } from "#lib/data/competitors.ts";

const series = data.results.map((result) => ({
    label: result.library,
    color:
        result.library === "Basin"
            ? LIBRARY_COLORS.basin
            : LIBRARY_COLORS.nlopt,
    points: result.points.map(({ t_ns: tNs, error }) => ({
        tNs,
        subopt: Math.max(error, 1e-12),
    })),
}));
</script>

<template>
    <figure class="benchmark-figure not-prose my-8 w-full max-w-lg">
        <ConvergenceChart
            :series="series"
            directLabels
            yLabel="Best error relative to target"
            ariaLabel="Best error relative to target over time for Basin and NLopt augmented Lagrangian methods"
        />
        <figcaption class="text-sm text-stone-600 dark:text-stone-400">
            Basin and NLopt on a 64-variable quadratic with one equality
            constraint. For each trial, the benchmark divides the equality
            residual, projected gradient norm, and absolute objective gap by
            their respective tolerances and takes the largest ratio. A value of
            1 or less meets all three tolerances.
        </figcaption>
    </figure>
</template>
