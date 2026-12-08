<script setup lang="ts">
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import { LIBRARY_COLORS } from "#lib/data/competitors.ts";
import data from "#lib/data/pso-benchmarks.json";

const charts = data.comparisons.map((comparison) => ({
    ...comparison,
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

const formatCalls = new Intl.NumberFormat("en-US").format;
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
            objective gap found by that time. A gap of
            {{ chart.target_gap.toExponential() }} or less meets the target.
        </figcaption>
        <ul class="mt-1 space-y-1 text-sm text-stone-600 dark:text-stone-400">
            <li v-for="result in chart.results" :key="result.library">
                <strong>{{ result.library }}</strong> reached the target in
                {{
                    result.trials.filter(
                        (trial) => trial.calls_to_target !== null,
                    ).length
                }}
                of {{ result.trials.length }} runs. The median final gap was
                {{ result.points.at(-1)?.[1].toExponential(2) }}.
            </li>
        </ul>
    </figure>

    <p class="text-sm text-stone-500 dark:text-stone-400">
        {{ data.swarm_size }} particles and {{ formatCalls(data.budget) }}
        objective evaluations per run, including initialization.
    </p>
</template>
