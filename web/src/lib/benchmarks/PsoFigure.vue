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
    <div class="not-prose my-8 grid gap-6 sm:grid-cols-2">
        <figure v-for="chart in charts" :key="chart.name" class="min-w-0">
            <figcaption class="text-center text-sm font-medium">
                {{ chart.name }} ({{ data.dimension }}D)
            </figcaption>
            <ConvergenceChart
                directLabels
                xScale="linear"
                yLabel="median best objective gap"
                :series="chart.series"
                :ariaLabel="`${chart.name}, median best objective gap versus elapsed time for Basin and argmin particle swarm`"
            />
        </figure>
    </div>

    <table>
        <thead>
            <tr>
                <th scope="col">Problem</th>
                <th scope="col">Solver</th>
                <th scope="col">Target gap</th>
                <th scope="col">Runs reaching target</th>
                <th scope="col">Median final gap</th>
            </tr>
        </thead>
        <tbody>
            <template v-for="chart in charts" :key="chart.name">
                <tr v-for="result in chart.results" :key="result.library">
                    <td>{{ chart.name }}</td>
                    <th scope="row">{{ result.library }}</th>
                    <td>{{ chart.target_gap.toExponential() }}</td>
                    <td>
                        {{
                            result.trials.filter(
                                (trial) => trial.calls_to_target !== null,
                            ).length
                        }}
                        of {{ result.trials.length }}
                    </td>
                    <td>{{ result.points.at(-1)?.[1].toExponential(2) }}</td>
                </tr>
            </template>
        </tbody>
    </table>
    <p class="text-sm text-stone-500 dark:text-stone-400">
        {{ data.swarm_size }} particles and {{ formatCalls(data.budget) }}
        objective evaluations per run, including initialization.
    </p>
</template>
