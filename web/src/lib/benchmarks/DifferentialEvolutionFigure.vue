<script setup lang="ts">
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import { formatDuration } from "#lib/data/benchmarks.ts";
import { LIBRARY_COLORS } from "#lib/data/competitors.ts";
import data from "#lib/data/de-benchmarks.json";

const charts = data.comparisons.map((comparison) => ({
    ...comparison,
    series: comparison.results.map((result) => ({
        label: result.library,
        color: result.library === "Basin" ? LIBRARY_COLORS.basin : "#14b8a6",
        dashed: result.library === "optibo",
        points: result.points.map(([evaluation, gap]) => ({
            evaluation,
            subopt: Math.max(gap, 1e-16),
        })),
    })),
}));

const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });
const timingPairs = charts
    .map((chart) => `${chart.full_budget_pairs} ${chart.name} pairs`)
    .join(", ");
</script>

<template>
    <div class="not-prose my-8 grid gap-6 sm:grid-cols-2">
        <figure v-for="chart in charts" :key="chart.name" class="min-w-0">
            <figcaption class="text-center text-sm font-medium">
                {{ chart.name }} ({{ chart.dimension }}D)
            </figcaption>
            <ConvergenceChart
                directLabels
                xUnit="evaluations"
                xLabel="objective evaluations"
                yLabel="median best objective gap"
                :series="chart.series"
                :ariaLabel="`${chart.name}, median best objective gap by evaluation for Basin and optibo differential evolution`"
            />
        </figure>
    </div>

    <table>
        <thead>
            <tr>
                <th scope="col">Problem</th>
                <th scope="col">Library</th>
                <th scope="col">Target hits</th>
                <th scope="col">Median calls to target</th>
                <th scope="col">Median final gap</th>
                <th scope="col">Median solve time</th>
            </tr>
        </thead>
        <tbody>
            <template v-for="chart in charts" :key="chart.name">
                <tr v-for="result in chart.results" :key="result.library">
                    <td>{{ chart.name }}</td>
                    <th scope="row">{{ result.library }}</th>
                    <td>
                        {{ result.target_hits }} of {{ result.trials.length }}
                    </td>
                    <td>
                        {{
                            result.median_calls_to_target === null
                                ? "—"
                                : number.format(result.median_calls_to_target)
                        }}
                    </td>
                    <td>{{ result.median_final_gap.toExponential(2) }}</td>
                    <td>
                        {{
                            result.median_full_budget_ns === null
                                ? "—"
                                : formatDuration(result.median_full_budget_ns)
                        }}
                    </td>
                </tr>
            </template>
        </tbody>
    </table>
    <p class="text-sm text-stone-500 dark:text-stone-400">
        The target gap is {{ data.target_gap.toExponential() }}. Median calls to
        target use successful runs. Median solve times use seed pairs where both
        libraries used all {{ number.format(data.budget) }} evaluations ({{
            timingPairs
        }}).
    </p>
</template>
