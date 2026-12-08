<script setup lang="ts">
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import { LIBRARY_COLORS } from "#lib/data/competitors.ts";
import data from "#lib/data/direct-benchmarks.json";

const plottedProblems = ["Styblinski–Tang (6D)", "Shifted Ackley (6D)"];
const charts = data
    .filter(({ name }) => plottedProblems.includes(name))
    .map((comparison) => ({
        ...comparison,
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
            yLabel="Best objective gap"
            :series="chart.series"
            :ariaLabel="`${chart.name}, best objective gap over time for Basin and NLopt DIRECT`"
        />
        <figcaption class="mt-3 text-sm text-stone-500 dark:text-stone-400">
            Basin and NLopt DIRECT on {{ chart.name }}. Each curve tracks the
            best objective gap within the shared evaluation budget. A gap of
            {{ chart.target_gap.toExponential() }} or less meets the target.
        </figcaption>
    </figure>

    <details>
        <summary>Objective calls and final gaps</summary>
        <div v-for="comparison in data" :key="comparison.name">
            <p>
                <strong>{{ comparison.name }}</strong>
            </p>
            <ul>
                <li v-for="result in comparison.results" :key="result.library">
                    <strong>{{ result.library }}</strong>
                    <template v-if="result.first_target_call === null">
                        missed the target.
                    </template>
                    <template v-else>
                        reached the target after
                        {{ formatCalls(result.first_target_call) }} calls.
                    </template>
                    The best gap within budget was
                    {{ result.points.at(-1)?.[1].toExponential(2) }}. The run
                    ended with <code>{{ result.stop }}</code> after
                    {{ formatCalls(result.objective_calls) }} calls.
                </li>
            </ul>
        </div>
    </details>
</template>
