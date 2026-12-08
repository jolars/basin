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
    <div class="not-prose my-8 grid gap-6 sm:grid-cols-2">
        <figure v-for="chart in charts" :key="chart.name" class="min-w-0">
            <figcaption class="text-center text-sm font-medium">
                {{ chart.name }}
            </figcaption>
            <ConvergenceChart
                directLabels
                stepped
                yLabel="best objective gap"
                :series="chart.series"
                :ariaLabel="`${chart.name}, best objective gap over time for Basin and NLopt DIRECT`"
            />
            <p class="text-center text-sm text-stone-500 dark:text-stone-400">
                Target gap {{ chart.target_gap.toExponential() }}
            </p>
        </figure>
    </div>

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
