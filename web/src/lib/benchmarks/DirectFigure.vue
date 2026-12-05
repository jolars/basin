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
            points: result.points.map(([evaluation, gap]) => ({
                evaluation,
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
                xUnit="evaluations"
                xLabel="objective evaluations"
                yLabel="best objective gap"
                :series="chart.series"
                :ariaLabel="`${chart.name}, best objective gap by evaluation for Basin and NLopt DIRECT`"
            />
            <p class="text-center text-sm text-stone-500 dark:text-stone-400">
                Target gap {{ chart.target_gap.toExponential() }}
            </p>
        </figure>
    </div>

    <table>
        <thead>
            <tr>
                <th scope="col">Problem</th>
                <th scope="col">Solver</th>
                <th scope="col">Calls to target</th>
                <th scope="col">Best gap within budget</th>
                <th scope="col">Total calls</th>
                <th scope="col">Stop reason</th>
            </tr>
        </thead>
        <tbody>
            <template v-for="comparison in data" :key="comparison.name">
                <tr v-for="result in comparison.results" :key="result.library">
                    <td>{{ comparison.name }}</td>
                    <th scope="row">{{ result.library }}</th>
                    <td>
                        {{
                            result.first_target_call === null
                                ? "Missed"
                                : formatCalls(result.first_target_call)
                        }}
                    </td>
                    <td>{{ result.points.at(-1)?.[1].toExponential(2) }}</td>
                    <td>{{ formatCalls(result.objective_calls) }}</td>
                    <td>
                        <code>{{ result.stop }}</code>
                    </td>
                </tr>
            </template>
        </tbody>
    </table>
</template>
