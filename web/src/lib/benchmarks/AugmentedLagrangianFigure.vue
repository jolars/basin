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

const formatCalls = new Intl.NumberFormat("en-US").format;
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

    <details>
        <summary>Returned solutions and evaluation counts</summary>
        <div v-for="result in data.results" :key="result.library">
            <p>
                <strong>{{ result.library }}</strong>
                <template v-if="result.first_target_call === null">
                    missed the target.
                </template>
                <template v-else>
                    reached the target after
                    {{ formatCalls(result.first_target_call) }} objective calls.
                </template>
                The run ended with <code>{{ result.stop }}</code> after
                {{ formatCalls(result.objective_calls) }} objective calls,
                {{ formatCalls(result.gradient_calls) }} gradient calls,
                {{ formatCalls(result.equality_calls) }} equality evaluations,
                and {{ formatCalls(result.equality_derivative_calls) }} uses of
                the equality derivative.
            </p>
            <p v-if="result.returned">
                The returned point had an equality residual of
                {{ result.returned.feasibility.toExponential(2) }}, a projected
                gradient norm of
                {{ result.returned.stationarity.toExponential(2) }}, and an
                absolute objective gap of
                {{ result.returned.objective_gap.toExponential(2) }}.
            </p>
        </div>
    </details>
</template>
