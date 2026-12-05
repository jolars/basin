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
    <figure class="not-prose mx-auto my-8 w-full max-w-lg">
        <ConvergenceChart
            :series="series"
            directLabels
            xUnit="time"
            xLabel="elapsed time"
            yLabel="best error relative to target"
            ariaLabel="Best error relative to target over time for Basin and NLopt augmented Lagrangian methods"
        />
        <figcaption class="text-sm text-stone-600 dark:text-stone-400">
            A value of 1 or less meets all three accuracy thresholds.
        </figcaption>
    </figure>

    <table>
        <thead>
            <tr>
                <th scope="col">Solver</th>
                <th scope="col">Objective calls to target</th>
                <th scope="col">Objective calls</th>
                <th scope="col">Gradient calls</th>
                <th scope="col">Equality evaluations</th>
                <th scope="col">Equality derivative uses</th>
                <th scope="col">Stop reason</th>
            </tr>
        </thead>
        <tbody>
            <tr v-for="result in data.results" :key="result.library">
                <th scope="row">{{ result.library }}</th>
                <td>
                    {{
                        result.first_target_call === null
                            ? "Missed"
                            : formatCalls(result.first_target_call)
                    }}
                </td>
                <td>{{ formatCalls(result.objective_calls) }}</td>
                <td>{{ formatCalls(result.gradient_calls) }}</td>
                <td>{{ formatCalls(result.equality_calls) }}</td>
                <td>{{ formatCalls(result.equality_derivative_calls) }}</td>
                <td>
                    <code>{{ result.stop }}</code>
                </td>
            </tr>
        </tbody>
    </table>

    <table>
        <caption>
            Accuracy at the returned point
        </caption>
        <thead>
            <tr>
                <th scope="col">Solver</th>
                <th scope="col">Equality residual</th>
                <th scope="col">Projected gradient norm</th>
                <th scope="col">Absolute objective gap</th>
            </tr>
        </thead>
        <tbody>
            <tr v-for="result in data.results" :key="result.library">
                <th scope="row">{{ result.library }}</th>
                <td>
                    {{ result.returned?.feasibility.toExponential(2) ?? "—" }}
                </td>
                <td>
                    {{ result.returned?.stationarity.toExponential(2) ?? "—" }}
                </td>
                <td>
                    {{ result.returned?.objective_gap.toExponential(2) ?? "—" }}
                </td>
            </tr>
        </tbody>
    </table>
</template>
