<script setup lang="ts">
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import data from "#lib/data/barrier-method-benchmarks.json";
import { LIBRARY_COLORS } from "#lib/data/competitors.ts";

const colors = { Basin: LIBRARY_COLORS.basin, POUNCE: "#0d9488" };
const target = { label: "Target", color: "#78716c" };

const comparisons = data.map((comparison) => {
    const series = comparison.results.map((result) => ({
        label: result.solver,
        color: result.solver === "Basin" ? colors.Basin : colors.POUNCE,
        points: result.points.flatMap(({ t_ns: tNs, error }, index, points) => {
            const point = { tNs, subopt: Math.max(error, 1e-12) };
            const previous = points[index - 1];
            return previous
                ? [{ tNs, subopt: Math.max(previous.error, 1e-12) }, point]
                : [point];
        }),
    }));
    const end = Math.max(
        ...series.flatMap(({ points }) => points.map(({ tNs }) => tNs)),
    );
    return {
        start: comparison.start,
        series: [
            ...series,
            {
                ...target,
                dashed: true,
                points: [
                    { tNs: 0, subopt: 1 },
                    { tNs: end, subopt: 1 },
                ],
            },
        ],
    };
});
</script>

<template>
    <figure class="benchmark-figure not-prose my-8 w-full">
        <div class="grid gap-4 sm:grid-cols-2">
            <div v-for="comparison in comparisons" :key="comparison.start">
                <p
                    class="text-center text-sm font-medium first-letter:uppercase"
                >
                    {{ comparison.start }} start
                </p>
                <ConvergenceChart
                    :series="comparison.series"
                    yLabel="Best error relative to target"
                    :ariaLabel="`Best error relative to target over time for Basin and POUNCE, ${comparison.start} start`"
                />
            </div>
        </div>
        <ul class="mt-2 flex flex-wrap justify-center gap-x-4 gap-y-1 text-sm">
            <li
                v-for="(color, solver) in colors"
                :key="solver"
                class="flex items-center gap-2"
            >
                <span
                    class="h-0.5 w-4"
                    :style="{ backgroundColor: color }"
                ></span>
                {{ solver }}
            </li>
            <li class="flex items-center gap-2">
                <span
                    class="w-4 border-t-2 border-dashed"
                    :style="{ borderColor: target.color }"
                ></span>
                {{ target.label }}
            </li>
        </ul>
        <figcaption class="mt-3 text-sm text-stone-600 dark:text-stone-400">
            Each curve tracks the lowest error seen so far. The score is the
            largest of the constraint violation, projected gradient norm, and
            absolute objective gap, each divided by its tolerance. A score of 1
            or less meets all three targets.
        </figcaption>
    </figure>
</template>
