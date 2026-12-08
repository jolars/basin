<script setup lang="ts">
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import traces from "#lib/data/dogleg-convergence.json";

const configurations = [
    { id: "basin-dogleg", label: "Basin dogleg", color: "#6366f1" },
    { id: "dogleg-unscaled", label: "dogleg unscaled", color: "#b45309" },
    { id: "dogleg-default", label: "dogleg default", color: "#be185d" },
] as const;

const series = configurations.map(({ id, label, color }) => ({
    label,
    color,
    points: traces[id].map(([tNs, subopt]) => ({
        tNs,
        subopt,
    })),
}));
</script>

<template>
    <figure class="benchmark-figure not-prose my-8 w-full max-w-lg">
        <ConvergenceChart
            :series="series"
            yLabel="Relative RSS gap"
            ariaLabel="BoxBOD start 1 convergence, relative residual sum of squares gap over time for three dogleg configurations"
        ></ConvergenceChart>
        <ul class="mt-2 flex flex-wrap justify-center gap-x-4 gap-y-1 text-sm">
            <template v-for="{ id, label, color } in configurations" :key="id">
                <li class="flex items-center gap-2">
                    <span
                        class="h-0.5 w-4"
                        :style="{ backgroundColor: color }"
                    ></span>
                    {{ label }}
                </li>
            </template>
        </ul>
        <figcaption class="mt-3 text-sm text-stone-500 dark:text-stone-400">
            Three dogleg configurations on BoxBOD from the first NIST starting
            point. The gap measures the difference from the reference residual
            sum of squares relative to that reference. Each curve includes
            improvements found at rejected trials and ends at the last residual
            evaluation. Gaps below 1e-12 appear at 1e-12.
        </figcaption>
    </figure>
</template>
