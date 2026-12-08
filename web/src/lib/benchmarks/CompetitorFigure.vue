<script setup lang="ts">
import { computed, ref } from "vue";
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import { BACKEND_LABELS } from "#lib/data/benchmarks.ts";
import {
    COMPETITOR_BENCHMARKS as data,
    DENSE_BACKENDS,
    LIBRARY_COLORS,
    PROBLEM_LABELS,
    SOLVER_LABELS,
    competitorLabel,
    selectCompetitorResults,
    type DenseBackend,
    type Solver,
} from "#lib/data/competitors.ts";

let { solver, problem } = defineProps<{ solver: Solver; problem: string }>();

const caseResults = computed(() =>
    data.results.filter((r) => r.solver === solver && r.problem === problem),
);
const backends = computed(() =>
    DENSE_BACKENDS.filter((backend) =>
        caseResults.value.some(
            (r) => r.library === "basin" && r.backend === backend,
        ),
    ),
);
const selection = ref<DenseBackend>();
const selectedBackend = computed({
    get() {
        if (selection.value && backends.value.includes(selection.value)) {
            return selection.value;
        }
        const preferred =
            solver === "lm" || solver === "cmaes" ? "nalgebra" : "vec";
        return backends.value.includes(preferred)
            ? preferred
            : backends.value[0];
    },
    set(value) {
        selection.value = value;
    },
});
const results = computed(() =>
    selectCompetitorResults(
        caseResults.value,
        selectedBackend.value ? [selectedBackend.value] : [],
    ).map((r) => ({
        points: r.points,
        label: competitorLabel(r),
        color: LIBRARY_COLORS[r.library],
    })),
);
</script>

<template>
    <div class="not-prose my-8">
        <figure class="benchmark-figure w-full max-w-lg">
            <label
                v-if="backends.length > 1"
                class="mx-auto mb-3 flex w-fit items-center gap-2 text-sm font-medium"
            >
                Backend
                <select
                    v-model="selectedBackend"
                    class="benchmark-backend-select"
                >
                    <option
                        v-for="option in backends"
                        :key="option"
                        :value="option"
                    >
                        {{ option === "vec" ? "Vec" : BACKEND_LABELS[option] }}
                    </option>
                </select>
            </label>
            <ConvergenceChart
                directLabels
                :series="results"
                :ariaLabel="`${SOLVER_LABELS[solver]} on ${PROBLEM_LABELS[problem]}: suboptimality vs time for the selected runs`"
            ></ConvergenceChart>
            <figcaption class="mt-3 text-sm text-stone-500 dark:text-stone-400">
                {{ SOLVER_LABELS[solver] }} on
                {{ PROBLEM_LABELS[problem] }} with
                {{ caseResults[0]?.n }} parameters. Each curve tracks the best
                <template v-if="solver === 'cobyla' || solver === 'slsqp'">
                    feasible
                </template>
                objective value recorded so far, expressed as a gap from the
                reference minimum.
            </figcaption>
        </figure>
    </div>
</template>

<style scoped>
.benchmark-backend-select {
    appearance: auto;
    min-width: 7rem;
    min-height: 2rem;
    padding: 0.25rem 0.5rem;
    border: 1px solid var(--vp-c-text-3);
    border-radius: 6px;
    background-color: var(--vp-c-bg);
    color: var(--vp-c-text-1);
    cursor: pointer;
    color-scheme: light;
}

.dark .benchmark-backend-select {
    color-scheme: dark;
}

.benchmark-backend-select:hover {
    border-color: var(--vp-c-brand-1);
}

.benchmark-backend-select:focus {
    outline: 2px solid var(--vp-c-brand-1);
    outline-offset: 2px;
}
</style>
