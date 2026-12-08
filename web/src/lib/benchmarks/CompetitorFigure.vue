<script setup lang="ts">
import { computed, ref } from "vue";
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import ConstraintViolationChart from "#lib/ConstraintViolationChart.vue";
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
        ...r,
        key: `${r.library}/${r.backend ?? "legacy"}`,
        label: competitorLabel(r),
        color: LIBRARY_COLORS[r.library],
    })),
);
const violations = computed(() =>
    results.value.map((r) => ({
        label: r.label,
        color: r.color,
        points: r.violations ?? [],
    })),
);
</script>

<template>
    <div class="not-prose my-8">
        <template v-if="results.some((r) => r.summary?.verified === false)">
            <p class="mb-4 text-sm text-red-700 dark:text-red-400">
                A returned solution failed the independent accuracy check. See
                the run details below.
            </p>
        </template>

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

        <template v-if="solver === 'cobyla' || solver === 'slsqp'">
            <figure class="benchmark-figure mt-8 w-full max-w-lg">
                <ConstraintViolationChart
                    :tolerance="
                        solver === 'cobyla' ? 1.4901161193847656e-8 : 1e-8
                    "
                    :series="violations"
                    :ariaLabel="`${SOLVER_LABELS[solver]}: trial constraint violation vs time`"
                ></ConstraintViolationChart>
                <figcaption
                    class="mt-3 text-sm text-stone-500 dark:text-stone-400"
                >
                    Constraint violation for {{ SOLVER_LABELS[solver] }} on
                    {{ PROBLEM_LABELS[problem] }}. The plot includes every trial
                    and the returned point. The shaded band marks the
                    feasibility tolerance. The vertical scale is linear inside
                    that band and logarithmic above it.
                </figcaption>
            </figure>
        </template>

        <template v-if="results.some((r) => r.summary)">
            <details
                class="mt-6 rounded-lg border border-stone-200 px-4 py-3 text-sm text-stone-600 dark:border-stone-800 dark:text-stone-300"
            >
                <summary class="cursor-pointer font-medium">
                    Returned solutions and evaluation counts
                </summary>
                <template v-for="r in results" :key="r.key">
                    <template v-if="r.summary">
                        <p class="mt-3">
                            <strong>{{ r.label }}</strong>
                            <template v-if="r.seed !== undefined"
                                >seed {{ r.seed }};</template
                            >
                            {{ r.summary.status }}. Independent accuracy check
                            {{ r.summary.verified ? "passed" : "failed" }}.
                            Returned ({{
                                r.summary.point
                                    .slice(0, 6)
                                    .map(
                                        (x) => x?.toPrecision(6) ?? "nonfinite",
                                    )
                                    .join(", ")
                            }}{{ r.n > 6 ? ", …" : "" }}), objective
                            {{
                                r.summary.cost?.toExponential(3) ?? "nonfinite"
                            }}.
                            <template v-if="solver === 'lm'">
                                {{ r.summary.residualCalls }} residual and
                                {{ r.summary.jacobianCalls }} Jacobian calls. </template
                            ><template v-else-if="solver === 'lbfgsb'">
                                {{ r.summary.iterations }} iterations;
                                {{ r.summary.objectiveCalls }} objective and
                                {{ r.summary.gradientCalls }} gradient calls
                                (fused); bound violation
                                {{
                                    r.summary.violation?.toExponential(3) ??
                                    "nonfinite"
                                }}; projected-gradient norm
                                {{
                                    r.summary.projectedGradient?.toExponential(
                                        3,
                                    ) ?? "nonfinite"
                                }}. </template
                            ><template
                                v-else-if="
                                    solver === 'bfgs' ||
                                    solver === 'nonlinear_cg'
                                "
                            >
                                {{ r.summary.iterations }} iterations;
                                {{ r.summary.objectiveCalls }} objective and
                                {{ r.summary.gradientCalls }} gradient calls. </template
                            ><template v-else-if="solver === 'cmaes'">
                                {{ r.summary.iterations }} sampled generations;
                                {{ r.summary.objectiveCalls }} objective calls. </template
                            ><template v-else>
                                Violation
                                {{
                                    r.summary.violation?.toExponential(3) ??
                                    "nonfinite"
                                }};
                                <template v-if="solver === 'slsqp'">
                                    {{ r.summary.gradientCalls }} gradient
                                    calls;
                                </template>
                                {{ r.summary.objectiveCalls }} objective and
                                {{ r.summary.constraintCalls }} constraint calls
                                ({{
                                    r.library === "basin"
                                        ? solver === "cobyla"
                                            ? "vector callbacks, including bounds"
                                            : "vector callbacks"
                                        : "scalar nonlinear callbacks; native bounds excluded"
                                }}).
                            </template>
                        </p>
                    </template>
                </template>
            </details>
        </template>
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
