<script setup lang="ts">
import { computed, ref } from "vue";
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import ConstraintViolationChart from "#lib/ConstraintViolationChart.vue";
import { BACKEND_COLORS, BACKEND_LABELS } from "#lib/data/benchmarks.ts";
import {
    COMPETITOR_BENCHMARKS as data,
    DENSE_BACKENDS,
    LIBRARY_COLORS,
    LIBRARY_LABELS,
    PROBLEM_LABELS,
    SOLVER_LABELS,
    selectCompetitorResults,
    type DenseBackend,
    type Solver,
} from "#lib/data/competitors.ts";

let { solver, problem } = defineProps<{ solver: Solver; problem: string }>();

const referenceColors = {
    ...LIBRARY_COLORS,
    slsqp: "#16a34a",
    nlopt: "#9333ea",
    "levenberg-marquardt": "#64748b",
    cmaes: "#64748b",
};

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
const selection = ref<DenseBackend[]>();
const selectedBackends = computed({
    get() {
        if (selection.value) {
            return selection.value.filter((backend) =>
                backends.value.includes(backend),
            );
        }
        const preferred =
            solver === "lm" || solver === "cmaes" ? "nalgebra" : "vec";
        const initial = backends.value.includes(preferred)
            ? preferred
            : backends.value[0];
        return initial ? [initial] : [];
    },
    set(value) {
        selection.value = value;
    },
});
const results = computed(() =>
    selectCompetitorResults(caseResults.value, selectedBackends.value).map(
        (r) => {
            const backend = r.backend === "native" ? undefined : r.backend;
            const library = LIBRARY_LABELS[r.library];
            return {
                ...r,
                key: `${r.library}/${r.backend ?? "legacy"}`,
                label: backend
                    ? `${library} ${BACKEND_LABELS[backend]}`
                    : library,
                color:
                    backend && (r.library === "basin" || r.library === "argmin")
                        ? BACKEND_COLORS[backend]
                        : referenceColors[r.library],
                dashed: r.library !== "basin",
            };
        },
    ),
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
            <fieldset v-if="backends.length > 1" class="mb-3">
                <legend class="mb-2 text-sm font-medium">Basin backends</legend>
                <div class="flex flex-wrap gap-2">
                    <label
                        v-for="option in backends"
                        :key="option"
                        class="inline-flex cursor-pointer items-center gap-2 rounded-md border border-stone-300 px-2.5 py-1.5 text-sm dark:border-stone-700"
                        :class="{
                            'bg-stone-100 dark:bg-stone-800':
                                selectedBackends.includes(option),
                        }"
                    >
                        <input
                            v-model="selectedBackends"
                            type="checkbox"
                            :value="option"
                            :style="{ accentColor: BACKEND_COLORS[option] }"
                            class="size-4"
                        />
                        {{ BACKEND_LABELS[option] }}
                    </label>
                </div>
            </fieldset>
            <ConvergenceChart
                :directLabels="results.length <= 4"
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
                <ul class="mt-2 flex flex-wrap gap-x-4 gap-y-1">
                    <li
                        v-for="r in results"
                        :key="r.key"
                        class="inline-flex items-center gap-1.5"
                    >
                        <span
                            aria-hidden="true"
                            class="w-4 shrink-0 border-t-2"
                            :class="r.dashed ? 'border-dashed' : 'border-solid'"
                            :style="{ borderColor: r.color }"
                        ></span>
                        <span>
                            <strong>{{ r.label }}</strong>
                            {{
                                r.backend === "native"
                                    ? "built-in"
                                    : r.backendVersion
                            }}
                        </span>
                    </li>
                </ul>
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
