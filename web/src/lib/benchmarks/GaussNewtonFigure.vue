<script setup lang="ts">
import ConvergenceChart from "#lib/ConvergenceChart.vue";
import { LIBRARY_COLORS } from "#lib/data/competitors.ts";
import data from "#lib/data/gauss-newton-benchmarks.json";

const charts = data.comparisons.map((comparison) => ({
    ...comparison,
    series: comparison.results.map((result) => {
        const argmin = result.library === "argmin";
        return {
            label: result.library,
            color: argmin ? LIBRARY_COLORS.argmin : LIBRARY_COLORS.basin,
            dashed: argmin,
            points: result.rss_trace.flatMap((rss, index) =>
                rss === null
                    ? []
                    : [
                          {
                              evaluation: index + 1,
                              subopt: Math.max(
                                  (rss - comparison.reference_rss) /
                                      Math.max(1, comparison.reference_rss),
                                  1e-14,
                              ),
                          },
                      ],
            ),
        };
    }),
}));
</script>

<template>
    <div class="not-prose my-8 grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
        <figure v-for="chart in charts" :key="chart.name" class="min-w-0">
            <p class="text-center text-sm font-medium">{{ chart.name }}</p>
            <ConvergenceChart
                directLabels
                xUnit="evaluations"
                yLabel="scaled RSS gap"
                :series="chart.series"
                :ariaLabel="`${chart.name}, scaled RSS gap by residual evaluation for Basin and argmin Gauss–Newton`"
            />
            <figcaption class="text-sm text-stone-600 dark:text-stone-400">
                <p
                    v-for="result in chart.results"
                    :key="result.library"
                    class="mt-2"
                >
                    <strong>{{ result.library }}</strong>
                    <template v-if="result.timing">
                        took {{ result.timing.median_us.toPrecision(3) }} µs ({{
                            result.timing.p25_us.toPrecision(3)
                        }}–{{ result.timing.p75_us.toPrecision(3) }}
                        µs).
                    </template>
                    <template v-else-if="!result.meets_target">
                        missed the target ({{ result.stop }}).
                    </template>
                    <template v-else>
                        reached the target ({{ result.stop }}).
                    </template>
                    {{ result.residual_calls }} residual and
                    {{ result.jacobian_calls }} Jacobian evaluations.
                </p>
            </figcaption>
        </figure>
    </div>
</template>
