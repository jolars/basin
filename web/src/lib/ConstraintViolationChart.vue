<script setup lang="ts">
import { computed } from "vue";
import { placeLineLabels } from "./lineLabels";
import TrajectoryLabels from "./TrajectoryLabels.vue";
import { linearTimeAxis } from "./timeAxis";

type Series = {
    label: string;
    color: string;
    points: { tNs: number; violation: number }[];
};

let {
    series,
    tolerance,
    ariaLabel = "Trial constraint violation against time",
} = defineProps<{
    series: Series[];
    tolerance: number;
    ariaLabel?: string;
}>();

const W = 380;
const H = 236;
const left = 66;
const right = 16;
const top = 14;
const bottom = 42;
const width = W - left - right;
const height = H - top - bottom;
const baseline = top + height;

const chart = computed(() => {
    const points = series.flatMap((s) => s.points);
    const {
        x,
        ticks: xTicks,
        unit,
    } = linearTimeAxis(Math.max(...points.map((p) => p.tNs)), left, width);
    const maxViolation = Math.max(tolerance, ...points.map((p) => p.violation));
    const upperExponent = Math.ceil(Math.log10(maxViolation));
    const upper = 10 ** upperExponent;

    // A linear region preserves zero and shows the feasibility threshold.
    // Above it, decades keep large infeasible excursions in the same view.
    const scale = (v: number) =>
        v <= tolerance ? v / tolerance : 1 + Math.log10(v / tolerance);
    const y = (violation: number) =>
        baseline - (scale(violation) / scale(upper)) * height;
    const ticks = [0, tolerance];
    const firstExponent = Math.ceil(Math.log10(tolerance)) + 1;
    const step = Math.max(1, Math.ceil((upperExponent - firstExponent) / 3));
    for (
        let exponent = firstExponent;
        exponent <= upperExponent;
        exponent += step
    ) {
        ticks.push(10 ** exponent);
    }

    const lines = series.map((s) => ({
        label: s.label,
        color: s.color,
        points: s.points.map((p) => ({ x: x(p.tNs), y: y(p.violation) })),
    }));
    const labels = placeLineLabels(lines, {
        left,
        right: W - right,
        top,
        bottom: baseline,
    });

    return {
        lines,
        labels,
        toleranceY: y(tolerance),
        xTicks,
        unit,
        yTicks: ticks.map((value) => {
            const threshold = value === tolerance;
            const [coefficient, exponent] = value
                .toExponential(threshold ? 2 : 0)
                .split("e")
                .map(Number);
            const label =
                value === 0
                    ? "0"
                    : coefficient === 1
                      ? "10"
                      : `${coefficient} × 10`;
            return {
                y: y(value),
                label,
                exponent: value === 0 ? "" : String(exponent).replace("-", "−"),
                threshold,
            };
        }),
    };
});
</script>

<template>
    <svg
        :viewBox="'0 0 ' + W + ' ' + H"
        class="h-auto w-full"
        role="img"
        :aria-label="ariaLabel"
        font-size="12"
    >
        <rect
            :x="left"
            :y="chart.toleranceY"
            :width="width"
            :height="baseline - chart.toleranceY"
            class="fill-stone-100 dark:fill-stone-800"
        ></rect>
        <template v-for="tick in chart.xTicks">
            <line
                :x1="tick.x"
                :x2="tick.x"
                :y1="top"
                :y2="baseline"
                class="stroke-stone-100 dark:stroke-stone-800"
            ></line>
            <text
                :x="tick.x"
                :y="baseline + 18"
                :text-anchor="tick.anchor"
                class="fill-stone-500 dark:fill-stone-400"
            >
                {{ tick.label }}
            </text>
        </template>
        <template v-for="tick in chart.yTicks">
            <line
                :x1="left"
                :x2="W - right"
                :y1="tick.y"
                :y2="tick.y"
                :stroke-dasharray="tick.threshold ? '4 3' : undefined"
                :class="
                    tick.threshold
                        ? 'stroke-stone-500 dark:stroke-stone-400'
                        : 'stroke-stone-200 dark:stroke-stone-800'
                "
            ></line>
            <text
                :x="left - 8"
                :y="tick.y"
                text-anchor="end"
                dominant-baseline="middle"
                class="fill-stone-500 dark:fill-stone-400"
            >
                <tspan>{{ tick.label }}</tspan>
                <tspan
                    v-if="tick.exponent"
                    baseline-shift="super"
                    font-size="8"
                >
                    {{ tick.exponent }}
                </tspan>
            </text>
        </template>
        <polyline
            v-for="line in chart.lines"
            :key="line.label"
            :points="
                line.points
                    .map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`)
                    .join(' ')
            "
            :stroke="line.color"
            stroke-width="2"
            fill="none"
        >
            <title>{{ line.label }}</title>
        </polyline>
        <TrajectoryLabels :labels="chart.labels" />
        <text
            x="14"
            :y="top + height / 2"
            :transform="'rotate(-90 14 ' + (top + height / 2) + ')'"
            text-anchor="middle"
            class="fill-stone-500 dark:fill-stone-400"
        >
            Maximum constraint violation
        </text>
        <text
            :x="left + width / 2"
            :y="H - 4"
            text-anchor="middle"
            class="fill-stone-500 dark:fill-stone-400"
        >
            Time ({{ chart.unit }})
        </text>
    </svg>
</template>
