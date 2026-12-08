<script setup lang="ts">
import { computed } from "vue";
import { placeLineLabels } from "./lineLabels";
import { linearTimeAxis } from "./timeAxis";

type Point = {
    tNs: number;
    subopt: number;
};
type Series = {
    label: string;
    color: string;
    points: Point[];
    dashed?: boolean;
};

let {
    series,
    ariaLabel = "convergence chart",
    yLabel = "Suboptimality f(x) − f*",
    /** Drop the per-chart axis titles ("Suboptimality f(x) − f*",
     * "Time"). For multi-panel grids where the caller provides
     * shared labels around the grid edges. Tightens the left + bottom
     * padding too so the plot area gets the freed-up space. */
    compact = false,
    /** Place angled boxes along the curves, where other lines and labels
     * leave room. Suited to a handful of lines in a roomy chart. */
    directLabels = false,
} = defineProps<{
    series: Series[];
    ariaLabel?: string;
    yLabel?: string;
    compact?: boolean;
    directLabels?: boolean;
}>();

// Static viewBox; the SVG scales to its container via `w-full h-auto`.
const W = 380;
const H = 264;
// Edge anchors keep the outermost tick labels inside the viewBox.
const padR = 20;
const padT = 16;
// Left and bottom padding depend on `compact` so they react if the prop flips.
// Bumped slightly to give the widest y label ("1e-10") clearance on the left.
const padL = computed(() => (compact ? 42 : 60));
const padB = computed(() => (compact ? 24 : 38));
const innerW = computed(() => W - padL.value - padR);
const innerH = computed(() => H - padT - padB.value);
const axisY = computed(() => padT + innerH.value);

const g = computed(() => {
    const times = series.flatMap((s) => s.points.map((p) => p.tNs));
    const {
        x: xPx,
        ticks: xTicks,
        unit,
    } = linearTimeAxis(Math.max(...times), padL.value, innerW.value);

    const allY = series
        .flatMap((s) => s.points.map((p) => p.subopt))
        .filter((v) => v > 0);
    const yLo = Math.floor(Math.log10(allY.length ? Math.min(...allY) : 1e-16));
    const yHi = Math.max(
        Math.ceil(Math.log10(allY.length ? Math.max(...allY) : 1)),
        yLo + 1,
    );
    const ySpan = yHi - yLo;

    const yPx = (s: number) =>
        axisY.value - ((Math.log10(s) - yLo) / ySpan) * innerH.value;

    // y ticks at decades of suboptimality, thinned to ≤ ~7 labels so a wide
    // range (e.g. 1e1 → 1e-16) doesn't crowd the axis.
    const step = Math.max(1, Math.ceil(ySpan / 6));
    const yTicks: { y: number; label: string }[] = [];
    for (let k = yHi; k >= yLo; k -= step) {
        yTicks.push({ y: yPx(10 ** k), label: `1e${k}` });
    }

    const lines = series.map((s) => {
        const points = [...s.points]
            .sort((a, b) => a.tNs - b.tNs)
            .map((p) => ({ x: xPx(p.tNs), y: yPx(p.subopt) }));
        const d = points
            .map(
                (p, i) => `${i ? "L" : "M"}${p.x.toFixed(1)},${p.y.toFixed(1)}`,
            )
            .join(" ");
        return {
            label: s.label,
            color: s.color,
            dashed: s.dashed,
            d,
            points,
        };
    });

    const labels = directLabels
        ? placeLineLabels(lines, {
              left: padL.value,
              right: padL.value + innerW.value,
              top: padT,
              bottom: axisY.value,
          })
        : [];

    return { xTicks, yTicks, lines, labels, unit };
});
</script>

<template>
    <svg
        :viewBox="'0 0 ' + W + ' ' + H"
        class="w-full h-auto"
        role="img"
        :aria-label="ariaLabel"
        font-size="12"
    >
        <!-- y decade gridlines + labels -->
        <template v-for="t in g.yTicks">
            <line
                class="stroke-stone-200 dark:stroke-stone-700"
                stroke-width="1"
                :x1="padL"
                :x2="padL + innerW"
                :y1="t.y"
                :y2="t.y"
            ></line>
            <text
                class="fill-stone-400 dark:fill-stone-500"
                :x="padL - 6"
                :y="t.y"
                text-anchor="end"
                dominant-baseline="middle"
            >
                {{ t.label }}
            </text>
        </template>

        <!-- x gridlines + labels -->
        <template v-for="t in g.xTicks">
            <line
                class="stroke-stone-100 dark:stroke-stone-800"
                stroke-width="1"
                :x1="t.x"
                :x2="t.x"
                :y1="padT"
                :y2="axisY"
            ></line>
            <text
                class="fill-stone-400 dark:fill-stone-500"
                :x="t.x"
                :y="axisY + 8"
                :text-anchor="t.anchor"
                dominant-baseline="hanging"
            >
                {{ t.label }}
            </text>
        </template>

        <!-- axes -->
        <line
            class="stroke-stone-300 dark:stroke-stone-600"
            stroke-width="1"
            :x1="padL"
            :x2="padL"
            :y1="padT"
            :y2="axisY"
        ></line>
        <line
            class="stroke-stone-300 dark:stroke-stone-600"
            stroke-width="1"
            :x1="padL"
            :x2="padL + innerW"
            :y1="axisY"
            :y2="axisY"
        ></line>

        <template v-if="!compact">
            <!-- captions: per-chart axis titles, omitted in compact mode -->
            <g :transform="'translate(14 ' + (padT + innerH / 2) + ')'">
                <text
                    class="fill-stone-500 dark:fill-stone-400"
                    transform="rotate(-90)"
                    text-anchor="middle"
                    dominant-baseline="middle"
                >
                    {{ yLabel }}
                </text>
            </g>
            <text
                class="fill-stone-500 dark:fill-stone-400"
                :x="padL + innerW / 2"
                :y="H - 4"
                text-anchor="middle"
            >
                Time ({{ g.unit }})
            </text>
        </template>

        <!-- series: one polyline per series (dense traces, no markers) -->
        <template v-for="line in g.lines">
            <path
                :d="line.d"
                fill="none"
                stroke-width="2"
                :stroke-dasharray="line.dashed ? '5 3' : undefined"
                :style="'stroke: ' + line.color"
            >
                <title>{{ line.label }}</title>
            </path>
        </template>

        <!-- Boxes follow the local slope and use open space along each curve. -->
        <template v-for="label in g.labels">
            <template v-if="label.leader">
                <line
                    :x1="label.anchor.x"
                    :y1="label.anchor.y"
                    :x2="label.leader.x"
                    :y2="label.leader.y"
                    stroke-width="1"
                    :stroke="label.color"
                ></line>
            </template>
            <g
                font-size="11"
                :transform="`translate(${label.x} ${label.y}) rotate(${(label.angle * 180) / Math.PI})`"
            >
                <rect
                    class="fill-white stroke-stone-400 dark:fill-stone-950 dark:stroke-stone-500"
                    :x="-label.width / 2"
                    :y="-label.height / 2"
                    :width="label.width"
                    :height="label.height"
                    stroke-width="0.6"
                    rx="1"
                ></rect>
                <text
                    text-anchor="middle"
                    dominant-baseline="central"
                    :fill="label.color"
                >
                    {{ label.label }}
                </text>
            </g>
        </template>
    </svg>
</template>
