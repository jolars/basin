<script setup lang="ts">
import type { LineLabel } from "./lineLabels";

defineProps<{ labels: LineLabel[] }>();
</script>

<template>
    <!-- Boxes follow the local slope and use open space along each curve. -->
    <template v-for="label in labels">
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
</template>
