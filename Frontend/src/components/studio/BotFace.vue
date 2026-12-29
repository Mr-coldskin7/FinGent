<script setup lang="ts">
import { computed } from 'vue';
import { GAZES, SHAPES, eyeColor, type BotLook } from '../../utils/bot';

export type Mood = 'idle' | 'busy' | 'happy' | 'sad';
const props = defineProps<{ look: BotLook; color: string; mood?: Mood }>();
const shape = computed(() => SHAPES[props.look.shape]!);
const gaze = computed(() => GAZES[props.look.gaze]!);
const at = computed(() => `translate(${shape.value.eyes[0] + gaze.value.x} ${shape.value.eyes[1] + gaze.value.y})`);
</script>

<template>
  <svg viewBox="0 0 64 64" class="bot" :class="mood">
    <g :transform="`rotate(${gaze.tilt} 32 32) translate(32 32) scale(.94) translate(-32 -32)`">
      <path :d="shape.path" :fill="color" />
      <g :transform="at" :fill="eyeColor(color)" :stroke="eyeColor(color)">
        <g v-if="mood === 'happy'" class="line"><path d="M-11.500 2c1.500-5 6.500-5 8 0M3.500 2c1.500-5 6.500-5 8 0" /></g>
        <g v-else-if="mood === 'sad'" class="line"><path d="M-11 2l6-2M11 2L5 0" /></g>
        <g v-else class="eyes" stroke="none">
          <rect x="-10.200" y="-7" width="5.400" height="14" rx="2.700" /><rect x="4.800" y="-7" width="5.400" height="14" rx="2.700" />
        </g>
      </g>
    </g>
  </svg>
</template>

<style scoped>
.bot { display: block; width: 100%; height: 100%; }
.line { fill: none; stroke-width: 3.6; stroke-linecap: round; }
.busy .eyes { animation: look 2.4s ease-in-out infinite; }
@keyframes look {
  0%, 20% { transform: translateX(-4px); }
  30%, 50% { transform: translateX(4px); }
  60%, 74% { transform: none; }
  80% { transform: scaleY(0.12); }
  86%, 100% { transform: none; }
}
@media (prefers-reduced-motion: reduce) { .busy .eyes { animation: none; } }
</style>
