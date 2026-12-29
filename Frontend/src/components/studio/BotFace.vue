<script setup lang="ts">
/** A dot-matrix robot head on a canvas. `follow` makes it watch the pointer and blink. */
import { onBeforeUnmount, onMounted, ref, watch } from 'vue';
import type { BotLook } from '../../utils/bot';
import { dotBot, type DotBot, type Mood } from '../../utils/dotbot';
import { theme } from '../../utils/theme';

const props = defineProps<{ look: BotLook; mood?: Mood; follow?: boolean }>();
const canvas = ref<HTMLCanvasElement>();
let bot: DotBot | undefined;
let sizes: ResizeObserver | undefined;
let blinking: ReturnType<typeof setInterval> | undefined;

function watchPointer(e: PointerEvent) {
  const q = canvas.value?.getBoundingClientRect();
  if (!q?.width) return;
  const f = (v: number) => Math.max(-1, Math.min(1, v / 320));
  bot?.look(f(e.clientX - q.x - q.width / 2), f(e.clientY - q.y - q.height / 2));
}

onMounted(() => {
  bot = dotBot(canvas.value!, props.look, props.mood);
  // Fires once on start, and again whenever a hidden or detached canvas gets its size back.
  sizes = new ResizeObserver(() => bot?.draw());
  sizes.observe(canvas.value!);
  if (!props.follow) return;
  addEventListener('pointermove', watchPointer);
  blinking = setInterval(() => bot?.blink(), 4200);
});
watch(() => props.look.shape * 10 + props.look.gaze, () => bot?.change(props.look));
watch(() => props.mood, (m) => bot?.mood(m ?? 'idle'));
watch(theme, () => bot?.draw());
onBeforeUnmount(() => {
  bot?.stop();
  sizes?.disconnect();
  clearInterval(blinking);
  removeEventListener('pointermove', watchPointer);
});

const glance = (x: number, y: number) => {
  if (!props.follow && props.mood !== 'busy') bot?.look(x, y);
};
</script>

<template>
  <canvas ref="canvas" class="bot" @pointerenter="glance(0.7, -0.2)" @pointerleave="glance(0, 0)" />
</template>

<style scoped>
.bot { display: block; width: 100%; height: 100%; }
</style>
