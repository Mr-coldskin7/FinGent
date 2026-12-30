<script setup lang="ts">
/** The product name set in halftone dots, lit from wherever the pointer is. */
import { onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { cssVar, theme } from '../utils/theme';

const props = defineProps<{ word: string }>();
const canvas = ref<HTMLCanvasElement>();
let dots: [x: number, y: number, cover: number][] = [];
let pitch = 0;
let light = { x: 0.3, y: 0.2 };
let frame = 0;
let sizes: ResizeObserver | undefined;

function layout() {
  const c = canvas.value!;
  const w = c.clientWidth;
  const ctx = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  if (!w || !ctx) return;
  const face = (px: number) => `${px}px "Times New Roman", Times, serif`;
  ctx.font = face(100);
  const size = (100 * w * 0.985) / ctx.measureText(props.word).width;
  const h = Math.round(size * 0.94); // room for the descender of g
  c.style.height = `${h}px`;
  const ratio = Math.min(devicePixelRatio || 1, 2);
  c.width = w * ratio;
  c.height = h * ratio;
  ctx.canvas.width = w;
  ctx.canvas.height = h;
  ctx.font = face(size);
  ctx.fillText(props.word, w * 0.006, size * 0.7);
  const ink = ctx.getImageData(0, 0, w, h).data;
  pitch = Math.max(2.4, w / 210);
  dots = [];
  for (let y = pitch / 2; y < h; y += pitch)
    for (let x = pitch / 2; x < w; x += pitch) {
      let sum = 0;
      for (const dy of [-0.3, 0, 0.3]) for (const dx of [-0.3, 0, 0.3]) sum += ink[(Math.min(h - 1, Math.floor(y + dy * pitch)) * w + Math.min(w - 1, Math.floor(x + dx * pitch))) * 4 + 3]!;
      if (sum > 380) dots.push([x, y, sum / 2295]);
    }
  draw();
}
function draw() {
  frame = 0;
  const c = canvas.value;
  const ctx = c?.getContext('2d');
  if (!c || !ctx) return;
  const ratio = c.width / c.clientWidth;
  const w = c.clientWidth;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, c.height);
  ctx.fillStyle = cssVar('--fg');
  ctx.beginPath();
  for (const [x, y, cover] of dots) {
    const d = Math.hypot(x - light.x * w, (y - light.y * c.clientHeight) * 1.3) / w;
    const r = pitch * 0.56 * Math.sqrt(cover) * (0.5 + 0.5 * Math.exp(-d * d * 7));
    ctx.moveTo(x + r, y);
    ctx.arc(x, y, r, 0, 7);
  }
  ctx.fill();
}
function follow(e: PointerEvent) {
  const q = canvas.value!.getBoundingClientRect();
  if (!q.width || q.bottom < 0) return;
  light = { x: (e.clientX - q.x) / q.width, y: (e.clientY - q.y) / q.height };
  frame ||= requestAnimationFrame(draw);
}
let width = 0;
onMounted(() => {
  sizes = new ResizeObserver(() => {
    if (canvas.value!.clientWidth !== width) {
      width = canvas.value!.clientWidth;
      layout();
    }
  });
  sizes.observe(canvas.value!);
  addEventListener('pointermove', follow, { passive: true });
});
watch(theme, () => draw());
onBeforeUnmount(() => {
  sizes?.disconnect();
  cancelAnimationFrame(frame);
  removeEventListener('pointermove', follow);
});
</script>

<template><canvas ref="canvas" aria-hidden="true" /></template>

<style scoped>canvas { display: block; width: 100%; }</style>
