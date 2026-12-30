<script setup lang="ts">
/** Words set in halftone dots, lit from wherever the pointer is. Fills the width with one line, or, with `size`, sets centred text that wraps. */
import { onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { cssVar, theme } from '../utils/theme';

const props = defineProps<{ word: string; size?: (width: number) => number }>();
const canvas = ref<HTMLCanvasElement>();
let dots: [x: number, y: number, cover: number][] = [];
let pitch = 0;
let span = 1; // width of the words, which the light has to cross
let light = { x: 0.3, y: 0.2 };
let frame = 0;
let sizes: ResizeObserver | undefined;

function layout() {
  const c = canvas.value!;
  const w = c.clientWidth;
  const ctx = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  if (!w || !ctx) return;
  const face = (px: number) => `${props.size ? 'bold ' : ''}${px}px "Times New Roman", Times, "Songti SC", STSong, "Noto Serif CJK SC", serif`;
  ctx.font = face(100);
  const size = props.size?.(innerWidth) ?? (100 * w * 0.985) / ctx.measureText(props.word).width;
  const lines = [''];
  for (const part of props.size ? props.word.split(' ') : [props.word]) {
    const longer = `${lines[lines.length - 1]} ${part}`.trim();
    if (lines[lines.length - 1] && (ctx.measureText(longer).width * size) / 100 > w) lines.push(part);
    else lines[lines.length - 1] = longer;
  }
  const step = size * (props.size ? 1.35 : 0.94);
  const h = Math.round(step * lines.length);
  c.style.height = `${h}px`;
  const ratio = props.size ? Math.max(2, devicePixelRatio || 1) : Math.min(devicePixelRatio || 1, 2);
  c.width = w * ratio;
  c.height = h * ratio;
  // Small letters are sampled from a larger drawing, or thin strokes get lost between dots.
  const zoom = props.size ? 4 : 1;
  const [iw, ih] = [w * zoom, h * zoom];
  ctx.canvas.width = iw;
  ctx.canvas.height = ih;
  ctx.font = face(size * zoom);
  ctx.textAlign = props.size ? 'center' : 'left';
  lines.forEach((line, i) => ctx.fillText(line, props.size ? iw / 2 : w * 0.006, (step * i + size * (props.size ? 1 : 0.7)) * zoom));
  const ink = ctx.getImageData(0, 0, iw, ih).data;
  pitch = props.size ? size / 19 : Math.max(2.4, w / 210);
  dots = [];
  for (let y = pitch / 2; y < h; y += pitch)
    for (let x = pitch / 2; x < w; x += pitch) {
      let sum = 0;
      for (const dy of [-0.3, 0, 0.3]) for (const dx of [-0.3, 0, 0.3]) sum += ink[(Math.min(ih - 1, Math.floor((y + dy * pitch) * zoom)) * iw + Math.min(iw - 1, Math.floor((x + dx * pitch) * zoom))) * 4 + 3]!;
      if (sum > 380) dots.push([x, y, sum / 2295]);
    }
  span = Math.min(w, (Math.max(...lines.map((l) => (ctx.measureText(l).width / zoom))) || w) * 1.05);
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
  const low = props.size ? 0.62 : 0.5; // small text must stay readable in the shade
  ctx.beginPath();
  for (const [x, y, cover] of dots) {
    const d = Math.hypot(x - light.x * w, (y - light.y * c.clientHeight) * (props.size ? 0.4 : 1.3)) / span;
    const r = pitch * 0.56 * Math.sqrt(cover) * (low + (1 - low) * Math.exp(-d * d * 7));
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
watch(() => props.word, () => layout());
onBeforeUnmount(() => {
  sizes?.disconnect();
  cancelAnimationFrame(frame);
  removeEventListener('pointermove', follow);
});
</script>

<template><canvas ref="canvas" aria-hidden="true" /></template>

<style scoped>canvas { display: block; width: 100%; }</style>
