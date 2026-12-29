<script setup lang="ts">
/** 点状净值图：蓝点是策略，灰点是同期股价，都从 1 开始。悬停读数。 */
import { tx } from '../utils/i18n';
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import type { DailyUpdate } from '../types/backtest';
import { sample } from '../utils/series';
import { cssVar, theme } from '../utils/theme';

const props = defineProps<{ days: DailyUpdate[]; startValue: number; agent: boolean }>();
const canvas = ref<HTMLCanvasElement>();
const hover = ref<number | null>(null);
const width = ref(0);
let sizes: ResizeObserver | undefined;

const PAD = 8;
const points = computed(() => {
  const base = props.days[0]?.close_price || 1;
  return sample(props.days.length, Math.max(2, Math.floor(width.value / 9))).map((i) => {
    const d = props.days[i]!;
    return { date: d.date, mine: d.portfolio_value / props.startValue, stock: d.close_price / base };
  });
});
const range = computed(() => {
  const all = points.value.flatMap((p) => [p.mine, p.stock]);
  const [lo, hi] = [Math.min(...all), Math.max(...all)];
  const pad = Math.max((hi - lo) * 0.05, 0.005);
  return { lo: lo - pad, hi: hi + pad };
});
const read = computed(() => points.value[hover.value ?? points.value.length - 1]);

function draw() {
  const c = canvas.value;
  const g = c?.getContext('2d');
  if (!c || !g || !c.clientWidth || points.value.length < 2) return;
  const [w, h, dpr] = [c.clientWidth, c.clientHeight, devicePixelRatio || 1];
  c.width = w * dpr;
  c.height = h * dpr;
  g.scale(dpr, dpr);
  const { lo, hi } = range.value;
  const step = (w - PAD * 2) / (points.value.length - 1);
  const y = (v: number) => PAD + ((hi - v) / (hi - lo)) * (h - PAD * 2);
  const put = (x: number, at: number, r: number, color: string) => {
    g.fillStyle = color;
    g.beginPath();
    g.arc(x, at, r, 0, 7);
    g.fill();
  };
  const [line, off, blue, mute] = [cssVar('--line'), cssVar('--off'), cssVar('--blue-dot'), cssVar('--mute')];
  for (let gy = PAD; gy < h; gy += 22) for (let gx = PAD; gx < w; gx += 22) put(gx, gy, 1, line);
  if (lo < 1 && hi > 1) for (let gx = PAD; gx < w; gx += 5) put(gx, y(1), 0.9, mute); // break-even
  points.value.forEach((p, i) => {
    const r = i === hover.value ? 5 : 3;
    put(PAD + i * step, y(p.stock), r, off);
    put(PAD + i * step, y(p.mine), r, blue);
  });
}
function point(e: PointerEvent) {
  const n = points.value.length - 1;
  hover.value = Math.max(0, Math.min(n, Math.round(((e.offsetX - PAD) / (width.value - PAD * 2)) * n)));
}

onMounted(() => {
  sizes = new ResizeObserver(() => {
    width.value = canvas.value?.clientWidth ?? 0;
    draw();
  });
  sizes.observe(canvas.value!);
});
onBeforeUnmount(() => sizes?.disconnect());
watch([points, hover, theme], draw, { flush: 'post' });
</script>

<template>
  <figure>
    <canvas ref="canvas" role="img" :aria-label="tx('净值走势')" @pointermove="point" @pointerleave="hover = null" />
    <figcaption class="flex small">
      <span class="key"><i style="background: var(--blue-dot)" />{{ agent ? 'Agent' : tx('策略') }}</span>
      <span class="key"><i style="background: var(--off)" />{{ tx('同期股价') }}</span>
      <span class="mute">{{ tx('虚线是本金') }}</span>
      <span v-if="read" class="push"><span class="mute">{{ read.date }}</span> {{ agent ? 'Agent' : tx('策略') }} <span class="num">{{ read.mine.toFixed(3) }}</span> {{ tx('股价') }} <span class="num">{{ read.stock.toFixed(3) }}</span></span>
    </figcaption>
  </figure>
</template>

<style scoped>
canvas { display: block; width: 100%; height: 280px; margin-bottom: 8px; touch-action: pan-y; }
.key { display: flex; align-items: center; gap: 8px; }
.key i { width: 9px; height: 9px; border-radius: 50%; }
</style>
