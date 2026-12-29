<script setup lang="ts">
/** K 线与成交点。放得下时画蜡烛，太密时自动换成收盘价线，避免糊成一团。 */
import { tx } from '../utils/i18n';
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import {
  CandlestickSeries, ColorType, HistogramSeries, LineSeries, createChart, createSeriesMarkers,
  type IChartApi, type ISeriesApi, type ISeriesMarkersPluginApi, type SeriesMarker, type Time,
} from 'lightweight-charts';
import type { BacktestTrade } from '../types/backtest';
import type { Bar } from '../utils/series';
import { cssVar, priceColors, theme } from '../utils/theme';

const props = defineProps<{ bars: Bar[]; trades: BacktestTrade[] }>();

const MIN_CANDLE_PX = 4;
const box = ref<HTMLElement>();
const hover = ref<string | null>(null);
const dense = ref(false);

let chart: IChartApi | undefined;
let candles: ISeriesApi<'Candlestick'>;
let line: ISeriesApi<'Line'>;
let volume: ISeriesApi<'Histogram'>;
let marks: ISeriesMarkersPluginApi<Time>[] = [];
let resized: ResizeObserver | undefined;
let width = 0;

const byDay = computed(() => new Map(props.bars.map((b) => [b.time, b])));
const shown = computed(() => byDay.value.get(hover.value ?? '') ?? props.bars[props.bars.length - 1]);
const tradesToday = computed(() => props.trades.filter((t) => t.date.slice(0, 10) === shown.value?.time));

function paint() {
  if (!chart) return;
  const [bg, fg, mute, grid, off, up, down] = ['--bg', '--fg', '--mute', '--line', '--off', '--up', '--down'].map(cssVar) as [string, string, string, string, string, string, string];
  chart.applyOptions({
    layout: { background: { type: ColorType.Solid, color: bg }, textColor: mute, attributionLogo: false, fontFamily: cssVar('--serif'), fontSize: 13 },
    grid: { vertLines: { visible: false }, horzLines: { color: grid, style: 1 } },
    rightPriceScale: { borderColor: grid },
    timeScale: { borderColor: grid },
    crosshair: { vertLine: { color: mute, labelBackgroundColor: mute }, horzLine: { color: mute, labelBackgroundColor: mute } },
  });
  // hollow = up day, solid = down day
  candles.applyOptions({ upColor: bg, downColor: down, borderUpColor: up, borderDownColor: down, wickUpColor: up, wickDownColor: down });
  line.applyOptions({ color: fg });
  volume.applyOptions({ color: off });
}

function fill() {
  if (!chart) return;
  candles.setData(props.bars);
  line.setData(props.bars.map((b) => ({ time: b.time, value: b.close })));
  volume.setData(props.bars.map((b) => ({ time: b.time, value: b.volume })));
  mark();
  chart.timeScale().fitContent();
}
function mark() {
  const color = cssVar('--fg');
  const list = props.trades.map((t): SeriesMarker<Time> =>
    t.side === 'buy'
      ? { time: t.date.slice(0, 10), position: 'belowBar', shape: 'arrowUp', color }
      : { time: t.date.slice(0, 10), position: 'aboveBar', shape: 'arrowDown', color },
  );
  for (const m of marks) m.setMarkers(list);
}
/** Runs on zoom, pan and resize. */
function pickStyle() {
  if (!chart) return;
  dense.value = chart.timeScale().options().barSpacing < MIN_CANDLE_PX;
  candles.applyOptions({ visible: !dense.value });
  line.applyOptions({ visible: dense.value });
}

onMounted(() => {
  chart = createChart(box.value!, {
    autoSize: true, // follows the container, including hidden → visible
    localization: { locale: 'zh-CN', dateFormat: 'yyyy-MM-dd' },
    timeScale: { minBarSpacing: 0.05 },
  });
  const quiet = { priceLineVisible: false, lastValueVisible: false };
  candles = chart.addSeries(CandlestickSeries, quiet);
  line = chart.addSeries(LineSeries, { ...quiet, lineWidth: 1 });
  volume = chart.addSeries(HistogramSeries, { ...quiet, priceScaleId: 'volume', priceFormat: { type: 'volume' } });
  // Price and volume get separate bands so they never overlap.
  chart.priceScale('right').applyOptions({ scaleMargins: { top: 0.08, bottom: 0.26 } });
  chart.priceScale('volume').applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
  marks = [createSeriesMarkers<Time>(candles, []), createSeriesMarkers<Time>(line, [])];
  chart.subscribeCrosshairMove((p) => (hover.value = typeof p.time === 'string' ? p.time : null));
  chart.timeScale().subscribeVisibleLogicalRangeChange(pickStyle);
  paint();
  fill();
  // The chart keeps bar spacing on resize, which hides the oldest bars; show the whole range again.
  resized = new ResizeObserver(([entry]) => {
    const now = Math.round(entry?.contentRect.width ?? 0);
    if (!now || now === width) return;
    width = now;
    requestAnimationFrame(() => chart?.timeScale().fitContent());
  });
  resized.observe(box.value!);
});
watch(() => [props.bars, props.trades], fill);
watch([theme, priceColors], () => {
  paint();
  mark();
});
onBeforeUnmount(() => {
  resized?.disconnect();
  chart?.remove();
  chart = undefined;
});
</script>

<template>
  <figure>
    <p v-if="shown" class="flex small read">
      <span class="mute">{{ shown.time }}</span>
      <span>{{ tx('开') }} <span class="num">{{ shown.open.toFixed(2) }}</span></span>
      <span>{{ tx('高') }} <span class="num">{{ shown.high.toFixed(2) }}</span></span>
      <span>{{ tx('低') }} <span class="num">{{ shown.low.toFixed(2) }}</span></span>
      <span>{{ tx('收') }} <span class="num">{{ shown.close.toFixed(2) }}</span></span>
      <span v-for="(t, i) in tradesToday" :key="i">{{ tx('{0} {1} 股，成交价', t.side === 'buy' ? tx('买入') : tx('卖出'), t.shares) }} <span class="num">{{ t.price.toFixed(2) }}</span></span>
    </p>
    <div ref="box" class="box" />
    <figcaption class="small mute">
      {{ tx('↑ 买入，↓ 卖出，悬停看明细。{0}下方是成交量。图表由', dense ? tx('日期太密，显示的是收盘价线，滚轮放大后变成 K 线。') : tx('空心是涨，实心是跌。')) }} <a href="https://www.tradingview.com/" target="_blank" rel="noopener noreferrer">TradingView</a> {{ tx('提供。') }}
    </figcaption>
  </figure>
</template>

<style scoped>
.read { gap: 4px 16px; min-height: 32px; }
.box { width: 100%; height: 400px; margin: 6px 0 8px; }
</style>
