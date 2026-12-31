<script lang="ts">
export type MacroRegion = 'US' | 'HK' | 'CN';
export type RegionFilter = 'ALL' | MacroRegion;

export interface HistoryPoint {
  date: string;
  value: number;
}

export interface MacroAffectedHolding {
  symbol: string;
  name: string;
  portfolio_name: string;
  weight: number;
  sensitivity: string;
  note: string;
}

export interface MacroIndicator {
  id: string;
  name: string;
  region: MacroRegion;
  category: string;
  value: number | null;
  previous: number | null;
  change: number | null;
  unit: string;
  as_of: string | null;
  live: boolean;
  stale?: boolean;
  source_name: string;
  source_url: string;
  history: HistoryPoint[];
  impact_summary: string;
  affected_holdings: MacroAffectedHolding[];
}

export interface MacroRelease {
  macro_id: string;
  category: string;
  title: string;
  release_date: string;
  release_time_bj: string;
  status: 'upcoming' | 'released';
  days_left: number;
  hours_left: number;
  countdown_label: string;
  previous: number | null;
  forecast: number | null;
  actual: number | null;
  unit: string;
  related_symbols: string[];
  affected_sectors: string[];
  source_name: string;
  source_url: string;
}

export interface RateTimelineStep {
  date: string;
  action: 'hike' | 'cut' | 'hold';
  bps: number;
  rate_after: number;
  summary: string;
}

export interface YieldSpread {
  spread: number;
  bps: number;
  us_10y: number;
  us_3m: number;
  unit: string;
  inverted: boolean;
  status_label: string;
}

export interface MacroOverviewResponse {
  success: boolean;
  error?: string;
  detail?: unknown;
  updated_at: string;
  live_count: number;
  total_count: number;
  yield_spread_10y_3m: YieldSpread | null;
  indicators: MacroIndicator[];
  upcoming_releases: MacroRelease[];
  recent_releases: MacroRelease[];
  rate_timeline: RateTimelineStep[];
}

interface ChartPoint {
  x: number;
  y: number;
  date: string;
  value: number;
}
</script>

<script setup lang="ts">
/** 宏观监测面板：美 / 港 / 中核心宏观指标、收益率利差、发布倒计时、交互趋势图、持仓传导与 FOMC 利率周期轴。 */
import { computed, onMounted, ref, watch } from 'vue';
import { API_BASE, apiFetch } from '../utils/api';
import { friendlyError, httpError } from '../utils/errors';
import { tr, tx } from '../utils/i18n';
import StarButton from './StarButton.vue';

const emit = defineEmits<{
  analyze: [symbol: string, name: string];
  news: [topic: string];
}>();
/** bare = 放在别的页面里，不自带留白和滚动 */
defineProps<{ bare?: boolean }>();

const REGIONS: readonly [RegionFilter, string][] = [
  ['ALL', '全部'],
  ['US', '美国'],
  ['HK', '香港'],
  ['CN', '中国大陆'],
];

const REGION_TAG: Record<MacroRegion, string> = {
  US: '美国',
  HK: '香港',
  CN: '中国大陆',
};

const overview = ref<MacroOverviewResponse | null>(null);
const loading = ref(false);
const error = ref('');
const activeRegion = ref<RegionFilter>('ALL');
const selectedId = ref('');
const hoveredIndex = ref<number | null>(null);

async function loadOverview(refresh = false) {
  if (loading.value) return;
  loading.value = true;
  error.value = '';
  try {
    const query = refresh ? '?refresh=true' : '';
    const res = await apiFetch(`${API_BASE}/api/v1/macro/overview${query}`);
    let data: MacroOverviewResponse | null = null;
    try {
      data = (await res.json()) as MacroOverviewResponse;
    } catch {
      data = null;
    }
    if (!res.ok) throw httpError(res.status, data?.detail ?? data?.error);
    if (!data || !data.success) throw new Error(data?.error || tx('获取宏观数据失败'));
    overview.value = data;
    if (!selectedId.value || !data.indicators.some((i) => i.id === selectedId.value)) {
      selectedId.value = data.indicators[0]?.id ?? '';
    }
    hoveredIndex.value = null;
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    loading.value = false;
  }
}

onMounted(() => {
  void loadOverview();
});

const filteredIndicators = computed(() => {
  const list = overview.value?.indicators ?? [];
  if (activeRegion.value === 'ALL') return list;
  return list.filter((item) => item.region === activeRegion.value);
});

watch(filteredIndicators, (list) => {
  if (!list.length) {
    selectedId.value = '';
    return;
  }
  if (!list.some((item) => item.id === selectedId.value)) {
    selectedId.value = list[0]!.id;
    hoveredIndex.value = null;
  }
});

const selectedIndicator = computed<MacroIndicator | null>(() => {
  const list = filteredIndicators.value;
  return list.find((item) => item.id === selectedId.value) ?? list[0] ?? null;
});

function selectIndicator(id: string) {
  selectedId.value = id;
  hoveredIndex.value = null;
}

const countdownReleases = computed<MacroRelease[]>(() => {
  const up = overview.value?.upcoming_releases ?? [];
  if (up.length) return up.slice(0, 4);
  return (overview.value?.recent_releases ?? []).slice(0, 3);
});

const hasUpcomingReleases = computed(() => (overview.value?.upcoming_releases?.length ?? 0) > 0);

const lastUpdatedLabel = computed(() => {
  const raw = overview.value?.updated_at;
  if (!raw) return '';
  return raw.length >= 19 ? raw.slice(11, 19) : raw;
});

// ───────────────────────── 格式化工具 ─────────────────────────
function formatNumber(val: number, unit: string): string {
  if (unit === '千人') {
    return Number.isInteger(val) ? val.toFixed(0) : val.toFixed(1);
  }
  return val.toFixed(2);
}

function formatValue(val: number | null, unit: string): string {
  if (val === null) return tx('暂无数据');
  const num = formatNumber(val, unit);
  return unit === '千人' ? `${num} ${tx('千人')}` : `${num}${unit}`;
}

function formatDelta(change: number | null, unit: string): string {
  if (change === null) return tx('无');
  const mag = unit === '千人' ? Math.abs(change).toFixed(0) : Math.abs(change).toFixed(2);
  if (Number(mag) === 0) return tx('持平');
  const sign = change > 0 ? '+' : '-';
  return unit === '千人' ? `${sign}${mag} ${tx('千人')}` : `${sign}${mag}${unit}`;
}

function formatSpread(spread: YieldSpread): string {
  const sign = spread.spread > 0 ? '+' : spread.spread < 0 ? '-' : '';
  return `${sign}${Math.abs(spread.spread).toFixed(2)}%`;
}

function formatReleaseTime(iso: string): string {
  if (!iso) return '';
  return iso.length >= 16 ? `${iso.slice(0, 16).replace('T', ' ')} BJ` : iso;
}

function formatBps(step: RateTimelineStep): string {
  if (step.action === 'hold' || step.bps === 0) return tx('维持');
  return step.bps > 0 ? `+${step.bps}bp` : `-${Math.abs(step.bps)}bp`;
}

function formatWeight(weight: number): string {
  return `${(weight * 100).toFixed(1)}%`;
}

// ───────────────────────── 迷你 Sparkline SVG ─────────────────────────
function sparklinePath(points: HistoryPoint[]): string {
  if (!points.length) return '';
  const w = 112;
  const h = 24;
  const padX = 2;
  const padY = 3;
  if (points.length === 1) {
    const midY = (padY + h - padY) / 2;
    return `M ${padX} ${midY} L ${w - padX} ${midY}`;
  }
  const vals = points.map((p) => p.value);
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const span = hi - lo;
  return points
    .map((p, idx) => {
      const x = padX + (idx / (points.length - 1)) * (w - padX * 2);
      const y = span === 0 ? h / 2 : padY + ((hi - p.value) / span) * (h - padY * 2);
      return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');
}

// ───────────────────────── 详情交互 SVG 趋势图 ─────────────────────────
const CHART_W = 640;
const CHART_H = 200;
const PAD_L = 52;
const PAD_R = 16;
const PAD_T = 18;
const PAD_B = 30;

const detailChart = computed(() => {
  const ind = selectedIndicator.value;
  const history = ind?.history ?? [];
  if (!ind || !history.length) return null;

  const vals = history.map((p) => p.value);
  const rawMin = Math.min(...vals);
  const rawMax = Math.max(...vals);
  const span = rawMax - rawMin;
  const pad = span === 0 ? Math.max(Math.abs(rawMax) * 0.1, 0.5) : span * 0.12;
  const yMin = rawMin - pad;
  const yMax = rawMax + pad;
  const ySpan = yMax - yMin || 1;
  const plotW = CHART_W - PAD_L - PAD_R;
  const plotH = CHART_H - PAD_T - PAD_B;

  const points: ChartPoint[] = history.map((pt, idx) => {
    const ratioX = history.length === 1 ? 0.5 : idx / (history.length - 1);
    const x = PAD_L + ratioX * plotW;
    const y = PAD_T + ((yMax - pt.value) / ySpan) * plotH;
    return { x: Number(x.toFixed(1)), y: Number(y.toFixed(1)), date: pt.date, value: pt.value };
  });

  const linePath = points
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${pt.x} ${pt.y}`)
    .join(' ');
  const baseY = CHART_H - PAD_B;
  const first = points[0]!;
  const last = points[points.length - 1]!;
  const areaPath = `${linePath} L ${last.x} ${baseY} L ${first.x} ${baseY} Z`;

  const yTicks = [
    { y: PAD_T, label: formatNumber(yMax, ind.unit) },
    { y: PAD_T + plotH / 2, label: formatNumber((yMax + yMin) / 2, ind.unit) },
    { y: baseY, label: formatNumber(yMin, ind.unit) },
  ];

  const midIdx = Math.floor((points.length - 1) / 2);
  const xLabels =
    points.length >= 3
      ? [
          { x: first.x, text: first.date, anchor: 'start' },
          { x: points[midIdx]!.x, text: points[midIdx]!.date, anchor: 'middle' },
          { x: last.x, text: last.date, anchor: 'end' },
        ]
      : [{ x: first.x, text: first.date, anchor: 'start' }];

  return {
    points,
    linePath,
    areaPath,
    yTicks,
    xLabels,
    minVal: rawMin,
    maxVal: rawMax,
    latestVal: last.value,
    latestDate: last.date,
  };
});

const activePoint = computed<ChartPoint | null>(() => {
  const chart = detailChart.value;
  if (!chart || !chart.points.length) return null;
  if (hoveredIndex.value !== null && chart.points[hoveredIndex.value]) {
    return chart.points[hoveredIndex.value]!;
  }
  return chart.points[chart.points.length - 1]!;
});
</script>

<template>
  <div :class="{ view: !bare }">
    <div :class="{ pad: !bare }">
      <!-- a) 顶部控制栏：区域筛选 + 收益率利差徽章 + 更新时间与刷新 -->
      <header class="macro-head flex">
        <div class="tabs" role="tablist" :aria-label="tx('宏观区域')">
          <button
            v-for="[id, label] in REGIONS"
            :key="id"
            type="button"
            role="tab"
            :aria-selected="activeRegion === id"
            @click="activeRegion = id"
          >
            <i class="dot" />{{ tx(label) }}
          </button>
        </div>

        <div class="flex head-meta push">
          <span
            v-if="overview?.yield_spread_10y_3m"
            class="spread-badge"
            :class="{ inverted: overview.yield_spread_10y_3m.inverted }"
            data-testid="yield-spread"
          >
            <i class="dot" :class="overview.yield_spread_10y_3m.inverted ? 'on' : 'off'" />
            <span class="small mute">{{ tx('10Y−3M 利差') }}</span>
            <span class="num spread-val">{{ formatSpread(overview.yield_spread_10y_3m) }}</span>
            <span class="small mute">{{ tr(overview.yield_spread_10y_3m.status_label) }}</span>
          </span>

          <span v-if="overview" class="small mute">
            {{ tx('{0}/{1} 项实时', overview.live_count, overview.total_count) }}{{ tx('，') }}{{ tx('{0} 更新', lastUpdatedLabel) }}
          </span>
          <button type="button" class="btn slim" :disabled="loading" @click="loadOverview(true)">
            {{ loading ? tx('更新中') : tx('刷新') }}
          </button>
        </div>
      </header>

      <div v-if="error" class="fault space" role="alert">
        {{ error }}
        <button type="button" class="quiet" @click="loadOverview(true)">{{ tx('重试') }}</button>
      </div>

      <p v-if="loading && !overview" class="flex mute space" role="status">
        <i class="dot run" />{{ tx('正在加载宏观监测数据') }}
      </p>

      <template v-if="overview">
        <!-- b) 下一关键宏观事件倒计时条 -->
        <section v-if="countdownReleases.length" :aria-label="tx('关键宏观发布倒计时')" class="section">
          <div class="flex section-head">
            <h3>{{ hasUpcomingReleases ? tx('关键宏观发布倒计时') : tx('近期宏观公布记录') }}</h3>
            <span class="small mute">{{ tx('CPI · 非农就业 · FOMC 议息窗口') }}</span>
          </div>
          <div class="countdown-strip">
            <article
              v-for="rel in countdownReleases"
              :key="rel.macro_id"
              class="release-card"
              data-testid="release-card"
            >
              <div class="flex release-top">
                <span class="tag">{{ rel.category }}</span>
                <span class="small mute push">{{ formatReleaseTime(rel.release_time_bj) }}</span>
              </div>
              <div class="flex title-row"><div class="release-title">{{ rel.title }}</div><StarButton v-if="bare" :item="{ kind: 'release', key: rel.macro_id, title: rel.title, source: rel.source_name.slice(0, 100), at: rel.release_time_bj }" /></div>
              <div class="flex release-bottom">
                <span class="num countdown-num">{{ tr(rel.countdown_label) }}</span>
                <span
                  v-if="rel.actual !== null || rel.previous !== null || rel.forecast !== null"
                  class="small mute push"
                >
                  <template v-if="rel.actual !== null">{{ tx('公布值') }} {{ rel.actual }}{{ rel.unit }}</template>
                  <template v-if="rel.actual !== null && (rel.previous !== null || rel.forecast !== null)"> · </template>
                  <template v-if="rel.previous !== null">{{ tx('前值') }} {{ rel.previous }}{{ rel.unit }}</template>
                  <template v-if="rel.previous !== null && rel.forecast !== null"> · </template>
                  <template v-if="rel.forecast !== null">{{ tx('预期') }} {{ rel.forecast }}{{ rel.unit }}</template>
                </span>
              </div>
            </article>
          </div>
        </section>

        <!-- c) 核心宏观指标卡片网格 -->
        <section :aria-label="tx('核心宏观指标')" class="section">
          <div class="flex section-head">
            <h3>{{ tx('核心宏观指标') }}</h3>
            <span class="small mute">{{ tx('点击任意指标查看历史走势与组合持仓传导') }}</span>
          </div>
          <div class="indicator-grid">
            <div v-for="ind in filteredIndicators" :key="ind.id" class="cell">
            <button
              type="button"
              class="indicator-card"
              :class="{ active: selectedIndicator?.id === ind.id }"
              :aria-pressed="selectedIndicator?.id === ind.id"
              :data-indicator-id="ind.id"
              @click="selectIndicator(ind.id)"
            >
              <div class="flex card-top">
                <span class="tag">{{ tr(REGION_TAG[ind.region]) }} · {{ tr(ind.category) }}</span>
                <span class="source-pill push" :class="{ live: ind.live && !ind.stale }">
                  <i class="dot" :class="ind.live ? (ind.stale ? 'off' : 'on') : 'off'" />
                  {{ !ind.live ? tx('未获取') : ind.stale ? tx('月报归档') : tx('实时') }}
                </span>
              </div>

              <div class="card-name">{{ ind.name }}</div>

              <div class="flex card-metrics">
                <span class="num card-value">{{ formatValue(ind.value, ind.unit) }}</span>
                <span v-if="ind.value !== null" class="small mute push">{{ formatDelta(ind.change, ind.unit) }}</span>
              </div>

              <svg
                class="sparkline"
                viewBox="0 0 112 24"
                preserveAspectRatio="none"
                aria-hidden="true"
              >
                <path :d="sparklinePath(ind.history)" />
              </svg>

              <div class="flex card-foot small mute">
                <span>{{ ind.as_of }}</span>
                <span class="push">{{ tx('{0} 只关联标的', ind.affected_holdings.length) }}</span>
              </div>
            </button>
              <StarButton v-if="bare" class="corner" :item="{ kind: 'indicator', key: ind.id, title: ind.name, source: ind.source_name.slice(0, 100), at: ind.as_of ?? '' }" />
            </div>
          </div>
        </section>

        <!-- d) 选中指标详情：交互式 SVG 趋势图 + 受影响组合持仓表 -->
        <section v-if="selectedIndicator" class="section detail-box" data-testid="indicator-detail">
          <div class="flex detail-head">
            <div>
              <div class="flex detail-tags">
                <span class="tag">{{ tr(REGION_TAG[selectedIndicator.region]) }} · {{ tr(selectedIndicator.category) }}</span>
                <span class="source-pill" :class="{ live: selectedIndicator.live && !selectedIndicator.stale }">
                  <i class="dot" :class="selectedIndicator.live ? (selectedIndicator.stale ? 'off' : 'on') : 'off'" />
                  {{ !selectedIndicator.live ? tx('未获取') : selectedIndicator.stale ? tx('月报归档') : tx('实时') }}
                </span>
                <a
                  v-if="selectedIndicator.source_url"
                  :href="selectedIndicator.source_url"
                  target="_blank"
                  rel="noopener noreferrer"
                  class="small mute source-link"
                >
                  {{ selectedIndicator.source_name }} ↗
                </a>
              </div>
              <div class="flex title-row"><h2 class="detail-title">{{ selectedIndicator.name }}</h2><StarButton v-if="bare" :item="{ kind: 'indicator', key: selectedIndicator.id, title: selectedIndicator.name, source: selectedIndicator.source_name.slice(0, 100), at: selectedIndicator.as_of ?? '' }" /></div>
              <button v-if="bare" type="button" class="quiet small" @click="emit('news', selectedIndicator.category)">{{ tx('看{0}相关的新闻', tr(selectedIndicator.category)) }}</button>
            </div>
            <div class="detail-latest push">
              <span class="num detail-big">{{ formatValue(selectedIndicator.value, selectedIndicator.unit) }}</span>
              <span v-if="selectedIndicator.value !== null" class="small mute">
                {{ tx('较前值') }} {{ formatDelta(selectedIndicator.change, selectedIndicator.unit) }} · {{ selectedIndicator.as_of }}
              </span>
            </div>
          </div>

          <p class="impact-note">{{ selectedIndicator.impact_summary }}</p>

          <!-- 图表统计摘要 + 悬停读数 -->
          <div v-if="detailChart" class="flex chart-meta small">
            <span class="mute">
              {{ tx('最低') }} <strong class="num stat-num">{{ formatValue(detailChart.minVal, selectedIndicator.unit) }}</strong>
            </span>
            <span class="mute">
              {{ tx('最高') }} <strong class="num stat-num">{{ formatValue(detailChart.maxVal, selectedIndicator.unit) }}</strong>
            </span>
            <span class="mute">
              {{ tx('最新') }} <strong class="num stat-num">{{ formatValue(detailChart.latestVal, selectedIndicator.unit) }}</strong>
            </span>
            <span v-if="activePoint" class="push readout" data-testid="chart-readout">
              <span class="mute">{{ activePoint.date }}</span>
              <strong class="num stat-num">{{ formatValue(activePoint.value, selectedIndicator.unit) }}</strong>
            </span>
          </div>

          <figure v-if="detailChart" class="chart-wrap">
            <svg
              class="trend-svg"
              :viewBox="`0 0 ${CHART_W} ${CHART_H}`"
              role="img"
              :aria-label="`${selectedIndicator.name} ${tx('历史走势')}`"
              @mouseleave="hoveredIndex = null"
            >
              <!-- 水平参考网格与 Y 轴刻度 -->
              <g v-for="tick in detailChart.yTicks" :key="tick.y">
                <line :x1="PAD_L" :x2="CHART_W - PAD_R" :y1="tick.y" :y2="tick.y" class="grid-line" />
                <text :x="PAD_L - 8" :y="tick.y + 4" text-anchor="end" class="axis-text">{{ tick.label }}</text>
              </g>

              <!-- 面积与折线 -->
              <path :d="detailChart.areaPath" class="trend-area" />
              <path :d="detailChart.linePath" class="trend-line" />

              <!-- 交互数据节点 -->
              <g v-for="(pt, idx) in detailChart.points" :key="pt.date">
                <circle
                  :cx="pt.x"
                  :cy="pt.y"
                  :r="hoveredIndex === idx || (hoveredIndex === null && idx === detailChart.points.length - 1) ? 4.5 : 2.5"
                  class="trend-dot"
                  :class="{ active: hoveredIndex === idx || (hoveredIndex === null && idx === detailChart.points.length - 1) }"
                  tabindex="0"
                  @mouseenter="hoveredIndex = idx"
                  @focus="hoveredIndex = idx"
                />
              </g>

              <!-- X 轴日期标签 -->
              <text
                v-for="lbl in detailChart.xLabels"
                :key="lbl.text + lbl.anchor"
                :x="lbl.x"
                :y="CHART_H - 8"
                :text-anchor="lbl.anchor"
                class="axis-text"
              >
                {{ lbl.text }}
              </text>
            </svg>
          </figure>

          <!-- 受影响组合持仓表 -->
          <div class="holdings-block">
            <div class="flex section-head">
              <h3>{{ tx('受影响的持仓') }}</h3>
              <span class="small mute">{{ tx('按行业经验规则匹配，未经历史数据验证。点击「分析」可诊断单只股票') }}</span>
            </div>
            <p v-if="!selectedIndicator.affected_holdings.length" class="small mute">
              {{ tx('你的股票里没有直接关联的。') }}
            </p>
            <div v-else class="scroll-x">
              <table class="grid-table">
                <thead>
                  <tr>
                    <th>{{ tx('标的') }}</th>
                    <th>{{ tx('组合') }}</th>
                    <th class="r">{{ tx('权重') }}</th>
                    <th>{{ tx('敏感度') }}</th>
                    <th>{{ tx('传导路径说明') }}</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="h in selectedIndicator.affected_holdings" :key="`${h.portfolio_name}-${h.symbol}`">
                    <td class="who">
                      {{ h.name }}
                      <span class="small mute">{{ h.symbol }}</span>
                    </td>
                    <td class="nowrap small mute">{{ tr(h.portfolio_name) }}</td>
                    <td class="r num">{{ formatWeight(h.weight) }}</td>
                    <td class="nowrap">
                      <span class="sens-pill" :class="{ high: h.sensitivity === '高' }">{{ tr(h.sensitivity) }}</span>
                    </td>
                    <td class="note-cell small">{{ h.note }}</td>
                    <td class="r nowrap">
                      <button
                        type="button"
                        class="quiet"
                        :aria-label="tx('分析{0}', h.name)"
                        @click="emit('analyze', h.symbol, h.name)"
                      >
                        {{ tx('分析') }}
                      </button>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </section>

        <!-- e) 美联储 FOMC 加息 / 降息周期时间轴 -->
        <section v-if="overview.rate_timeline.length" class="section" data-testid="fomc-timeline">
          <div class="flex section-head">
            <h3>{{ tx('美联储 FOMC 利率周期时间轴') }}</h3>
            <span class="small mute">{{ tx('2022–2026 加息、维持与降息关键决议') }}</span>
          </div>
          <ol class="timeline-track">
            <li v-for="step in overview.rate_timeline" :key="step.date" class="timeline-step">
              <div class="flex step-top">
                <i
                  class="dot"
                  :class="step.action === 'hike' ? 'on' : step.action === 'cut' ? 'cut-dot' : 'off'"
                />
                <span class="small mute">{{ step.date }}</span>
                <span class="step-badge push" :class="step.action">{{ formatBps(step) }}</span>
              </div>
              <div class="num step-rate">{{ step.rate_after.toFixed(2) }}%</div>
              <p class="small mute step-summary">{{ step.summary }}</p>
            </li>
          </ol>
        </section>
      </template>
    </div>
  </div>
</template>

<style scoped>
.space { margin-top: 16px; }
.title-row { gap: 4px; flex-wrap: nowrap; }
.title-row > :first-child { min-width: 0; }
.section { margin-top: 30px; }
.section-head { margin-bottom: 12px; gap: 12px; }
.macro-head { gap: 12px 18px; padding-bottom: 14px; border-bottom: 1px solid var(--line); }
.head-meta { gap: 12px; }

.spread-badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 4px 12px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--soft);
}
.spread-badge.inverted { border-color: var(--fg); }
.spread-val { font-size: 15px; line-height: 1.2; }

.tag {
  display: inline-block;
  font-size: 12px;
  line-height: 1.3;
  color: var(--mute);
  border: 1px solid var(--line);
  border-radius: 4px;
  padding: 1px 6px;
}

.source-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  color: var(--mute);
}
.source-pill .dot { width: 7px; height: 7px; }
.source-pill.live { color: var(--fg); }

/* Countdown strip */
.countdown-strip {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(225px, 1fr));
  gap: 12px;
}
.release-card {
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 12px 14px;
  background: var(--bg);
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.release-top { gap: 8px; }
.release-title { font-size: 14px; font-weight: 500; line-height: 1.45; }
.release-bottom { margin-top: auto; padding-top: 4px; }
.countdown-num { font-size: 17px; }

/* Indicator cards grid */
.indicator-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(225px, 1fr));
  gap: 12px;
}
.cell { position: relative; display: flex; }
.corner { position: absolute; right: 10px; top: 40px; }
.cell .card-name { padding-right: 32px; }
.indicator-card {
  flex: 1; min-width: 0;
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 14px;
  background: var(--bg);
  display: flex;
  flex-direction: column;
  gap: 8px;
  width: 100%;
  transition: border-color 0.15s ease, background-color 0.15s ease;
}
.indicator-card:hover { border-color: var(--fg); background: var(--soft); }
.indicator-card.active {
  border-color: var(--fg);
  background: var(--soft);
  box-shadow: inset 0 0 0 1px var(--fg);
}
.card-name { font-size: 14px; font-weight: 600; line-height: 1.35; }
.card-value { font-size: 24px; line-height: 1.15; }
.sparkline { width: 100%; height: 24px; display: block; overflow: visible; }
.sparkline path {
  fill: none;
  stroke: var(--mute);
  stroke-width: 1.6;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.indicator-card.active .sparkline path { stroke: var(--blue-dot); }
.card-foot { padding-top: 2px; }

/* Detail chart & holdings */
.detail-box {
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 20px 22px;
  background: var(--bg);
}
.detail-head { align-items: flex-start; gap: 14px; }
.detail-tags { gap: 8px; margin-bottom: 6px; }
.detail-title { font-size: 24px; line-height: 1.25; }
.detail-latest { display: flex; flex-direction: column; align-items: flex-end; gap: 2px; }
.detail-big { font-size: 30px; line-height: 1.1; }
.source-link { text-decoration: none; }
.source-link:hover { text-decoration: underline; color: var(--fg); }

.impact-note {
  margin-top: 14px;
  border-left: 2px solid var(--line);
  padding: 4px 12px;
  color: var(--mute);
  font-size: 14px;
}

.chart-meta { margin-top: 16px; gap: 16px; }
.stat-num { font-size: 15px; font-weight: 400; color: var(--fg); margin-left: 4px; }
.readout { display: inline-flex; align-items: center; gap: 6px; }

.chart-wrap { margin-top: 8px; }
.trend-svg { width: 100%; height: auto; display: block; }
.grid-line { stroke: var(--line); stroke-width: 1; stroke-dasharray: 2 3; }
.axis-text { fill: var(--mute); font-size: 11px; font-family: var(--sans); }
.trend-area { fill: var(--blue-dot); fill-opacity: 0.08; }
.trend-line {
  fill: none;
  stroke: var(--blue-dot);
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.trend-dot {
  fill: var(--bg);
  stroke: var(--blue-dot);
  stroke-width: 1.6;
  cursor: pointer;
}
.trend-dot.active { fill: var(--blue-dot); }

.holdings-block { margin-top: 24px; padding-top: 18px; border-top: 1px solid var(--line); }
.who { min-width: 110px; line-height: 1.35; }
.who span { display: block; }
.nowrap { white-space: nowrap; }
.note-cell { min-width: 200px; color: var(--mute); line-height: 1.45; }
.grid-table :is(th, td):last-child { padding-right: 0; }

.sens-pill {
  display: inline-block;
  padding: 1px 8px;
  border-radius: 999px;
  border: 1px solid var(--line);
  font-size: 12px;
  color: var(--mute);
}
.sens-pill.high {
  border-color: var(--fg);
  background: var(--fg);
  color: var(--bg);
}

/* FOMC Timeline */
.timeline-track {
  list-style: none;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
  gap: 10px;
}
.timeline-step {
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 12px 14px;
  background: var(--bg);
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.step-top { gap: 8px; }
.step-top .dot { width: 8px; height: 8px; }
.cut-dot { border-color: var(--blue-dot); background: var(--blue-dot); }
.step-badge {
  font-size: 12px;
  padding: 1px 8px;
  border-radius: 999px;
  border: 1px solid var(--line);
  color: var(--mute);
}
.step-badge.hike {
  border-color: var(--fg);
  background: var(--fg);
  color: var(--bg);
}
.step-badge.cut {
  border-color: var(--blue-dot);
  color: var(--blue-dot);
}
.step-rate { font-size: 20px; line-height: 1.2; }
.step-summary { line-height: 1.45; }

@media (max-width: 720px) {
  .detail-box { padding: 16px; }
  .detail-latest { align-items: flex-start; }
}
</style>
