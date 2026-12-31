<script setup lang="ts">
/** 经营监测：SEC 最新一期财报和去年同期比。官网没有后端，用 demo 传入数据。 */
import { computed, onMounted, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { lang, tr, tx } from '../../utils/i18n';
import { opened, requested, type Level } from '../../utils/risk';
import { call } from '../../utils/studio';
import RiskDots from '../dots/RiskDots.vue';

interface Metric { metric: string; label: string; current: number; previous: number; change: number; change_type: 'relative' | 'difference'; unit: string; period: string }
interface Company {
  symbol: string; name: string; held: boolean; watched: boolean; status: 'ok' | 'no_data' | 'not_covered' | 'failed';
  metrics: Metric[]; findings: { metric: string; severity: 'weak' | 'strong' }[]; not_computed: { label: string; reason: string }[];
  risk_level: Level | null; rule_reason: string; form?: string; filed?: string; period_end?: string; stale?: boolean; source_url?: string;
  alert_id: string | null; event: Record<string, unknown> | null;
}
export interface Found { watch: { demo: boolean; notice: string }; companies: Company[] }

const props = defineProps<{ demo?: Found }>();
const found = ref<Found | null>(null);
const loading = ref(false);
const error = ref('');
const covered = computed(() => found.value?.companies.filter((c) => c.status === 'ok') ?? []);
const rest = computed(() => found.value?.companies.filter((c) => c.status !== 'ok') ?? []);

async function load() {
  if (props.demo) { found.value = props.demo; return; }
  loading.value = true;
  error.value = '';
  try {
    found.value = await call<Found>('/risk/financials');
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    loading.value = false;
  }
}
/** 比率类：流动比率是倍数，其余是百分比 */
function figure(m: Metric, v: number): string {
  if (m.metric === 'current_ratio') return v.toFixed(2);
  if (m.unit === 'ratio') return `${(v * 100).toFixed(1)}%`;
  return `${new Intl.NumberFormat(lang.value === 'en' ? 'en' : 'zh-CN', { notation: 'compact', maximumFractionDigits: 2 }).format(v)} ${m.unit}`;
}
function change(m: Metric): string {
  const sign = m.change < 0 ? '−' : '+';
  const v = Math.abs(m.change);
  if (m.change_type === 'relative') return `${sign}${(v * 100).toFixed(1)}%`;
  if (m.metric === 'current_ratio') return `${sign}${v.toFixed(2)}`;
  if (m.unit === 'ratio') return tx('{0} 个百分点', `${sign}${(v * 100).toFixed(1)}`);
  return `${sign}${figure(m, v)}`;
}
const flagged = (c: Company, m: Metric) => c.findings.find((f) => f.metric === m.metric)?.severity;
function consult(c: Company) {
  if (c.alert_id) opened.value = c.alert_id;
  else requested.value = { event: c.event!, title: String(c.event!.title) };
}
onMounted(load);
</script>

<template>
  <div class="view">
    <div class="pad">
      <div class="flex"><h2>{{ tx('经营监测') }}</h2><button v-if="!demo" type="button" class="btn slim push" :disabled="loading" @click="load">{{ tx('刷新') }}</button></div>
      <p class="mute">{{ tx('用美国 SEC 的财报原始数据，把最新一期和去年同期对比，发现收入、盈利、现金流和负债的恶化。') }}</p>
      <p v-if="error" class="fault" role="alert">{{ error }}</p>
      <p v-if="loading && !found" class="flex mute" role="status"><i class="dot run" />{{ tx('正在读取 SEC 财报，第一次约需十几秒') }}</p>
      <template v-if="found">
        <p v-if="found.watch.demo && found.watch.notice" class="small mute">{{ tx(found.watch.notice) }}</p>
        <details v-for="c in covered" :key="c.symbol" class="company" data-testid="company" :open="!!c.findings.length">
          <summary>
            <i class="dot" :class="c.findings.length ? 'on' : 'off'" /><b>{{ tr(c.name) }}</b><span class="small mute">{{ c.symbol }}</span>
            <span v-if="c.watched" class="tag">{{ tx('贷后观察（演示）') }}</span>
            <span class="push"><RiskDots v-if="c.risk_level" :level="c.risk_level" text /><span v-else class="small mute">{{ c.metrics.length ? tx('没有发现异常') : tx('无法判断') }}</span></span>
          </summary>
          <p class="small mute">{{ c.form }}{{ tx('，') }}{{ tx('报告期截至 {0}，{1} 提交', c.period_end, c.filed) }} <a v-if="c.source_url" :href="c.source_url" target="_blank" rel="noopener noreferrer">{{ tx('查看 SEC 原文') }}</a></p>
          <p v-if="c.stale" class="fault small">{{ tx('SEC 数据里没有更新的财报，下面的数字可能已经过时。') }}</p>
          <ul class="metrics">
            <li v-for="m in c.metrics" :key="m.metric" :class="{ bad: flagged(c, m) }">
              <span>{{ tx(m.label) }}</span><b class="num">{{ figure(m, m.current) }}</b><span class="num mute">{{ tx('去年同期 {0}', figure(m, m.previous)) }}</span><span class="num">{{ change(m) }}</span>
              <span class="small">{{ flagged(c, m) === 'strong' ? tx('明显恶化') : flagged(c, m) ? tx('异常') : '' }}</span>
            </li>
          </ul>
          <details v-if="c.not_computed.length" class="small"><summary class="mute">{{ tx('{0} 项无法计算', c.not_computed.length) }}</summary><p v-for="n in c.not_computed" :key="n.label" class="mute">{{ tx(n.label) }}{{ tx('：') }}{{ tr(n.reason) }}</p></details>
          <button v-if="!demo && (c.alert_id || c.event)" type="button" class="btn slim" @click="consult(c)">{{ c.alert_id ? tx('查看预警') : tx('发起会诊') }}</button>
        </details>
        <section v-if="rest.length"><h3>{{ tx('没有财报数据') }}</h3><p v-for="c in rest" :key="c.symbol" class="small"><b>{{ tr(c.name) }}</b> <span class="mute">{{ c.symbol }}{{ tx('，') }}{{ tr(c.rule_reason) }}</span></p></section>
        <p class="small mute">{{ tx('固定规则，没有用违约数据校准。银行和保险公司只检查是否亏损，周期性下滑也可能被标出，需要人工核对原文。') }}</p>
      </template>
    </div>
  </div>
</template>

<style scoped>
.company { padding: 14px 0; border-bottom: 1px solid var(--line); overflow-wrap: anywhere; }
.company > summary { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 12px; cursor: pointer; }
.company > :not(summary) { margin-top: 10px; }
.push { margin-left: auto; }
.metrics { list-style: none; }
.metrics li { display: grid; grid-template-columns: 1.3fr 1.2fr 1.6fr 1fr .8fr; gap: 4px 12px; padding: 7px 0; border-top: 1px solid var(--line); }
.metrics li.bad { font-weight: 600; }
section { margin: 28px 0 14px; }
.tag { padding: 1px 8px; border: 1px solid var(--fg); border-radius: 999px; font-size: 12px; font-weight: 600; white-space: nowrap; }
@media (max-width: 720px) { .metrics li { grid-template-columns: 1fr 1fr; } }
</style>
