<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef } from 'vue';
import { lang } from '../utils/i18n';
import type { Text } from './content';
import seed from './monitor-seed.json';

type Sample = typeof seed;
type Alert = Omit<Sample['alerts'][number], 'timestamps' | 'symbol' | 'push_channel'> & {
  symbol: string | null;
  push_channel: string | null;
  timestamps: { occurred_at: string; detected_at: string; pushed_at: string | null; discovery_delay_sec: number | null };
};
type Source = Omit<Sample['sources'][number], 'latency_ms' | 'http_status' | 'checked_at'> & {
  latency_ms: number | null; http_status: number | null; checked_at: string | null;
};
type Snapshot = Omit<Sample, 'sources' | 'alerts' | 'failed_symbols' | 'failed_sources'> & {
  sources: Source[]; alerts: Alert[]; failed_symbols?: string[]; failed_sources?: string[];
};

const t = (labels: Text) => labels[lang.value === 'en' ? 1 : 0];
const data = shallowRef<Snapshot>(seed);
const busy = ref(false);
const now = ref(Date.now());
const minutes = computed(() => Math.max(0, Math.floor((now.value - Date.parse(data.value.last_checked_at)) / 60000)));
const clock = new Intl.DateTimeFormat('sv-SE', { timeZone: 'Asia/Shanghai', dateStyle: 'short', timeStyle: 'medium' });
const format = (time: string | null) => time && Number.isFinite(Date.parse(time)) ? clock.format(new Date(time)) : '—';

const regions: Record<string, Text> = {
  US: ['美股 US', 'US'], HK: ['港股 HK', 'HK'], CN: ['A股 CN', 'CN'],
  CRYPTO: ['加密 CRYPTO', 'Crypto'], MACRO: ['宏观 MACRO', 'Macro'],
};
const kinds: Record<string, Text> = {
  price_volume_anomaly: ['行情异动', 'Price moves'], filing_event: ['公告与监管', 'Filings & regulation'],
  macro_event: ['宏观日历', 'Macro calendar'], news_event: ['新闻舆情', 'News'],
  crypto_event: ['加密货币', 'Crypto'], suspicious_transaction: ['可疑交易', 'Suspicious transaction'],
};
const sentiments: Record<string, Text> = { bullish: ['利好', 'Bullish'], bearish: ['利空', 'Bearish'], neutral: ['中性', 'Neutral'] };
const delivery: Record<string, Text> = {
  sent: ['已推送飞书', 'Sent to Feishu'], failed: ['推送失败', 'Failed'], dry_run: ['试运行', 'Dry run'], skipped: ['未推送', 'Skipped'],
};
const pushText = (a: Alert) => a.push_status === 'sent' && a.push_channel === 'wecom'
  ? t(['已推送微信', 'Sent to WeChat'])
  : label(delivery, a.push_status);
const status: Record<string, Text> = { ok: ['正常', 'OK'], degraded: ['受限', 'Degraded'], down: ['不可用', 'Down'] };
const label = (map: Record<string, Text>, key: string) => map[key] ? t(map[key]) : key;
const region = ref('');
const kind = ref('');
const level = ref('');
const options = computed(() => [...new Set(['price_volume_anomaly', 'filing_event', 'macro_event', 'news_event', ...data.value.alerts.map(a => a.event_type)])]);
const filtered = computed(() => data.value.alerts.filter(a =>
  (!region.value || a.region === region.value) && (!kind.value || a.event_type === kind.value) && (!level.value || a.risk_level === level.value)));
const symbols = (a: Alert) => [...new Set([a.symbol, ...a.related_symbols].filter(Boolean))].join(' · ');
function exposure(a: Alert) {
  return ['direct', 'indirect'].map(relation => {
    const paths = a.affected_holdings.filter(h => h.relation === relation).map(h => {
      const path = h.transmission_path.map(id => id === h.portfolio_id ? h.portfolio_name : id).join(' → ');
      return `${path || h.portfolio_name} · ${+(h.weight * 100).toFixed(2)}%`;
    });
    return { relation, paths };
  }).filter(group => group.paths.length);
}

async function refresh(manual = false) {
  busy.value = true;
  try {
    const response = await fetch(manual ? `./monitor.json?t=${Date.now()}` : './monitor.json', { cache: 'no-store' });
    if (!response.ok) throw new Error();
    const snapshot = await response.json();
    if (snapshot.schema_version !== '1.0' || !Array.isArray(snapshot.alerts) || !Array.isArray(snapshot.sources)
      || !snapshot.summary || !Number.isFinite(Date.parse(snapshot.last_checked_at))
      || !snapshot.sources.every((s: Source) => s?.source_id && ['ok', 'degraded', 'down'].includes(s.status))
      || !snapshot.alerts.every((a: Alert) => a?.timestamps && typeof a.title === 'string' && typeof a.event_type === 'string'
        && typeof a.source_url === 'string' && Array.isArray(a.related_symbols)
        && Array.isArray(a.human_confirm_items) && a.human_confirm_items.every(item => item?.text)
        && Array.isArray(a.affected_holdings)
        && a.affected_holdings.every(h => Array.isArray(h.transmission_path)))) throw new Error();
    data.value = snapshot;
  } catch {
    data.value = seed;
  } finally {
    if (!options.value.includes(kind.value)) kind.value = '';
    now.value = Date.now();
    busy.value = false;
  }
}
let timer: number;
onMounted(() => {
  void refresh();
  timer = window.setInterval(() => { now.value = Date.now(); }, 60000);
});
onBeforeUnmount(() => window.clearInterval(timer));
</script>

<template>
  <div class="monitor">
    <p v-if="data.is_fallback_replay" class="notice" role="status">
      <strong>{{ t(['内置历史巡检快照（待定时任务刷新）', 'Historical snapshot · awaiting scheduled patrol']) }}</strong>
      {{ t(['当前展示内置历史巡检快照，GitHub Actions 定时巡检将自动覆盖为最新实时数据。', 'GitHub Actions will replace this replay with the latest patrol results.']) }}
    </p>
    <div class="patrol">
      <div aria-live="polite">
        <span>{{ t(['上次巡检时间', 'Last patrol']) }} · UTC+8</span>
        <div class="time">{{ format(data.last_checked_at) }}</div>
        <small class="mute">{{ minutes.toLocaleString() }} {{ t(['分钟前 · 定时巡检可能延迟数分钟', 'min ago · Scheduling may take a few extra minutes.']) }}</small>
      </div>
      <div class="flex">
        <button class="btn" type="button" :disabled="busy" @click="refresh(true)">{{ busy ? t(['刷新中', 'Loading']) : t(['刷新数据', 'Refresh']) }}</button>
        <a class="btn replay" href="./replay/">{{ t(['打开 CPI 之夜完整回放 →', 'Full CPI night replay →']) }}</a>
      </div>
    </div>

    <section>
      <div class="heading">
        <h2>{{ t(['数据源', 'Sources']) }}</h2>
        <span v-if="data.is_fallback_replay">{{ t(['离线未探测', 'Offline · untested']) }} · {{ data.sources.length }}</span>
        <span v-else>{{ t(['正常', 'OK']) }} {{ data.summary.sources_ok }} / {{ t(['总计', 'Total']) }} {{ data.summary.sources_total }}</span>
      </div>
      <ul class="sources">
        <li v-for="s in data.sources" :key="s.source_id" :title="s.note">
          <i class="dot" :class="data.is_fallback_replay ? 'off' : s.status" />
          <div>{{ lang === 'en' ? s.name_en : s.name_zh }}
            <small class="mute">{{ s.region }} · {{ s.latency_ms == null ? '—' : s.latency_ms + ' ms' }}
              <template v-if="!data.is_fallback_replay"> · {{ label(status, s.status) }}</template>
            </small>
          </div>
        </li>
      </ul>
      <p v-if="data.failed_symbols?.length || data.failed_sources?.length" class="fault">
        {{ t(['部分采集失败', 'Incomplete coverage']) }} · {{ [...(data.failed_symbols || []), ...(data.failed_sources || [])].join(', ') }}
      </p>
    </section>

    <section>
      <div class="heading">
        <h2>{{ t(['预警时间线', 'Alert timeline']) }}</h2>
        <span aria-live="polite">{{ filtered.length }} / {{ data.summary.total_alerts }}</span>
      </div>
      <p class="mute small">{{ data.summary.scanned_portfolios }} {{ t(['个样例组合', 'sample portfolios']) }} · {{ data.summary.scanned_symbols }} {{ t(['个标的', 'symbols']) }} · {{ t(['时间均为北京时间', 'Times in UTC+8']) }}</p>
      <div class="filters">
        <label>{{ t(['地区', 'Region']) }}
          <select v-model="region" name="region">
            <option value="">{{ t(['全部', 'All']) }}</option>
            <option v-for="(name, key) in regions" :key="key" :value="key">{{ t(name) }}</option>
          </select>
        </label>
        <label>{{ t(['事件类型', 'Event type']) }}
          <select v-model="kind" name="event">
            <option value="">{{ t(['全部', 'All']) }}</option>
            <option v-for="key in options" :key="key" :value="key">{{ label(kinds, key) }}</option>
          </select>
        </label>
        <label>{{ t(['风险等级', 'Risk']) }}
          <select v-model="level" name="level">
            <option value="">{{ t(['全部', 'All']) }}</option>
            <option v-for="risk in ['HIGH', 'MEDIUM', 'LOW']" :key="risk">{{ risk }}</option>
          </select>
        </label>
      </div>
      <p v-if="!filtered.length" class="empty">{{ data.alerts.length ? t(['没有符合筛选条件的预警。', 'No matching alerts.']) : t(['本轮未发现预警。', 'No alerts this patrol.']) }}
        <a href="./replay/">{{ t(['打开 CPI 之夜完整回放 →', 'Full CPI night replay →']) }}</a>
      </p>
      <article v-for="a in filtered" :key="a.alert_id" class="alert">
        <div class="flex tags">
          <strong :class="a.risk_level">{{ a.risk_level }}</strong>
          <span>{{ a.region }}</span>
          <span>{{ label(kinds, a.event_type) }}</span>
          <strong v-if="a.is_simulated" class="sim">{{ t(['模拟数据', 'Simulated']) }}</strong>
          <span v-if="a.sentiment">{{ label(sentiments, a.sentiment) }}</span>
        </div>
        <h3>{{ a.title.replace(/^(HIGH|MEDIUM|LOW)[：:]\s*/, '') }}</h3>
        <p class="symbols">{{ symbols(a) }}</p>
        <p v-if="a.llm_reason">{{ a.llm_reason }}</p>
        <p>{{ a.impact_analysis || a.summary }}</p>
        <div class="times">
          <div>{{ t(['发布', 'Published']) }}<time>{{ format(a.timestamps.occurred_at) }}</time></div>
          <div>{{ t(['发现', 'Detected']) }}<time>{{ format(a.timestamps.detected_at) }}</time>
            <small v-if="a.timestamps.discovery_delay_sec != null">{{ t(['耗时', 'Delay']) }} {{ a.timestamps.discovery_delay_sec }} s</small>
          </div>
          <div>{{ t(['推送', 'Pushed']) }}<time>{{ format(a.timestamps.pushed_at) }}</time>
            <small>{{ pushText(a) }}</small>
          </div>
        </div>
        <div v-if="a.affected_holdings.length" class="holdings">
          <h4>{{ t(['关联持仓', 'Portfolio exposure']) }}</h4>
          <div v-for="{ relation, paths } in exposure(a)" :key="relation">
            <span class="mute">{{ relation === 'direct' ? t(['直接持仓', 'Direct']) : t(['间接传导', 'Indirect']) }}</span>
            <p>{{ paths[0] }}</p>
            <details v-if="paths.length > 1">
              <summary>{{ t(['更多路径', 'More paths']) }} ({{ paths.length - 1 }})</summary>
              <p v-for="path in paths.slice(1)" :key="path">{{ path }}</p>
            </details>
          </div>
        </div>
        <h4 v-if="a.human_confirm_items.length">{{ t(['待人工确认', 'Human review']) }}</h4>
        <ol><li v-for="item in a.human_confirm_items" :key="item.id">{{ item.text }}</li></ol>
        <a v-if="a.source_url?.startsWith('https://')" class="source" :href="a.source_url" target="_blank" rel="noopener noreferrer">{{ a.source_name || t(['原文', 'Source']) }} ↗</a>
        <span v-else class="mute">{{ a.source_name }}</span>
      </article>
    </section>
    <p class="mute small">{{ t([data.disclaimer, 'Public market data for sample portfolios. For demonstration only. This is not investment advice.']) }}</p>
  </div>
</template>

<style scoped>
.monitor { margin-top: 24px; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.notice, .sim { background: #fff2cf; color: #704000; }
.notice { padding: 12px 16px; border-left: 3px solid #bc7900; font-size: 14px; }
.notice strong { display: block; font-size: 16px; }
.patrol, .heading { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
.patrol, section { padding-block: 24px; }
.time { font: 400 clamp(28px, 3vw, 38px)/1.3 var(--serif); }
.btn { min-height: 44px; padding-inline: 16px; font-size: 15px; }
.replay, .HIGH { color: var(--bg); background: var(--fg); text-decoration: none; }
section, article { border-top: 1px solid var(--line); }
ul { list-style: none; }
.sources { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 18px 12px; margin-top: 18px; font-size: 14px; }
.sources li { display: flex; gap: 8px; align-items: baseline; }
.sources small { display: block; font-size: 12px; }
.dot:not(.off) { background: currentColor; border-color: currentColor; }
.ok { color: var(--green); }
.down { color: var(--red); }
.degraded { color: #ce8406; }
.fault { margin-top: 14px; }
.filters, .times { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-block: 18px; font-size: 14px; }
label { min-width: 0; color: var(--mute); }
select { width: 100%; height: 44px; padding-inline: 10px; margin-top: 4px; background: var(--bg); color: var(--fg); border: 1px solid var(--line); border-radius: 8px; }
.alert, .empty { padding-block: 26px; }
.tags { font-size: 14px; }
.tags strong { padding: 1px 9px; border: 1px solid var(--line); border-radius: 5px; }
h3 { font: 400 clamp(23px, 2.4vw, 30px)/1.35 var(--serif); margin: 14px 0 6px; }
.symbols { font-weight: 600; margin-bottom: 6px; }
.times { gap: 0; background: var(--soft); padding-block: 14px; border-radius: 8px; color: var(--mute); }
.times div { padding-inline: 16px; }
.times div + div { border-left: 1px solid var(--line); }
time { display: block; color: var(--fg); font-size: 16px; }
.holdings { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 4px 18px; margin-bottom: 18px; }
h4 { grid-column: 1/-1; font-weight: 600; }
summary, .source { cursor: pointer; padding-block: 10px; min-height: 44px; font-size: 14px; }
.source { display: inline-block; margin-top: 6px; }
ol { padding-left: 1.4em; }
@media (max-width: 640px) {
  .sources { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px 6px; }
  .holdings { grid-template-columns: 1fr; }
  .btn { padding-inline: 12px; font-size: 14px; }
  .filters { gap: 6px; grid-template-columns: 1fr 1.2fr 1fr; }
  select { padding-inline: 4px; }
  .times div { padding-inline: 7px; }
  time { font-size: 14px; }
  .patrol, section { padding-block: 18px; }
}
</style>
