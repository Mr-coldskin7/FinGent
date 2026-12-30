<script setup lang="ts">
import { computed, onMounted, ref, shallowRef } from 'vue';
import { lang } from '../utils/i18n';
import type { Text } from './content';
import seed from './eval-seed.json';

const t = (pair: Text) => pair[lang.value === 'en' ? 1 : 0];
type Rate = number | null;
type Timing = { n: number; min: number; p50: number; p95: number; max: number };
type Method = 'keyword_rule' | 'local_llm' | 'llm_judge';
type Score = {
  matrix: Record<'tp' | 'fp' | 'fn' | 'tn', number>;
  false_positive_rate: Rate; false_negative_rate: Rate; precision: Rate; recall: Rate;
};
type Result = Score & { raw_alert_count: number; duplicate_alerts: number; deduplicated_alerts: number };
interface Snapshot {
  schema_version: string;
  meta: { pool_sha256: string; sample_size: number; positive_samples: number; label_mode: string; models: Partial<Record<Method, string>> };
  methods: { keyword_rule: Result } & Partial<Record<Method, Result>>;
  cases: { sample_id: string; reference: string; levels: Partial<Record<Method, string>>; related_symbols: string[] }[];
  agreement: { exact_agreement: Rate; binary_agreement: Rate; cohen_kappa: Rate } | null;
  live_discovery_latency: { stats: Timing | null };
  analyzer_processing_ms: Record<Method, Timing | null>;
  push_delivery_ms: Timing | null;
  historical: Score & { sample_size: number; error_cases: typeof seed.historical.error_cases };
}

const snapshot = shallowRef<Snapshot>(seed);
const fallback = ref(false);
const names: Record<Method, Text> = {
  keyword_rule: ['按股关键词', 'Per-symbol keywords'],
  local_llm: ['去重 + 本地 LLM', 'Dedup + local LLM'],
  llm_judge: ['去重 + 云端 LLM', 'Dedup + cloud LLM'],
};
const methods = computed(() => (Object.keys(names) as Method[]).filter(k => k !== 'local_llm' || snapshot.value.methods[k]));
const pct = (n: Rate) => n == null ? '—' : (100 * n).toFixed(2) + '%';
const grading = computed(() => {
  switch (snapshot.value.meta.label_mode) {
    case 'adjudicated': return t(['已导入仲裁等级', 'Adjudicated labels']);
    case 'conservative_union': return t(['双人较高等级 · 待仲裁', 'Higher of two grades · pending review']);
    default: return t(['C 单人草稿 · 待复核', 'C draft · awaiting review']);
  }
});
const baseline = computed(() => snapshot.value.methods.keyword_rule);
const cloud = computed(() => snapshot.value.methods.llm_judge?.matrix);
const cloudComparison = computed(() => {
  if (!cloud.value) return '';
  const delta = cloud.value.fp - baseline.value.matrix.fp;
  if (delta === 0) return t(['误报数与关键词相同', 'Same number of false positives as keywords']);
  return delta < 0
    ? t([`比关键词少误报 ${-delta} 条`, `${-delta} fewer false positives than keywords`])
    : t([`比关键词多误报 ${delta} 条`, `${delta} more false positives than keywords`]);
});
const matrixKeys = ['tp', 'fp', 'fn', 'tn'] as const;
const rates = ['false_positive_rate', 'false_negative_rate', 'precision', 'recall'] as const;
const rateLabels = computed(() => [t(['误报率 FPR', 'FPR']), t(['漏报率 FNR', 'FNR']), t(['精确率', 'Precision']), t(['召回率', 'Recall'])]);
const cases: Record<string, Text> = {
  N03: ['SEC 通报中的涉案机构与持仓没有明确联系。本地模型把监管调查泛化到了科技股。', 'The SEC release establishes no link to the holdings. The local model extended the allegations to technology stocks.'],
  N06: ['芯片法案报道出现在三只股票的订阅中。按文章合并后只需判定一次。', 'Three stock feeds carried the same chip bill story. It needs only one decision.'],
  N08: ['Meta 的罚款与准备金可能存在缺口。原关键词表未命中。', 'The report flags a potential gap in Meta’s legal reserves. No keyword matched.'],
  N09: ['标题说“不会签署”。仅凭这一表态无法确认法案是否失效，应复核生效条件。', '“Won’t sign” does not settle the bill’s legal status. Check how the bill takes effect.'],
};
const historicalEn: Record<string, [string,string]> = {
  B04: ['CPI came in below forecasts but triggered HIGH.', 'Check the direction of the surprise and independent downside signals.'],
  B07: ['A routine AMAT vote triggered MEDIUM.', 'Downgrade verified routine votes only if Item 5.07 stands alone.'],
  B26: ['A 17.59% META rally triggered a downside alert.', 'Treat upside volatility alone as information for long holdings.'],
  B15: ['MSFT fell 1.30% without a trigger, then lagged SPY by 5.65 points in five days.', 'Review trailing five-day relative returns below the historical tenth percentile.'],
};
const timingRows = computed(() => {
  const s = snapshot.value;
  return [
    { name: t(['发布至抓取', 'Publication to fetch']), timing: s.live_discovery_latency.stats, divisor: 3600, unit: 'h' },
    ...methods.value.map(key => ({ name: t(names[key]), timing: s.analyzer_processing_ms[key],
      divisor: key === 'keyword_rule' ? 1 : 1000, unit: key === 'keyword_rule' ? 'ms' : 's' })),
    { name: t(['飞书投递', 'Feishu delivery']), timing: s.push_delivery_ms, divisor: 1, unit: 'ms' },
  ];
});
const quantiles = ['min', 'p50', 'p95', 'max'] as const;

function valid(data: Snapshot) {
  if (data?.schema_version !== 'news-v1' || data.meta?.sample_size !== 20 || data.historical?.sample_size !== 28 ||
    typeof data.meta.pool_sha256 !== 'string' || !data.methods?.keyword_rule || !data.historical.matrix || !Array.isArray(data.historical.error_cases) ||
    !Array.isArray(data.cases) || !data.meta.models || !data.live_discovery_latency || !data.analyzer_processing_ms) return false;
  return Object.values(data.methods).every(s => s?.matrix && matrixKeys.reduce((sum,k) => sum + s.matrix[k], 0) === 20)
    && data.historical.error_cases.every(c => c?.case_id && c.candidate_rule && c.what_happened)
    && data.cases.every(c => c?.levels && Array.isArray(c.related_symbols));
}
onMounted(async () => {
  try {
    const res = await fetch('./eval-news.json', { cache: 'no-store' });
    if (!res.ok) throw new Error();
    const data = await res.json();
    if (!valid(data)) throw new Error();
    snapshot.value = data;
  } catch {
    fallback.value = true;
  }
});
</script>

<template>
  <div class="evaluation">
    <p v-if="fallback" role="status" class="notice">{{ t(['在线数据不可用，当前显示内置评测快照。', 'Showing the bundled snapshot while the online report is unavailable.']) }}</p>
    <section>
      <div class="heading">
        <h2>{{ t(['新闻降噪与相关性', 'News relevance and duplicate alerts']) }}</h2>
        <span class="badge"><i class="dot" />{{ grading }}</span>
      </div>
      <p class="mute">{{ t(['20 篇新闻按 MEDIUM 及以上计为预警。每篇只计一次命中或错误。', '20 articles, with MEDIUM or HIGH counted as alerts. Each article contributes one classification.']) }}</p>
      <div class="highlights">
        <div><small>{{ t(['参考预警数', 'Reference positives']) }}</small><strong>{{ snapshot.meta.positive_samples }} / 20</strong></div>
        <div><small>{{ t(['关键词报警 · 按股 → 按篇', 'Keyword alerts · stocks → articles']) }}</small><strong>{{ baseline.raw_alert_count }} → {{ baseline.deduplicated_alerts }}</strong></div>
        <div><small>{{ t(['可合并的重复报警', 'Redundant alerts']) }}</small><strong>{{ baseline.duplicate_alerts }}</strong></div>
      </div>
      <div class="scroll" tabindex="0">
        <table>
          <thead><tr>
            <th>{{ t(['方法', 'Method']) }}</th><th>{{ t(['原始', 'Raw']) }}</th><th>{{ t(['重复', 'Extra']) }}</th><th>{{ t(['合并后', 'Unique']) }}</th>
            <th v-for="key in matrixKeys" :key="key">{{ key.toUpperCase() }}</th><th v-for="label in rateLabels" :key="label">{{ label }}</th>
          </tr></thead>
          <tbody>
            <tr v-for="key in methods" :key="key">
              <th scope="row">{{ t(names[key]) }}<small v-if="snapshot.meta.models[key]">{{ snapshot.meta.models[key] }}</small></th>
              <template v-if="snapshot.methods[key]">
                <td>{{ snapshot.methods[key].raw_alert_count }}</td><td>{{ snapshot.methods[key].duplicate_alerts }}</td><td>{{ snapshot.methods[key].deduplicated_alerts }}</td>
                <td v-for="k in matrixKeys" :key="k">{{ snapshot.methods[key].matrix[k] }}</td>
                <td v-for="k in rates" :key="k">{{ pct(snapshot.methods[key][k]) }}</td>
              </template>
              <td v-else class="mute" colspan="11">{{ t(['待云端实测', 'Cloud run pending']) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p v-if="cloud" class="finding">
        {{ t(['云端模型命中', 'Cloud model hits']) }} {{ cloud.tp }} / {{ snapshot.meta.positive_samples }} ·
        {{ t(['误报', 'False positives']) }} {{ cloud.fp }} / {{ snapshot.meta.sample_size - snapshot.meta.positive_samples }}
        <span class="small">{{ cloudComparison }}</span>
      </p>
      <p v-if="snapshot.methods.local_llm" class="finding">
        {{ t(['本地模型命中', 'Local model hits']) }} {{ snapshot.methods.local_llm.matrix.tp }} / {{ snapshot.meta.positive_samples }} ·
        {{ t(['误报', 'False positives']) }} {{ snapshot.methods.local_llm.matrix.fp }} / {{ snapshot.meta.sample_size - snapshot.meta.positive_samples }}
        <span class="small">{{ t(['去重减少同文重复，相关性判断仍需单独验证。', 'Merging copies removes repeat alerts. Relevance still needs separate validation.']) }}</span>
      </p>
      <p class="small mute">{{ t(['关键词按股计数，模型先合并再判定。误报率以应静默样本为分母，漏报率以应预警样本为分母。', 'Keywords count each stock. Models judge merged articles. FPR uses reference negatives and FNR uses reference positives.']) }}</p>
      <p v-if="snapshot.agreement">{{ t(['四级完全一致率', 'Exact grade agreement']) }} {{ pct(snapshot.agreement.exact_agreement) }} · {{ t(['预警一致率', 'Binary agreement']) }} {{ pct(snapshot.agreement.binary_agreement) }} · Cohen κ {{ snapshot.agreement.cohen_kappa ?? '—' }}</p>
      <p v-else class="small mute">{{ t(['等待 B 独立交表，双人一致率和 Cohen κ 暂缺。', 'Agreement and Cohen’s κ await the independent B labels.']) }}</p>
      <details open>
        <summary>{{ t(['逐例核查', 'Case review']) }}</summary>
        <article v-for="c in snapshot.cases" :key="c.sample_id">
          <span>{{ c.sample_id }} <small>{{ c.related_symbols.join(' · ') }}</small></span>
          <div>
            <p v-if="cases[c.sample_id]">{{ t(cases[c.sample_id]!) }}</p>
            <div class="flex small mute">
              <span>{{ t(['参考', 'Reference']) }} {{ c.reference }}</span>
              <template v-for="key in methods" :key="key"><span v-if="c.levels[key]">{{ t(names[key]) }} {{ c.levels[key] }}</span></template>
            </div>
          </div>
        </article>
      </details>
    </section>

    <section>
      <h2>{{ t(['发现时延与判定耗时', 'Discovery latency and processing time']) }}</h2>
      <p>{{ t(['发布至抓取 = fetched_at − published_at。14 天回看样本包含积压旧闻，无法代表持续巡检的响应速度。', 'Discovery uses fetched_at − published_at. This 14-day backfill includes older stories and cannot measure continuous monitoring speed.']) }}</p>
      <div class="scroll" tabindex="0">
        <table>
          <thead><tr><th>{{ t(['环节', 'Stage']) }}</th><th>n</th><th v-for="q in quantiles" :key="q">{{ q }}</th></tr></thead>
          <tbody><tr v-for="row in timingRows" :key="row.name">
            <th scope="row">{{ row.name }}</th>
            <template v-if="row.timing">
              <td>{{ row.timing.n }}</td>
              <td v-for="q in quantiles" :key="q">{{ +(row.timing[q] / row.divisor).toPrecision(4) }} {{ row.unit }}</td>
            </template>
            <td v-else colspan="5" class="mute">{{ t(['暂无实测数据', 'Not measured']) }}</td>
          </tr></tbody>
        </table>
      </div>
      <p class="mute small">{{ t(['分位数取最近秩。watch 每轮等待 900 秒，GitHub Actions 每小时第 0、25、50 分钟触发。调度间隔不保证送达时间。', 'Nearest-rank percentiles. The watch loop waits 900 s. Actions runs at minutes 0, 25 and 50 each hour. Scheduling does not guarantee delivery time.']) }}</p>
    </section>

    <section>
      <div class="heading">
        <h2>{{ t(['历史窗口冻结盲测', 'Frozen historical benchmark']) }}</h2>
        <span class="badge"><i class="dot on" />REPORT_v1 · 2022</span>
      </div>
      <p class="mute">{{ t(['28 个行情、8-K 公告及宏观窗口，正负各 14 个。与新闻集分开计分，结果仅限本批样本。', '28 market, 8-K and macro windows, split evenly between positives and negatives. Scored separately from news. Results apply only to this sample.']) }}</p>
      <div class="scroll" tabindex="0">
        <table>
          <thead><tr><th>{{ t(['阈值', 'Threshold']) }}</th><th v-for="k in matrixKeys" :key="k">{{ k.toUpperCase() }}</th><th v-for="label in rateLabels" :key="label">{{ label }}</th></tr></thead>
          <tbody><tr><th scope="row">MEDIUM+</th>
            <td v-for="k in matrixKeys" :key="k">{{ snapshot.historical.matrix[k] }}</td>
            <td v-for="k in rates" :key="k">{{ pct(snapshot.historical[k]) }}</td>
          </tr></tbody>
        </table>
      </div>
      <h3>{{ t(['四个错误案例与待审批规则', 'Four errors and proposed rules awaiting approval']) }}</h3>
      <article v-for="c in snapshot.historical.error_cases" :key="c.case_id">
        <span>{{ c.case_id }} · {{ c.type === 'false_positive' ? 'FP' : 'FN' }}<small>{{ c.symbol }}</small></span>
        <div>
          <p>{{ t([c.what_happened, historicalEn[c.case_id]?.[0] ?? c.what_happened]) }}</p>
          <p class="mute small">{{ t([c.candidate_rule, historicalEn[c.case_id]?.[1] ?? c.candidate_rule]) }}</p>
        </div>
      </article>
    </section>
    <div class="flex small mute">
      <a href="./eval-news.json" download>{{ t(['下载脱敏成绩单', 'Download public results']) }}</a>
      <span>{{ t(['新闻池指纹', 'Pool hash']) }} · {{ snapshot.meta.pool_sha256.slice(0, 12) }}</span>
    </div>
  </div>
</template>

<style scoped>
.evaluation { margin-top: 32px; font-variant-numeric: tabular-nums; }
.notice { padding: 12px 18px; border-left: 2px solid; background: var(--soft); }
section { margin-bottom: 42px; padding-top: 26px; border-top: 1px solid var(--line); }
.heading { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }
.badge { display: inline-flex; align-items: center; gap: 8px; font-size: 13px; }
h2 { font-size: clamp(25px, 3vw, 36px); }
section > p { margin-top: 10px; }
.highlights { display: grid; grid-template-columns: repeat(3, 1fr); margin: 24px 0 4px; background: var(--soft); border-radius: 16px; padding: 22px 0; }
.highlights div { padding: 0 24px; border-left: 1px solid var(--line); }
.highlights div:first-child { border: 0; }
strong { font: 400 clamp(30px, 4vw, 50px)/1.3 var(--serif); }
small { display: block; font-size: 13px; color: var(--mute); font-weight: 400; }
.scroll { overflow: auto; margin: 14px 0; }
table { width: 100%; border-collapse: collapse; font-size: 14px; white-space: nowrap; }
th, td { padding: 13px 9px; border-bottom: 1px solid var(--line); text-align: right; }
th { font-weight: 500; }
thead th { font-size: 13px; color: var(--mute); }
th:first-child { position: sticky; left: 0; text-align: left; padding-left: 0; background: var(--bg); }
.finding { padding-left: 14px; border-left: 2px solid var(--fg); }
.finding span { display: block; }
details, h3 { margin-top: 28px; }
summary { cursor: pointer; }
article { display: grid; grid-template-columns: 140px 1fr; gap: 14px; padding: 16px 0; border-bottom: 1px solid var(--line); }
article p + * { margin-top: 5px; }
@media (max-width: 640px) {
  .highlights { grid-template-columns: 1fr; gap: 12px; padding: 16px; }
  .highlights div { padding: 0; border: none; display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  article { grid-template-columns: 1fr; gap: 6px; }
  th small { white-space: normal; max-width: 136px; overflow-wrap: anywhere; }
}
</style>
