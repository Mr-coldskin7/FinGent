<script setup lang="ts">
/**
 * 财报 RAG 评测卡片（评测中心顶部）：只读展示最近一次的检索层与回答层报告。
 * 数据来自 /api/v1/eval/rag-reports*，报告由 Eval/rag_eval.py 与 Eval/rag_answer_eval.py 生成。
 */
import { ref, computed, onMounted } from 'vue';
import { API_BASE, apiFetch } from '../utils/api';

type CI = { k?: number; n: number; rate: number | null; ci95: [number, number] };
type Mean = { mean: number | null; ci95: [number, number] | null; n: number; nan_rate: number | null };

interface RetrievalReport {
  created_at: string;
  golden: { n_in_scope: number; n_out_of_scope: number; review_rounds: number };
  k?: number; // hit@k 的 k，由 rag_eval --k 决定，指标键名随之变化
  configs: Record<string, {
    'hit@1': CI; mrr: number | null; latency_ms: { p50: number; p95: number };
    [metric: `hit@${number}`]: CI;
    [byLang: `hit@${number}_by_lang`]: { zh?: CI; en?: CI };
  }>;
  refusal: {
    deterministic_unknown_ticker: CI;
    auroc: number | null;
    at_default_threshold: { threshold: number; answerable_kept: CI; unanswerable_refused: CI };
  };
}

interface AnswerReport {
  created_at: string;
  judge_runs: number;
  versions: { ragas: string; llama_index: string };
  /** 逐题判定合格的题数（reviewed=true 的 in_scope 题） */
  reviewed: number;
  /** 人工复核次数 */
  review_rounds: number;
  summary: {
    judge_model: string;
    gen_model: string;
    n_questions: number;
    citation_valid_rate: Mean;
    citation_no_citation_rate: number;
    /** 非拒答子集的 answer_relevancy（拒答式回答被 RAGAS 判 noncommittal 给 0，见 docs/RAG_TODO.md §8.1） */
    answer_relevancy_non_refusal?: {
      rag?: Mean; norag?: Mean; excluded_rag?: number; excluded_norag?: number;
      faithfulness_rag?: Mean; excluded_faithfulness_rag?: number;
    };
    citation_invalid_total: number;
    arms: { rag: Record<string, Mean>; norag: Record<string, Mean> };
    judge_variance: { rag?: Record<string, { mean_abs_diff: number | null; max_abs_diff: number | null; n: number }> };
  };
}

const retrieval = ref<RetrievalReport | null>(null);
const answer = ref<AnswerReport | null>(null);
const retrievalId = ref('');
const answerId = ref('');
const loaded = ref(false);
const error = ref('');

const METRIC_LABEL: Record<string, string> = {
  faithfulness: '忠实度 faithfulness',
  answer_relevancy: '回答相关性 answer relevancy',
  context_recall: '证据召回 context recall',
  factual_correctness_recall: '参考事实覆盖 factual correctness (recall)',
};
// 各指标适用的组：faithfulness / context_recall 只适用于有证据的一组
const ARMS_FOR: Record<string, ('rag' | 'norag')[]> = {
  faithfulness: ['rag'],
  context_recall: ['rag'],
  answer_relevancy: ['rag', 'norag'],
  factual_correctness_recall: ['rag', 'norag'],
};

function fmtRate(v: number | null | undefined): string {
  return v == null ? '—' : v.toFixed(2);
}
function fmtCI(c: CI | undefined): string {
  if (!c || c.rate == null) return '—';
  return `${c.rate.toFixed(2)} [${c.ci95[0].toFixed(2)}, ${c.ci95[1].toFixed(2)}]`;
}
function fmtMean(m: Mean | undefined): string {
  if (!m || m.mean == null) return '—';
  const ci = m.ci95 ? ` [${m.ci95[0].toFixed(2)}, ${m.ci95[1].toFixed(2)}]` : '';
  return `${m.mean.toFixed(2)}${ci}`;
}

const metricRows = computed(() => {
  const s = answer.value?.summary;
  if (!s) return [];
  // 只显示有数值的组：faithfulness / context_recall 只适用于有证据的一组
  const present = (arm: 'rag' | 'norag', m: string) => s.arms[arm]?.[m]?.mean != null;
  return Object.keys(METRIC_LABEL).map((m) => ({
    key: m,
    label: METRIC_LABEL[m],
    rag: (ARMS_FOR[m] ?? []).includes('rag') && present('rag', m) ? fmtMean(s.arms.rag[m]) : '—',
    norag: (ARMS_FOR[m] ?? []).includes('norag') && present('norag', m) ? fmtMean(s.arms.norag[m]) : '—',
    nan: Math.max(s.arms.rag[m]?.nan_rate ?? 0, s.arms.norag[m]?.nan_rate ?? 0),
  }));
});

const maxVariance = computed(() => {
  const v = answer.value?.summary.judge_variance.rag ?? {};
  const vals = Object.values(v).map((x) => x.mean_abs_diff).filter((x): x is number => x != null);
  return vals.length ? Math.max(...vals) : null;
});

const retrievalK = computed(() => retrieval.value?.k ?? 5);

const configRows = computed(() => {
  const k = retrievalK.value;
  const cfg = retrieval.value?.configs ?? {};
  return Object.entries(cfg).map(([name, m]) => ({
    name,
    hit1: fmtRate(m['hit@1'].rate),
    hit5: fmtCI(m[`hit@${k}`]),
    mrr: fmtRate(m.mrr),
    zh: fmtCI(m[`hit@${k}_by_lang`]?.zh),
    en: fmtCI(m[`hit@${k}_by_lang`]?.en),
    p50: `${m.latency_ms.p50} ms`,
  }));
});

async function getJson(url: string) {
  const r = await apiFetch(`${API_BASE}${url}`);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

async function load() {
  error.value = '';
  try {
    const list = await getJson('/api/v1/eval/rag-reports');
    const latestRet = list.retrieval?.[0]?.report_id;
    const latestAns = list.answer?.[0]?.report_id;
    const [ret, ans] = await Promise.all([
      latestRet ? getJson(`/api/v1/eval/rag-reports/retrieval/${latestRet}`) : null,
      latestAns ? getJson(`/api/v1/eval/rag-reports/answer/${latestAns}`) : null,
    ]);
    retrieval.value = ret?.report ?? null;
    answer.value = ans?.report ?? null;
    retrievalId.value = latestRet ?? '';
    answerId.value = latestAns ?? '';
  } catch (e) {
    error.value = `财报 RAG 报告加载失败：${(e as Error).message}`;
  } finally {
    loaded.value = true;
  }
}

onMounted(load);
</script>

<template>
  <section class="rag-eval">
    <header class="rag-head">
      <div>
        <h2>财报 RAG 评测</h2>
        <p class="muted small">
          检索层确定性可复现；回答层由 RAGAS 打分（裁判模型与生成模型不同），与无证据的对照组比较。样本量小，请看置信区间。
        </p>
      </div>
      <button class="btn-ghost" @click="load">刷新</button>
    </header>

    <p v-if="error" class="alert">{{ error }}</p>
    <p v-else-if="loaded && !retrieval && !answer" class="muted small">
      暂无财报 RAG 报告。运行 <code>uv run python -m Eval.rag_eval run</code> 与
      <code>uv run python -m Eval.rag_answer_eval run</code> 生成。
    </p>

    <div v-else class="rag-grid">
      <!-- 回答层 -->
      <article v-if="answer" class="card">
        <h3>回答层（RAGAS）</h3>
        <p class="muted small">
          生成 <code>{{ answer.summary.gen_model }}</code> · 裁判 <code>{{ answer.summary.judge_model }}</code> ·
          {{ answer.summary.n_questions }} 题（人工复核 {{ answer.review_rounds ?? 0 }} 次）· 打分 {{ answer.judge_runs }} 次 ·
          ragas {{ answer.versions.ragas }} · 报告 <code>{{ answerId }}</code>
        </p>

        <table class="metric-table">
          <thead>
            <tr><th>指标</th><th>有证据</th><th>无证据</th><th title="打分失败或无法计算的比例">NaN</th></tr>
          </thead>
          <tbody>
            <tr v-for="row in metricRows" :key="row.key">
              <td>{{ row.label }}</td>
              <td>{{ row.rag }}</td>
              <td>{{ row.norag }}</td>
              <td :class="{ 'warn-text': row.nan > 0 }">{{ fmtRate(row.nan) }}</td>
            </tr>
          </tbody>
        </table>

        <ul class="facts">
          <li>
            <b>引用有效率</b> {{ fmtMean(answer.summary.citation_valid_rate) }}
            <span class="muted">（无引用的回答 {{ fmtRate(answer.summary.citation_no_citation_rate) }}，无效编号 {{ answer.summary.citation_invalid_total }} 个）</span>
          </li>
          <li v-if="answer?.summary.answer_relevancy_non_refusal">
            <b>回答相关性（非拒答子集）</b>
            {{ fmtMean(answer.summary.answer_relevancy_non_refusal.rag) }}
            vs 无证据 {{ fmtMean(answer.summary.answer_relevancy_non_refusal.norag) }}
            <span class="muted">
              （剔除拒答式回答 {{ answer.summary.answer_relevancy_non_refusal.excluded_rag }}/{{
                answer.summary.answer_relevancy_non_refusal.excluded_norag
              }} 题；拒答由检索层指标衡量，上表全量均值被 noncommittal 判零拉低）
            </span>
          </li>
          <li v-if="answer?.summary.answer_relevancy_non_refusal?.faithfulness_rag">
            <b>忠实度（非拒答子集）</b>
            {{ fmtMean(answer.summary.answer_relevancy_non_refusal.faithfulness_rag) }}
            <span class="muted">
              （剔除拒答式回答 {{ answer.summary.answer_relevancy_non_refusal.excluded_faithfulness_rag }} 题；拒答句无事实主张，被指标判 0 属伪影）
            </span>
          </li>
          <li v-if="maxVariance != null">
            <b>裁判波动</b> 同一批回答两次打分，指标均值的最大平均绝对差 {{ maxVariance.toFixed(3) }}
          </li>
        </ul>
        <p class="muted small">
          引用有效只能证明编号真实存在；忠实度才检查句子内容是否被原文支持。两者差距就是引用校验的盲区。
        </p>
      </article>

      <!-- 检索层 -->
      <article v-if="retrieval" class="card">
        <h3>检索层（确定性）</h3>
        <p class="muted small">
          {{ retrieval.golden.n_in_scope }} 道可回答题 + {{ retrieval.golden.n_out_of_scope }} 道超范围题 · 命中按标注区间重叠或原句包含判定
          · 报告 <code>{{ retrievalId }}</code>
        </p>

        <table class="metric-table">
          <thead>
            <tr><th>配置</th><th>hit@1</th><th>hit@{{ retrievalK }} [95% CI]</th><th>MRR</th><th>中文 hit@{{ retrievalK }}</th><th>英文 hit@{{ retrievalK }}</th></tr>
          </thead>
          <tbody>
            <tr v-for="row in configRows" :key="row.name">
              <td><code>{{ row.name }}</code></td>
              <td>{{ row.hit1 }}</td>
              <td>{{ row.hit5 }}</td>
              <td>{{ row.mrr }}</td>
              <td>{{ row.zh }}</td>
              <td>{{ row.en }}</td>
            </tr>
          </tbody>
        </table>

        <ul class="facts">
          <li>
            <b>未收录股票</b> 确定性拒答 {{ retrieval.refusal.deterministic_unknown_ticker.k }}/{{ retrieval.refusal.deterministic_unknown_ticker.n }}
          </li>
          <li>
            <b>相似度阈值</b> AUROC {{ retrieval.refusal.auroc?.toFixed(2) ?? '—' }}；默认阈值
            {{ retrieval.refusal.at_default_threshold.threshold }} 时可回答题保留
            {{ fmtRate(retrieval.refusal.at_default_threshold.answerable_kept.rate) }}，不可回答题拒答
            {{ fmtRate(retrieval.refusal.at_default_threshold.unanswerable_refused.rate) }}
          </li>
        </ul>
      </article>
    </div>
  </section>
</template>

<style scoped>
.rag-eval {
  margin-bottom: 1.5rem;
}

.rag-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 1rem;
  margin-bottom: 0.75rem;
}

.rag-head h2 {
  font-size: 1.1rem;
  color: #e4e4e7;
}

.rag-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
  gap: 1rem;
}

.card {
  background: #0b0b0c;
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 12px;
  padding: 1.1rem 1.25rem;
}

.card h3 {
  font-size: 0.98rem;
  color: #e4e4e7;
  margin-bottom: 0.25rem;
}

.metric-table {
  width: 100%;
  border-collapse: collapse;
  margin: 0.75rem 0;
  font-size: 0.82rem;
}

.metric-table th,
.metric-table td {
  text-align: left;
  padding: 0.4rem 0.5rem;
  border-bottom: 1px solid rgba(255, 255, 255, 0.06);
  color: rgba(255, 255, 255, 0.8);
}

.metric-table th {
  color: rgba(255, 255, 255, 0.45);
  font-weight: 500;
}

.facts {
  list-style: none;
  padding: 0;
  margin: 0.5rem 0;
  font-size: 0.85rem;
  color: rgba(255, 255, 255, 0.8);
}

.facts li {
  margin-bottom: 0.35rem;
}

.muted {
  color: rgba(255, 255, 255, 0.45);
}

.small {
  font-size: 0.8rem;
}

.alert {
  color: #f87171;
  font-size: 0.85rem;
}

.warn-text {
  color: #fbbf24;
}

code {
  font-size: 0.78rem;
  color: #fbbf24;
}
</style>
