<script setup lang="ts">
/**
 * 财报 RAG 评测卡片（评测中心顶部）：只读展示最近一次的检索层与回答层报告。
 * 数据来自 /api/v1/eval/rag-reports*，报告由 Eval/rag_eval.py 与 Eval/rag_answer_eval.py 生成。
 */
import { tx } from '../utils/i18n';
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
  return v == null ? tx('无') : v.toFixed(2);
}
function fmtCI(c: CI | undefined): string {
  if (!c || c.rate == null) return tx('无');
  return `${c.rate.toFixed(2)} [${c.ci95[0].toFixed(2)}, ${c.ci95[1].toFixed(2)}]`;
}
function fmtMean(m: Mean | undefined): string {
  if (!m || m.mean == null) return tx('无');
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
    label: tx(METRIC_LABEL[m]!),
    rag: (ARMS_FOR[m] ?? []).includes('rag') && present('rag', m) ? fmtMean(s.arms.rag[m]) : tx('无'),
    norag: (ARMS_FOR[m] ?? []).includes('norag') && present('norag', m) ? fmtMean(s.arms.norag[m]) : tx('无'),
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
    error.value = tx('财报 RAG 报告加载失败：{0}', (e as Error).message);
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
        <p class="muted small">
          {{ tx('检索层确定性可复现；回答层由 RAGAS 打分（裁判模型与生成模型不同），与无证据的对照组比较。样本量小，请看置信区间。') }}
        </p>
      </div>
      <button type="button" class="btn slim" @click="load">{{ tx('刷新') }}</button>
    </header>

    <p v-if="error" class="fault" role="alert">{{ error }}</p>
    <p v-else-if="!loaded" class="flex mute"><i class="dot run" />{{ tx('正在读取') }}</p>
    <p v-else-if="loaded && !retrieval && !answer" class="muted small">
      {{ tx('暂无财报 RAG 报告。运行') }} <code>uv run python -m Eval.rag_eval run</code> {{ tx('与') }}
      <code>uv run python -m Eval.rag_answer_eval run</code> {{ tx('生成。') }}
    </p>

    <div v-else class="rag-grid">
      <!-- 回答层 -->
      <article v-if="answer">
        <h3>{{ tx('回答层（RAGAS）') }}</h3>
        <p class="muted small">
          {{ tx('生成') }} <code>{{ answer.summary.gen_model }}</code> {{ tx('· 裁判') }} <code>{{ answer.summary.judge_model }}</code> {{ tx('·{0} 题（人工复核 {1} 次）· 打分 {2} 次 ·ragas {3} · 报告', answer.summary.n_questions, answer.review_rounds ?? 0, answer.judge_runs, answer.versions.ragas) }} <code>{{ answerId }}</code>
        </p>

        <div class="scroll-x"><table class="grid-table">
          <thead>
            <tr><th>{{ tx('指标') }}</th><th>{{ tx('有证据') }}</th><th>{{ tx('无证据') }}</th><th :title="tx('打分失败或无法计算')">{{ tx('没打出分的比例') }}</th></tr>
          </thead>
          <tbody>
            <tr v-for="row in metricRows" :key="row.key">
              <td>{{ row.label }}</td>
              <td>{{ row.rag }}</td>
              <td>{{ row.norag }}</td>
              <td :class="{ strong: row.nan > 0 }">{{ fmtRate(row.nan) }}</td>
            </tr>
          </tbody>
        </table></div>

        <ul class="facts">
          <li>
            <b>{{ tx('引用有效率') }}</b> {{ fmtMean(answer.summary.citation_valid_rate) }}
            <span class="muted">{{ tx('（无引用的回答 {0}，无效编号 {1} 个）', fmtRate(answer.summary.citation_no_citation_rate), answer.summary.citation_invalid_total) }}</span>
          </li>
          <li v-if="answer?.summary.answer_relevancy_non_refusal">
            <b>{{ tx('回答相关性（非拒答子集）') }}</b>
            {{ tx('{0}vs 无证据 {1}', fmtMean(answer.summary.answer_relevancy_non_refusal.rag), fmtMean(answer.summary.answer_relevancy_non_refusal.norag)) }}
            <span class="muted">
              {{ tx('（剔除拒答式回答 {0}/{1} 题；拒答由检索层指标衡量，上表全量均值被 noncommittal 判零拉低）', answer.summary.answer_relevancy_non_refusal.excluded_rag, answer.summary.answer_relevancy_non_refusal.excluded_norag) }}
            </span>
          </li>
          <li v-if="answer?.summary.answer_relevancy_non_refusal?.faithfulness_rag">
            <b>{{ tx('忠实度（非拒答子集）') }}</b>
            {{ fmtMean(answer.summary.answer_relevancy_non_refusal.faithfulness_rag) }}
            <span class="muted">
              {{ tx('（剔除拒答式回答 {0} 题；拒答句无事实主张，被指标判 0 属伪影）', answer.summary.answer_relevancy_non_refusal.excluded_faithfulness_rag) }}
            </span>
          </li>
          <li v-if="maxVariance != null">
            <b>{{ tx('裁判波动') }}</b> {{ tx('同一批回答两次打分，指标均值的最大平均绝对差 {0}', maxVariance.toFixed(3)) }}
          </li>
        </ul>
        <p class="muted small">
          {{ tx('引用有效只能证明编号真实存在；忠实度才检查句子内容是否被原文支持。两者差距就是引用校验的盲区。') }}
        </p>
      </article>

      <!-- 检索层 -->
      <article v-if="retrieval">
        <h3>{{ tx('检索层（确定性）') }}</h3>
        <p class="muted small">
          {{ tx('{0} 道可回答题 + {1} 道超范围题 · 命中按标注区间重叠或原句包含判定· 报告', retrieval.golden.n_in_scope, retrieval.golden.n_out_of_scope) }} <code>{{ retrievalId }}</code>
        </p>

        <div class="scroll-x"><table class="grid-table">
          <thead>
            <tr><th>{{ tx('配置') }}</th><th>hit@1</th><th>hit@{{ retrievalK }} [95% CI]</th><th>MRR</th><th>{{ tx('中文 hit@{0}', retrievalK) }}</th><th>{{ tx('英文 hit@{0}', retrievalK) }}</th></tr>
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
        </table></div>

        <ul class="facts">
          <li>
            <b>{{ tx('未收录股票') }}</b> {{ tx('确定性拒答 {0}/{1}', retrieval.refusal.deterministic_unknown_ticker.k, retrieval.refusal.deterministic_unknown_ticker.n) }}
          </li>
          <li>
            <b>{{ tx('相似度阈值') }}</b> {{ tx('AUROC {0}；默认阈值{1} 时可回答题保留{2}，不可回答题拒答{3}', retrieval.refusal.auroc?.toFixed(2) ?? tx('无'), retrieval.refusal.at_default_threshold.threshold, fmtRate(retrieval.refusal.at_default_threshold.answerable_kept.rate), fmtRate(retrieval.refusal.at_default_threshold.unanswerable_refused.rate)) }}
          </li>
        </ul>
      </article>
    </div>
  </section>
</template>

<style scoped>
.rag-eval { margin-top: 14px; }
.rag-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 20px; margin-bottom: 26px; }
.rag-head p { max-width: 760px; }
.rag-grid { display: flex; flex-direction: column; gap: 44px; }
h3 { margin-bottom: 4px; }
.scroll-x { margin: 12px 0; }
.facts { list-style: none; }
.facts li { padding: 5px 0; }
.facts b { font-weight: 600; }
.strong { font-weight: 600; }
article > p:last-child { margin-top: 8px; }
code { font: 12px ui-monospace, Menlo, monospace; overflow-wrap: anywhere; }
</style>
