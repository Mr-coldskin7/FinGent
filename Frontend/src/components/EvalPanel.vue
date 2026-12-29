<script setup lang="ts">
import { API_BASE, apiFetch } from '../utils/api';
import { friendlyError } from '../utils/errors';
/**
 * 评测中心：只读展示 Eval/runs/ 的可靠性报告、单次运行时间线、报告原文与结构化日志。
 * 数据来自 /api/v1/eval/runs*。
 */
import { ref, computed, onMounted } from 'vue';
import type {
  EvalRunSummary,
  EvalReport,
  EvalTraceRun,
  EvalCaseSummary,
  EvalTraceEvent,
  EvalLogEntry,
  EvalLogLevel,
  EvalLogResponse,
} from '../types';
import MarkdownRender from './MarkdownRender.vue';
import RagEvalCard from './RagEvalCard.vue';
import { agentLabel } from '../utils/agents';
import { voteLabel } from '../utils/chat';

const tab = ref<'runs' | 'rag'>('runs');
const runs = ref<EvalRunSummary[]>([]);
const loadingRuns = ref(false);
const selectedRunId = ref<string | null>(null);
const report = ref<EvalReport | null>(null);
const traces = ref<EvalTraceRun[]>([]);
const selectedTraceId = ref<string | null>(null);
const loadingDetail = ref(false);
const error = ref('');
const reportMd = ref('');
const reportAvailable = ref(true);
const reportOpen = ref(false);
const logRows = ref<EvalLogEntry[]>([]);
const logAvailable = ref(true);
const logSkipped = ref(0);
const logLevel = ref<'ALL' | EvalLogLevel>('ALL');
const expandedLog = ref<number | null>(null);

onMounted(loadRuns);

async function loadRuns() {
  loadingRuns.value = true;
  error.value = '';
  try {
    const res = await apiFetch(`${API_BASE}/api/v1/eval/runs`);
    const data = await res.json();
    runs.value = data.runs || [];
    const first = runs.value[0];
    if (first) await selectRun(first.run_id);
  } catch (e: any) {
    error.value = `加载评测列表失败：${friendlyError(e)}`;
  } finally {
    loadingRuns.value = false;
  }
}

async function selectRun(runId: string) {
  selectedRunId.value = runId;
  selectedTraceId.value = null;
  loadingDetail.value = true;
  error.value = '';
  reportOpen.value = false;
  expandedLog.value = null;
  try {
    const [r1, r2, r3, r4] = await Promise.all([
      apiFetch(`${API_BASE}/api/v1/eval/runs/${runId}`).then((r) => r.json()),
      apiFetch(`${API_BASE}/api/v1/eval/runs/${runId}/trace`).then((r) => r.json()),
      apiFetch(`${API_BASE}/api/v1/eval/runs/${runId}/report-md`).then((r) => r.json()),
      apiFetch(`${API_BASE}/api/v1/eval/runs/${runId}/log`).then((r) => r.json() as Promise<EvalLogResponse>),
    ]);
    report.value = r1.report || null;
    traces.value = r2.runs || [];
    selectedTraceId.value = traces.value[0]?.run_id ?? null;
    reportMd.value = r3.markdown || '';
    reportAvailable.value = r3.available !== false;
    logRows.value = r4.rows || [];
    logAvailable.value = r4.available !== false;
    logSkipped.value = r4.skipped_lines || 0;
  } catch (e: any) {
    error.value = `加载评测详情失败：${friendlyError(e)}`;
  } finally {
    loadingDetail.value = false;
  }
}


const selectedTrace = computed(
  () => traces.value.find((t) => t.run_id === selectedTraceId.value) || null
);

const runsByCase = computed(() => {
  const map: Record<string, EvalTraceRun[]> = {};
  for (const t of traces.value) {
    const arr = map[t.case_id];
    if (arr) arr.push(t);
    else map[t.case_id] = [t];
  }
  return map;
});

function pct(v: number | null | undefined) {
  return v == null ? '无' : `${Math.round(v * 100)}%`;
}
function secs(v: number | null | undefined) {
  return v == null ? '无' : `${v.toFixed(1)}s`;
}
function ciText(c: EvalCaseSummary, kind: 'pipeline' | 'strict') {
  const arr = kind === 'pipeline' ? c.pipeline_ci95 : c.strict_ci95;
  if (!arr) return '';
  return `${Math.round(arr[0] * 100)}–${Math.round(arr[1] * 100)}%`;
}
function fmtCount(v: Record<string, number> | undefined) {
  const e = Object.entries(v || {});
  return e.length ? e.map(([k, n]) => `${voteLabel(k)} ${n} 次`).join('，') : '无';
}
function runIdx(t: EvalTraceRun) {
  return t.run_idx ?? '?';
}

const filteredLog = computed(() =>
  logLevel.value === 'ALL' ? logRows.value : logRows.value.filter((r) => r.level === logLevel.value)
);
const logCounts = computed(() => {
  const c: Record<string, number> = { INFO: 0, WARN: 0, ERROR: 0 };
  for (const r of logRows.value) c[r.level] = (c[r.level] || 0) + 1;
  return c;
});
function agentBrief(agents: EvalLogEntry['agents']) {
  if (!agents) return '无';
  return Object.entries(agents)
    .map(
      ([n, a]) =>
        `${agentLabel(n)}：${voteLabel(a.vote ?? '') || '未知'}${a.error ? '（异常兜底）' : ''}${a.parse_fallback ? '（解析兜底）' : ''}`
    )
    .join('；');
}

// 时间线：agent 用 start/end 区间，其它阶段用时间点
const timeline = computed(() => {
  const run = selectedTrace.value;
  if (!run) return { total: 1, spans: [] as any[], points: [] as EvalTraceEvent[] };
  const evs = run.events || [];
  const total = Math.max(run.latency_s ?? 0, ...evs.map((e) => e.t), 0.1);
  const doneByAgent = new Map<string, { t: number; vote?: string }>();
  for (const e of evs) {
    if (e.stage === 'agent_done' && e.agent) doneByAgent.set(e.agent, { t: e.t, vote: e.vote });
  }
  const seen = new Set<string>();
  const spans: any[] = [];
  const points: EvalTraceEvent[] = [];
  for (const e of evs) {
    if (e.stage === 'agent_start' && e.agent && !seen.has(e.agent)) {
      seen.add(e.agent);
      const done = doneByAgent.get(e.agent);
      spans.push({ label: e.agent, start: e.t, end: done?.t ?? e.t, vote: done?.vote });
    } else if (['preprocess', 'route', 'chat', 'clarify', 'voting'].includes(e.stage)) {
      points.push(e);
    }
  }
  return { total, spans, points };
});

function barStyle(start: number, end: number) {
  const total = timeline.value.total || 1;
  return { left: `${Math.min(100, (start / total) * 100)}%`, width: `${Math.max(0.8, ((end - start) / total) * 100)}%` };
}
function markerStyle(t: number) {
  const total = timeline.value.total || 1;
  return { left: `${Math.min(100, (t / total) * 100)}%` };
}
const STAGE_LABEL: Record<string, string> = {
  preprocess: '意图解析',
  route: '路由决策',
  chat: '闲聊回复',
  clarify: '澄清',
  voting: '投票汇总',
  agent_start: 'Agent 启动',
  agent_done: 'Agent 完成',
};
function stageLabel(e: EvalTraceEvent) {
  let s = STAGE_LABEL[e.stage] || e.stage;
  if (e.agent) s += `，${agentLabel(e.agent)}`;
  if (e.reason) s += `：${e.reason}`;
  return s;
}
function verdict(strict: boolean | null, pipeline: boolean | null) {
  if (strict) return { text: '跑得对', dot: 'on' };
  if (pipeline) return { text: '能跑通，但结果不合要求', dot: '' };
  return { text: '失败', dot: 'off' };
}
</script>

<template>
  <div class="view">
    <div class="pad">
      <div class="tabs" role="tablist" aria-label="评测类型">
        <button type="button" role="tab" :aria-selected="tab === 'runs'" @click="tab = 'runs'"><i class="dot" />多次运行是否稳定</button>
        <button type="button" role="tab" :aria-selected="tab === 'rag'" @click="tab = 'rag'"><i class="dot" />财报检索与引用</button>
      </div>

      <RagEvalCard v-if="tab === 'rag'" />

      <template v-else>
        <p class="mute intro">同一个问题重复跑几次，看结果稳不稳。“能跑通”是没有报错并给出结果；“跑得对”还要求选对角色、没有角色掉线、投票有效。这里不衡量投资判断准不准。</p>
        <p v-if="error" class="fault" role="alert">{{ error }}</p>

        <div class="flex">
          <select v-if="runs.length" class="field" aria-label="评测批次" :value="selectedRunId" @change="selectRun(($event.target as HTMLSelectElement).value)">
            <option v-for="r in runs" :key="r.run_id" :value="r.run_id">{{ r.run_id }}，{{ r.case_count }} 个问题，共 {{ r.total_runs }} 次</option>
          </select>
          <button type="button" class="btn slim" :disabled="loadingRuns" @click="loadRuns">{{ loadingRuns ? '更新中' : '刷新' }}</button>
          <span v-if="report" class="small mute push">{{ report.generated_at.slice(0, 16).replace('T', ' ') }} 生成</span>
        </div>

        <p v-if="!loadingRuns && !runs.length && !error" class="mute gap">还没有评测数据。运行 <code>uv run python -m Eval.reliability --k 5</code> 会生成一批。</p>
        <p v-else-if="loadingDetail" class="flex mute gap"><i class="dot run" />正在读取</p>

        <template v-else-if="report">
          <section>
            <h3>每个问题的结果</h3>
            <div class="scroll-x"><table class="grid-table">
              <thead><tr><th>问题</th><th>能跑通</th><th>跑得对</th><th class="r">一般耗时</th><th class="r">最慢</th><th class="r">有角色掉线</th></tr></thead>
              <tbody>
                <tr v-for="c in report.cases" :key="c.case_id">
                  <td>{{ c.case_id }}<span v-if="Object.keys(c.final_votes || {}).length" class="small mute sub">投票 {{ fmtCount(c.final_votes) }}</span></td>
                  <td v-for="kind in (['pipeline', 'strict'] as const)" :key="kind">
                    <span class="tally" aria-hidden="true"><i v-for="n in c.runs" :key="n" class="dot" :class="n <= c[`${kind}_ok`] ? 'on' : 'off'" /></span>
                    <span class="small mute sub">{{ c[`${kind}_ok`] }}/{{ c.runs }}，95% 区间 {{ ciText(c, kind) }}</span>
                  </td>
                  <td class="r num">{{ secs(c.latency_p50_s) }}</td><td class="r num">{{ secs(c.latency_p95_s) }}</td><td class="r num">{{ pct(c.degraded_run_rate) }}</td>
                </tr>
              </tbody>
            </table></div>
          </section>

          <section>
            <h3>单次运行的时间线</h3>
            <div v-for="(group, cid) in runsByCase" :key="cid" class="flex picks">
              <span class="small mute label">{{ cid }}</span>
              <button v-for="t in group" :key="t.run_id" type="button" class="btn slim" :class="{ chosen: t.run_id === selectedTraceId }" @click="selectedTraceId = t.run_id">
                <i class="dot" :class="verdict(t.strict_ok, t.pipeline_ok).dot" />第 {{ runIdx(t) }} 次
              </button>
            </div>

            <template v-if="selectedTrace">
              <p class="query">{{ selectedTrace.query }}</p>
              <p class="small mute">{{ verdict(selectedTrace.strict_ok, selectedTrace.pipeline_ok).text }}，路由 {{ selectedTrace.route }}，用时 {{ secs(selectedTrace.latency_s) }}<template v-if="selectedTrace.final_vote">，投票 {{ voteLabel(selectedTrace.final_vote) }}</template></p>
              <div class="timeline">
                <div v-for="(s, i) in timeline.spans" :key="'s' + i" class="row">
                  <span>{{ agentLabel(s.label) }}<span v-if="s.vote" class="mute">，{{ voteLabel(s.vote) }}</span></span>
                  <span class="track"><i class="span" :style="barStyle(s.start, s.end)" /></span>
                  <span class="r">{{ s.start.toFixed(1) }} 到 {{ s.end.toFixed(1) }}s</span>
                </div>
                <div v-for="(p, i) in timeline.points" :key="'p' + i" class="row">
                  <span class="mute">{{ stageLabel(p) }}</span>
                  <span class="track"><i class="at" :style="markerStyle(p.t)" /></span>
                  <span class="r">{{ p.t.toFixed(1) }}s</span>
                </div>
              </div>
              <ul v-if="selectedTrace.reasons.length" class="small"><li v-for="(r, i) in selectedTrace.reasons" :key="i">{{ r }}</li></ul>
            </template>
          </section>

          <section>
            <details class="fold" @toggle="reportOpen = ($event.target as HTMLDetailsElement).open">
              <summary>报告原文</summary>
              <div v-if="reportOpen" class="raw"><MarkdownRender v-if="reportMd" :content="reportMd" /><p v-else class="mute">这一批没有报告原文。</p></div>
            </details>
            <details class="fold">
              <summary>运行日志，{{ logRows.length }} 条</summary>
              <p v-if="!logAvailable" class="small mute">这一批没有保存日志。</p>
              <template v-else>
                <div class="tabs small">
                  <button v-for="l in (['ALL', 'INFO', 'WARN', 'ERROR'] as const)" :key="l" type="button" role="tab" :aria-selected="logLevel === l" @click="logLevel = l; expandedLog = null"><i class="dot" />{{ l === 'ALL' ? `全部 ${logRows.length}` : `${l} ${logCounts[l]}` }}</button>
                </div>
                <p v-if="logSkipped" class="small mute">有 {{ logSkipped }} 行损坏，已跳过。</p>
                <p v-if="!filteredLog.length" class="small mute">没有符合条件的日志。</p>
                <div v-else class="scroll-x raw"><table class="grid-table small">
                  <thead><tr><th>时间</th><th>级别</th><th>事件</th><th>问题</th><th>次数</th><th>路由</th><th>投票</th><th class="r">耗时</th></tr></thead>
                  <tbody>
                    <template v-for="(r, i) in filteredLog" :key="i">
                      <tr class="entry" @click="expandedLog = expandedLog === i ? null : i">
                        <td><button type="button" class="quiet" :aria-expanded="expandedLog === i">{{ r.ts.slice(11, 19) }}</button></td><td>{{ r.level }}</td><td>{{ r.event }}</td><td>{{ r.case_id ?? '' }}</td><td>{{ r.run_idx ?? '' }}</td><td>{{ r.route ?? '' }}</td><td>{{ voteLabel(r.final_vote ?? '') }}</td><td class="r">{{ r.latency_s !== undefined ? secs(r.latency_s) : '' }}</td>
                      </tr>
                      <tr v-if="expandedLog === i"><td colspan="8"><p v-if="r.agents">{{ agentBrief(r.agents) }}</p><p v-if="r.reasons?.length">原因：{{ r.reasons.join('；') }}</p><pre>{{ JSON.stringify(r, null, 2) }}</pre></td></tr>
                    </template>
                  </tbody>
                </table></div>
              </template>
            </details>
          </section>
        </template>
      </template>
    </div>
  </div>
</template>

<style scoped>
.intro { margin: 14px 0 22px; max-width: 760px; }
.gap { margin-top: 20px; }
select { max-width: 100%; }
section { margin-top: 40px; }
h3 { margin-bottom: 12px; }
code { font: 13px ui-monospace, Menlo, monospace; overflow-wrap: anywhere; }
.sub { display: block; white-space: nowrap; }
.tally { display: flex; flex-wrap: wrap; gap: 5px; max-width: 170px; }
.picks { margin-bottom: 8px; }
.picks .label { width: 130px; overflow-wrap: anywhere; }
.picks .btn { gap: 8px; }
.chosen { border-color: var(--fg); }
.query { margin-top: 20px; }
.timeline { margin-top: 14px; font-size: 13px; }
.row { display: grid; grid-template-columns: 190px minmax(0, 1fr) 96px; align-items: center; gap: 14px; min-height: 30px; }
.row .r { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
.track { position: relative; height: 9px; background: radial-gradient(circle, var(--line) 0 1.2px, transparent 1.6px) 0 50% / 9px 9px repeat-x; }
.span { position: absolute; inset-block: 0; background: radial-gradient(circle, var(--fg) 0 3.4px, transparent 4px) 0 50% / 9px 9px repeat-x; min-width: 9px; }
.at { position: absolute; top: 0; width: 9px; height: 9px; margin-left: -4px; border-radius: 50%; border: 1.5px solid var(--fg); background: var(--bg); }
ul { margin-top: 12px; padding-left: 18px; }
.raw { max-height: 520px; overflow: auto; padding-top: 12px; }
.entry { cursor: pointer; }
.entry:hover { background: var(--soft); }
pre { margin-top: 6px; font: 12px/1.6 ui-monospace, Menlo, monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
@media (max-width: 720px) { .row { grid-template-columns: 110px minmax(0, 1fr) 84px; gap: 8px; } }
</style>
