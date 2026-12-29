<script setup lang="ts">
/** 现场会诊：检查组合持仓的真实行情，选一只股票或粘贴消息，实时看到每个角色在做什么。 */
import { computed, nextTick, onMounted, onUnmounted, reactive, ref } from 'vue';
import { agentLabel } from '../../utils/agents';
import { friendlyError } from '../../utils/errors';
import {
  LEVELS, TRIGGERS, VOTES, applyMessage, brief, streamConsultation,
  type Alert, type Holding, type LiveRun,
} from '../../utils/risk';
import { call, loadWorkflows, workflows } from '../../utils/studio';
import AgentAvatar from '../studio/AgentAvatar.vue';
import AlertReport from './AlertReport.vue';

interface Scan { scanned_at: string; portfolios: string[]; holdings: Holding[]; failed: string[] }

const scan = ref<Scan | null>(null);
const scanning = ref(false);
const scanError = ref('');
const past = ref<Alert[]>([]);
const text = ref('');
const flowId = ref('');
const run = ref<LiveRun | null>(null);
const running = ref(false);
const shown = ref<Alert | null>(null);
const error = ref('');
const seconds = ref(0);
const logBox = ref<HTMLElement>();
let abort: AbortController | undefined;
let timer: ReturnType<typeof setInterval> | undefined;

const pct = (v: number) => `${v > 0 ? '+' : ''}${(v * 100).toFixed(1)}%`;
const clock = (ms: number) => `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}`;
const abnormal = computed(() => scan.value?.holdings.filter((h) => h.triggers.length).length ?? 0);

async function loadScan(refresh = false) {
  scanning.value = true;
  scanError.value = '';
  try {
    scan.value = await call<Scan>(`/risk/scan${refresh ? '?refresh=true' : ''}`);
  } catch (e) {
    scanError.value = friendlyError(e);
  } finally {
    scanning.value = false;
  }
}
async function loadHistory() {
  past.value = (await call<{ alerts: Alert[] }>('/alerts?limit=30')).alerts;
}
const fetchAlert = async (id: string) =>
  (await call<{ alert: Alert }>(`/alerts/${encodeURIComponent(id)}`)).alert;

async function start(event: Record<string, unknown> | string, title: string) {
  if (running.value) return;
  const flow = workflows.value.find((w) => w.id === flowId.value);
  const live: LiveRun = reactive({ title, startedAt: Date.now(), stage: '识别事件', seats: [], log: [] });
  run.value = live;
  shown.value = null;
  error.value = '';
  running.value = true;
  seconds.value = 0;
  timer = setInterval(() => (seconds.value = Math.floor((Date.now() - live.startedAt) / 1000)), 500);
  abort = new AbortController();
  try {
    let alertId = '';
    await streamConsultation(
      {
        event,
        ...(flow ? { workflow: { nodes: flow.nodes.map((n) => n.agent), edges: flow.edges } } : {}),
      },
      (m) => {
        if (m.type === 'result') alertId = m.alert_id;
        else if (m.type === 'error') error.value = m.error;
        else applyMessage(live, m);
        void nextTick(() => logBox.value?.scrollTo({ top: logBox.value.scrollHeight }));
      },
      abort.signal,
    );
    if (alertId) shown.value = await fetchAlert(alertId);
    else if (!error.value) error.value = '连接中断，没有收到结论';
  } catch (e) {
    error.value = abort.signal.aborted ? '已停止' : friendlyError(e);
  } finally {
    clearInterval(timer);
    running.value = false;
    for (const s of live.seats) if (s.status === 'running') s.status = 'error';
    await loadHistory().catch(() => {});
  }
}

async function open(id: string) {
  if (running.value) return;
  error.value = '';
  try {
    shown.value = await fetchAlert(id);
    run.value = null;
  } catch (e) {
    error.value = friendlyError(e);
  }
}
function reviewed(a: Alert) {
  shown.value = a;
  void loadHistory().catch(() => {});
}

onMounted(() => {
  void loadScan();
  void loadHistory().catch((e) => (error.value = friendlyError(e)));
  void loadWorkflows().catch(() => {});
});
onUnmounted(() => {
  abort?.abort();
  clearInterval(timer);
});
</script>

<template>
  <div class="desk">
    <aside>
      <section>
        <div class="line">
          <h3>组合持仓</h3>
          <button type="button" class="ghost" :disabled="scanning" @click="loadScan(true)">重新扫描</button>
        </div>
        <p v-if="scanning" class="dim" role="status">正在检查最新行情…</p>
        <p v-else-if="scanError" class="bad">{{ scanError }}</p>
        <p v-else-if="scan" class="dim">
          {{ scan.scanned_at.slice(11, 16) }} 检查 {{ scan.holdings.length }} 只，{{ abnormal ? `${abnormal} 只异动` : '没有异动' }}{{ scan.failed.length ? `，${scan.failed.length} 只取数失败` : '' }}
        </p>
        <button
          v-for="a in scan?.holdings ?? []" :key="a.symbol" type="button" class="row" :disabled="running"
          :title="`对${a.name}发起会诊`" @click="start(a.event, String(a.event.title))"
        >
          <span class="grow"><b>{{ a.name }}</b><small>{{ a.as_of.slice(5) }}<template v-if="a.triggers.length"> · <span class="hot">{{ a.triggers.map((t) => TRIGGERS[t] ?? t).join('、') }}</span></template></small></span>
          <span class="num"><b :class="a.return_1d < 0 ? 'down' : 'up'">{{ pct(a.return_1d) }}</b>
            <small v-if="a.sigma !== null" :class="{ hot: Math.abs(a.sigma) >= 2 }">{{ Math.abs(a.sigma).toFixed(1) }} 倍波动</small></span>
        </button>
      </section>
      <section>
        <h3>预警记录</h3>
        <p v-if="!past.length" class="dim">还没有记录</p>
        <button v-for="h in past" :key="h.alert_id" type="button" class="row" :class="{ on: shown?.alert_id === h.alert_id }" :disabled="running" @click="open(h.alert_id)">
          <span class="grow"><b>{{ h.title }}</b><small>{{ h.created_at.slice(5, 16).replace('T', ' ') }} · {{ { pending: '待确认', confirmed: '已确认', ignored: '已忽略' }[h.status] }}</small></span>
          <span class="level" :class="h.risk_level">{{ LEVELS[h.risk_level] }}</span>
        </button>
      </section>
    </aside>

    <main>
      <form class="ask" @submit.prevent="start(text.trim(), text.trim().slice(0, 40))">
        <input v-model="text" maxlength="2000" placeholder="粘贴一条新闻或公告，例如：台积电下调明年资本开支" aria-label="事件内容" />
        <select v-model="flowId" aria-label="会诊阵容" :disabled="running">
          <option value="">默认阵容</option>
          <option v-for="w in workflows" :key="w.id" :value="w.id">{{ w.name }}</option>
        </select>
        <button v-if="!running" type="submit" class="primary" :disabled="!text.trim()">开始会诊</button>
        <button v-else type="button" class="ghost" @click="abort?.abort()">停止</button>
      </form>
      <p v-if="error" class="bad" role="alert">{{ error }}</p>

      <div v-if="!run && !shown" class="empty">
        <p>从左边选一只股票，或粘贴一条消息，Agent 会现场取数、讨论并给出风险等级。</p>
        <p v-if="scan" class="dim">对照的样例组合：{{ scan.portfolios.join('、') }}</p>
      </div>

      <section v-if="run" class="live">
        <div class="line"><h2>{{ run.title }}</h2><span class="dim" role="status">{{ running ? run.stage : shown ? '已完成' : '未完成' }} · {{ clock(seconds * 1000) }}</span></div>
        <div class="seats">
          <div v-for="s in run.seats" :key="s.name" class="seat">
            <AgentAvatar :name="s.name" :size="52" :mood="s.status === 'running' ? 'busy' : s.status === 'done' ? 'happy' : 'sad'" />
            <span><b>{{ agentLabel(s.name) }}</b>
              <small>{{ s.status === 'running' ? s.doing : s.status === 'done' ? VOTES[s.vote ?? ''] ?? '已完成' : '未完成' }}</small></span>
          </div>
        </div>
        <ol ref="logBox" class="log" aria-label="会诊过程">
          <li v-for="(l, i) in run.log" :key="i">
            <time>{{ clock(l.t_ms) }}</time>
            <details><summary><b>{{ l.agent_label }}</b> {{ brief(l).title }}<span :class="brief(l).failed ? 'bad' : 'dim'">{{ brief(l).text }}</span></summary><p>{{ l.detail || '没有更多内容' }}</p></details>
          </li>
          <li v-if="running && !run.log.length" class="dim">等待第一条数据…</li>
        </ol>
      </section>

      <AlertReport v-if="shown" :key="shown.alert_id + shown.status" :alert="shown" :with-steps="!run" @reviewed="reviewed" />
    </main>
  </div>
</template>

<style scoped>
.desk { flex: 1; min-height: 0; display: flex; color: #e4e4e7; font-size: 0.87rem; }
aside { width: 290px; flex-shrink: 0; overflow: auto; padding: 1rem; border-right: 1px solid rgba(255, 255, 255, 0.08); display: flex; flex-direction: column; gap: 1.6rem; }
main { flex: 1; min-width: 0; overflow: auto; padding: 1.1rem 1.5rem 2rem; display: flex; flex-direction: column; gap: 1.1rem; }
h2 { font-size: 1.15rem; } h3 { font-size: 0.92rem; }
.line { display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; }
.dim, small { color: rgba(255, 255, 255, 0.5); }
small { display: block; font-size: 0.75rem; font-weight: 400; margin-top: 0.15rem; }
.bad { color: #f87171; }
.row { width: 100%; display: flex; align-items: center; gap: 0.6rem; padding: 0.55rem 0.4rem; border: 0; border-bottom: 1px solid rgba(255, 255, 255, 0.07); background: none; color: inherit; font: inherit; text-align: left; cursor: pointer; }
.row:hover:not(:disabled), .row.on { background: rgba(255, 255, 255, 0.05); }
.grow { flex: 1; min-width: 0; } .num { text-align: right; font-variant-numeric: tabular-nums; }
.up { color: #34d399; } .down { color: #f87171; } .hot { color: #fbbf24; }
.level { font-size: 0.75rem; white-space: nowrap; }
.HIGH { color: #f87171; } .MEDIUM { color: #fbbf24; } .LOW { color: #34d399; }
.ask { display: flex; gap: 0.6rem; }
.ask input { flex: 1; min-width: 0; }
.ask input, select { padding: 0.6rem 0.8rem; border: 1px solid rgba(255, 255, 255, 0.15); border-radius: 8px; background: #1b1b1f; color: inherit; font: inherit; }
.primary, .ghost { padding: 0.5rem 0.95rem; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.18); background: none; color: inherit; font: inherit; cursor: pointer; white-space: nowrap; }
.line .ghost { padding: 0.25rem 0.6rem; font-size: 0.78rem; }
.primary { background: #fbbf24; border-color: #fbbf24; color: #1a1405; }
button:disabled { opacity: 0.45; cursor: not-allowed; }
button:focus-visible, summary:focus-visible { outline: 2px solid #fbbf24; }
.empty { margin: auto; text-align: center; line-height: 2; }
.live { display: flex; flex-direction: column; gap: 1rem; }
.seats { display: flex; flex-wrap: wrap; gap: 0.75rem 1.75rem; }
.seat { display: flex; align-items: center; gap: 0.65rem; min-width: 150px; }
.log { max-height: 320px; overflow: auto; list-style: none; padding: 0.4rem 0.9rem; border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 10px; background: #151517; }
.log li { display: flex; gap: 0.8rem; padding: 0.4rem 0; }
.log time { color: rgba(255, 255, 255, 0.4); font-variant-numeric: tabular-nums; }
.log details { flex: 1; min-width: 0; }
.log summary { cursor: pointer; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.log summary span { margin-left: 0.6rem; }
.log details p { padding: 0.4rem 0; line-height: 1.6; color: rgba(255, 255, 255, 0.75); overflow-wrap: anywhere; }
</style>
