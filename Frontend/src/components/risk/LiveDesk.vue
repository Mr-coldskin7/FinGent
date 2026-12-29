<script setup lang="ts">
/** 现场会诊：检查组合持仓的真实行情，选一只股票或粘贴消息，实时看到每个角色在做什么。 */
import { computed, nextTick, onMounted, onUnmounted, reactive, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import {
  STAGE_ORDER, TRIGGERS, VOTES, applyMessage, brief, streamConsultation,
  type Alert, type Holding, type LiveRun,
} from '../../utils/risk';
import { call, loadWorkflows, workflows } from '../../utils/studio';
import RiskDots from '../dots/RiskDots.vue';
import VoteGrid, { type VoteRow } from '../dots/VoteGrid.vue';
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

const pct = (v: number) => `${v < 0 ? '−' : '+'}${Math.abs(v * 100).toFixed(1)}%`;
const clock = (ms: number) => `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}`;
const IDEAS = ['美国 CPI 高于预期，科技股盘前走弱', '台积电下调明年资本开支', '英伟达最大客户宣布自研芯片'];
const STATUS = { pending: '待确认', confirmed: '已确认', ignored: '已忽略' };
/** 阶段只往前走：正反辩论等环节可能被跳过，回退的事件不影响进度条 */
const stageAt = computed(() => Math.max(0, STAGE_ORDER.indexOf(run.value?.stage ?? '')));
const seats = computed<VoteRow[]>(() =>
  (run.value?.seats ?? []).map((s) => ({
    name: s.name, vote: s.vote, status: s.status,
    note: s.status === 'running' ? s.doing : s.status === 'error' ? '未完成，按观望计' : VOTES[s.vote ?? ''] ?? '已完成',
  })),
);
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
function close() {
  shown.value = null;
  run.value = null;
  error.value = '';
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
  <div class="live">
    <aside>
      <section>
        <div class="title"><h3>组合持仓</h3><button type="button" class="quiet small" :disabled="scanning" @click="loadScan(true)">重新扫描</button></div>
        <p v-if="scanning" class="small mute hint" role="status"><i class="dot run" />正在检查最新行情</p>
        <p v-else-if="scanError" class="fault small">{{ scanError }}</p>
        <p v-else-if="scan" class="small mute hint">{{ scan.scanned_at.slice(11, 16) }} 检查 {{ scan.holdings.length }} 只，{{ abnormal ? `${abnormal} 只异动` : '没有异动' }}{{ scan.failed.length ? `，${scan.failed.length} 只取数失败` : '' }}</p>
        <button
          v-for="a in scan?.holdings ?? []" :key="a.symbol" type="button" class="item" :disabled="running"
          :title="`对${a.name}发起会诊`" @click="start(a.event, String(a.event.title))"
        >
          <i class="dot" :class="a.triggers.length ? 'on' : 'off'" />
          <span class="grow"><b>{{ a.name }}</b><span class="small mute">{{ a.triggers.length ? a.triggers.map((t) => TRIGGERS[t] ?? t).join('、') : '正常' }}</span></span>
          <span class="right"><span class="num">{{ pct(a.return_1d) }}</span><span v-if="a.sigma !== null" class="small mute">{{ Math.abs(a.sigma).toFixed(1) }} 倍波动</span></span>
        </button>
      </section>
      <section>
        <div class="title"><h3>预警记录</h3></div>
        <p v-if="!past.length" class="small mute hint">还没有记录</p>
        <button v-for="h in past" :key="h.alert_id" type="button" class="item" :class="{ sel: shown?.alert_id === h.alert_id }" :disabled="running" @click="open(h.alert_id)">
          <span class="grow"><b>{{ h.title }}</b><span class="small mute">{{ h.created_at.slice(5, 16).replace('T', ' ') }}，{{ STATUS[h.status] }}</span></span>
          <RiskDots :level="h.risk_level" />
        </button>
      </section>
    </aside>

    <div class="desk">
      <div v-if="!run && !shown" class="idle">
        <h1>今天有什么风险需要会诊？</h1>
        <form @submit.prevent="start(text.trim(), text.trim().slice(0, 40))">
          <div class="askbar">
            <input v-model="text" maxlength="2000" placeholder="粘贴一条新闻或公告" aria-label="事件内容" />
            <button type="submit" class="btn main" :disabled="!text.trim()">开始会诊</button>
          </div>
          <label v-if="workflows.length" class="small mute lineup">会诊阵容
            <select v-model="flowId" class="field"><option value="">默认</option><option v-for="w in workflows" :key="w.id" :value="w.id">{{ w.name }}</option></select>
          </label>
        </form>
        <p v-if="error" class="fault" role="alert">{{ error }}</p>
        <div>
          <button v-for="t in IDEAS" :key="t" type="button" class="item" @click="text = t"><i class="dot off" />{{ t }}</button>
        </div>
        <p v-if="scan" class="small mute">对照的样例组合：{{ scan.portfolios.join('、') }}。也可以直接点左边的股票。</p>
      </div>

      <div v-else class="sheet">
        <section v-if="run" class="run">
          <h2>{{ run.title }}</h2>
          <div class="flex">
            <span class="mute" role="status">{{ running ? run.stage : shown ? '会诊完成' : '没有完成' }}，用时 {{ clock(seconds * 1000) }}</span>
            <button v-if="running" type="button" class="btn slim push" @click="abort?.abort()">停止</button>
            <button v-else type="button" class="btn slim push" @click="close">新会诊</button>
          </div>
          <p v-if="error" class="fault" role="alert">{{ error }}</p>
          <ul class="flow">
            <li v-for="(s, i) in STAGE_ORDER" :key="s" :class="{ did: shown ? i < STAGE_ORDER.length - 1 : i <= stageAt }">
              <i class="dot" :class="shown ? (i < STAGE_ORDER.length - 1 || shown.status !== 'pending' ? 'on' : '') : i < stageAt ? 'on' : i === stageAt && running ? 'run' : 'off'" />{{ s }}
            </li>
          </ul>
          <VoteGrid v-if="seats.length && !shown" :rows="seats" />
          <details class="fold" :open="running">
            <summary>会诊过程，{{ run.log.length }} 步</summary>
            <ol ref="logBox" class="log" aria-label="会诊过程">
              <li v-for="(l, i) in run.log" :key="i">
                <time class="mute">{{ clock(l.t_ms) }}</time>
                <details><summary>{{ l.agent_label }}，{{ brief(l).title }} <span class="mute">{{ brief(l).text }}</span></summary><p class="mute">{{ l.detail || '没有更多内容' }}</p></details>
              </li>
              <li v-if="running && !run.log.length" class="mute">等待第一条数据</li>
            </ol>
          </details>
        </section>
        <template v-else>
          <button type="button" class="quiet small back" @click="close">返回</button>
          <p v-if="error" class="fault" role="alert">{{ error }}</p>
        </template>
        <AlertReport v-if="shown" :key="shown.alert_id + shown.status" :alert="shown" :with-steps="!run" @reviewed="reviewed" />
      </div>
    </div>
  </div>
</template>

<style scoped>
.live { flex: 1; min-height: 0; display: flex; }
aside { width: 280px; flex: none; border-right: 1px solid var(--line); overflow: auto; padding: 20px 12px; }
aside section + section { margin-top: 28px; }
.title { display: flex; align-items: center; justify-content: space-between; padding: 0 10px 4px; }
.hint { padding: 0 10px 6px; }
.item { display: flex; align-items: center; gap: 12px; width: 100%; padding: 9px 10px; border-radius: 10px; }
.item:hover, .item.sel { background: var(--soft); }
.grow { flex: 1; min-width: 0; }
.item b { display: block; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.item b + span { display: block; }
.right { text-align: right; white-space: nowrap; }
.right .small { display: block; line-height: 1.3; }
.desk { flex: 1; min-width: 0; overflow: auto; }
.idle { min-height: 100%; display: flex; flex-direction: column; justify-content: center; gap: 24px; max-width: 680px; margin: auto; padding: 32px; }
.lineup { display: flex; align-items: center; gap: 10px; margin-top: 12px; padding-left: 14px; }
.lineup select { height: 34px; }
.sheet { max-width: 800px; margin: 0 auto; padding: 30px 32px 60px; }
.run { display: flex; flex-direction: column; gap: 14px; margin-bottom: 40px; }
.back { margin-bottom: 14px; }
.flow { display: flex; margin: 12px 0 10px; }
.flow li { list-style: none; flex: 1; position: relative; font-size: 13px; color: var(--mute); }
.flow li .dot { display: block; margin-bottom: 8px; }
.flow li:not(:last-child)::after { content: ""; position: absolute; left: 17px; right: 8px; top: 3.5px; border-top: 2px dotted var(--off); }
.flow li.did { color: var(--fg); }
.flow li.did::after { border-color: var(--fg); }
.log { list-style: none; max-height: 300px; overflow: auto; margin-top: 8px; font-size: 13px; }
.log li { display: flex; gap: 14px; padding: 5px 0; }
.log time { font-family: var(--serif); font-size: 15px; font-variant-numeric: tabular-nums; }
.log details { flex: 1; min-width: 0; }
.log summary { cursor: pointer; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.log details p { padding: 4px 0 8px; overflow-wrap: anywhere; }
@media (max-width: 1020px) {
  .live { flex-direction: column; overflow: auto; }
  .desk { order: -1; flex: none; overflow: visible; }
  aside { width: auto; flex: none; border: 0; border-top: 1px solid var(--line); overflow: visible; }
  .idle { min-height: 0; width: 100%; }
}
@media (max-width: 720px) {
  .idle, .sheet { padding: 24px 18px 40px; }
  .flow { flex-direction: column; gap: 10px; }
  .flow li { display: flex; align-items: center; gap: 10px; }
  .flow li .dot { margin: 0; }
  .flow li::after { display: none; }
}
</style>
