<script setup lang="ts">
/** 现场会诊：检查组合持仓的真实行情，选一只股票或粘贴消息，实时看到每个角色在做什么。 */
import { tr, tx } from '../../utils/i18n';
import { computed, onMounted, onUnmounted, reactive, ref, watch } from 'vue';
import { holdingsVersion } from '../../utils/holdings';
import { voteLabel } from '../../utils/chat';
import { friendlyError } from '../../utils/errors';
import {
  AML_STAGES, STAGE_ORDER, TRIGGERS, applyMessage, clock, decideAlert, opened, requested, statusText, streamConsultation,
  type Alert, type Decision, type Holding, type LiveRun, type Subject,
} from '../../utils/risk';
import { call, loadWorkflows, workflows } from '../../utils/studio';
import { trend } from '../../utils/theme';
import { agentLabel } from '../../utils/agents';
import RiskDots from '../dots/RiskDots.vue';
import ProcessLog from '../dots/ProcessLog.vue';
import ThoughtBox from '../dots/ThoughtBox.vue';
import VoteGrid, { type VoteRow } from '../dots/VoteGrid.vue';
import AlertReport from './AlertReport.vue';

interface Scan { scanned_at: string; portfolios: string[]; own?: boolean; holdings: Holding[]; failed: string[] }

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
let abort: AbortController | undefined;
let timer: ReturnType<typeof setInterval> | undefined;

const pct = (v: number) => `${v < 0 ? '−' : '+'}${Math.abs(v * 100).toFixed(1)}%`;
const IDEAS = ['美国 CPI 高于预期，科技股盘前走弱', '台积电下调明年资本开支', '英伟达最大客户宣布自研芯片'];
/** 阶段只往前走：正反辩论等环节可能被跳过，回退的事件不影响进度条 */
const stages = computed(() => (run.value?.aml ? AML_STAGES : STAGE_ORDER));
const stageAt = computed(() => Math.max(0, stages.value.indexOf(run.value?.stage ?? '')));
const seats = computed<VoteRow[]>(() =>
  (run.value?.seats ?? []).map((s) => ({
    name: s.name, vote: s.vote, status: s.status,
    note: s.status === 'running' ? s.doing : s.status === 'error' ? tx('未完成，按观望计') : voteLabel(s.vote) || tx('已完成'),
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

async function start(subject: Subject, title: string) {
  if (running.value) return;
  const aml = 'aml' in subject && subject.aml;
  const flow = aml ? undefined : workflows.value.find((w) => w.id === flowId.value);
  const live: LiveRun = reactive({ title, aml, startedAt: Date.now(), stage: STAGE_ORDER[0]!, seats: [], log: [], thoughts: {} });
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
        ...('alert_id' in subject ? { alert_id: subject.alert_id } : { event: subject.event }),
        ...(flow ? { workflow: { nodes: flow.nodes.map((n) => n.agent), edges: flow.edges } } : {}),
      },
      (m) => {
        if (m.type === 'result') alertId = m.alert_id;
        else if (m.type === 'error') error.value = m.error;
        else applyMessage(live, m);
      },
      abort.signal,
    );
    if (alertId) shown.value = await fetchAlert(alertId);
    else if (!error.value) error.value = tx('连接中断，没有收到结论');
  } catch (e) {
    error.value = abort.signal.aborted ? tx('已停止') : friendlyError(e);
  } finally {
    clearInterval(timer);
    running.value = false;
    for (const s of live.seats) if (s.status === 'running') s.status = 'error';
    await loadHistory().catch(() => {});
  }
}

function close() {
  shown.value = null;
  run.value = null;
  error.value = '';
}
async function decide(d: Decision) {
  shown.value = await decideAlert(shown.value!.alert_id, d);
  void loadHistory().catch(() => {});
}

/** 从“我的持仓”点来的消息；正在会诊时不打断，只说明原因 */
function takeRequest() {
  const asked = requested.value;
  if (!asked) return;
  requested.value = null;
  if (running.value) error.value = tx('上一场会诊还没结束，结束后再发起新的');
  else void start(asked, asked.title);
}
watch(requested, takeRequest);
watch(holdingsVersion, () => void loadScan());

onMounted(() => {
  takeRequest();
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
        <div class="title"><h3>{{ scan?.own ? tx('我的持仓') : tx('组合持仓') }}</h3><button type="button" class="quiet small" :disabled="scanning" @click="loadScan(true)">{{ tx('重新扫描') }}</button></div>
        <p v-if="scanning" class="small mute hint" role="status"><i class="dot run" />{{ tx('正在检查最新行情') }}</p>
        <p v-else-if="scanError" class="fault small">{{ scanError }}</p>
        <p v-else-if="scan" class="small mute hint">{{ tx('{0} 检查 {1} 只，{2}{3}', scan.scanned_at.slice(11, 16), scan.holdings.length, abnormal ? tx('{0} 只异动', abnormal) : tx('没有异动'), scan.failed.length ? tx('，{0} 只取数失败', scan.failed.length) : '') }}</p>
        <button
          v-for="a in scan?.holdings ?? []" :key="a.symbol" type="button" class="item" :disabled="running"
          :title="tx('对{0}发起会诊', tr(a.name))" @click="start({ event: a.event }, tr(String(a.event.title)))"
        >
          <i class="dot" :class="a.triggers.length ? 'on' : 'off'" />
          <span class="grow"><b>{{ tr(a.name) }}</b><span class="small mute">{{ a.triggers.length ? a.triggers.map((t) => tx(TRIGGERS[t] ?? t)).join(tx('、')) : tx('正常') }}{{ tx('，{0} 收盘', a.as_of.slice(5)) }}</span></span>
          <span class="right"><span class="num move" :class="trend(a.return_1d)">{{ pct(a.return_1d) }}</span><span v-if="a.sigma !== null" class="small mute">{{ tx('{0} 倍波动', Math.abs(a.sigma).toFixed(1)) }}</span></span>
        </button>
      </section>
      <section>
        <div class="title"><h3>{{ tx('预警记录') }}</h3></div>
        <p v-if="!past.length" class="small mute hint">{{ tx('还没有记录') }}</p>
        <button v-for="h in past" :key="h.alert_id" type="button" class="item" :class="{ sel: shown?.alert_id === h.alert_id }" @click="opened = h.alert_id">
          <span class="grow"><b>{{ tr(h.title) }}</b><span class="small mute">{{ h.created_at.slice(5, 16).replace('T', ' ') }}{{ tx('，') }}{{ tx(statusText(h)) }}<template v-if="h.is_simulated">{{ tx('，') }}{{ tx('模拟数据') }}</template></span></span>
          <RiskDots :level="h.risk_level" />
        </button>
      </section>
    </aside>

    <div class="desk">
      <div v-if="!run" class="idle">
        <h1>{{ tx('今天有什么风险需要会诊？') }}</h1>
        <form @submit.prevent="start({ event: text.trim() }, text.trim().slice(0, 80))">
          <div class="askbar">
            <input v-model="text" maxlength="2000" :placeholder="tx('粘贴一条新闻或公告')" :aria-label="tx('事件内容')" />
            <button type="submit" class="btn main" :disabled="!text.trim()">{{ tx('开始会诊') }}</button>
          </div>
          <label v-if="workflows.length" class="small mute lineup">{{ tx('会诊阵容') }}
            <select v-model="flowId" class="field"><option value="">{{ tx('默认') }}</option><option v-for="w in workflows" :key="w.id" :value="w.id">{{ w.name }}</option></select>
          </label>
        </form>
        <p v-if="error" class="fault" role="alert">{{ tr(error) }}</p>
        <div>
          <button v-for="t in IDEAS" :key="t" type="button" class="item" @click="text = tx(t)"><i class="dot off" />{{ tx(t) }}</button>
        </div>
        <p v-if="scan?.own" class="small mute">{{ tx('影响按「我的持仓」计算。也可以直接点左边的股票。') }}</p>
        <p v-else-if="scan" class="small mute">{{ tx('对照的样例组合：{0}。也可以直接点左边的股票。', scan.portfolios.map(tr).join(tx('、'))) }}</p>
      </div>

      <div v-else class="sheet">
        <section class="run">
          <h2>{{ run.title }}</h2>
          <div class="flex">
            <span class="mute" role="status">{{ tx('{0}，用时 {1}', running ? tx(run.stage) : shown ? tx('会诊完成') : tx('没有完成'), clock(seconds * 1000)) }}</span>
            <button v-if="running" type="button" class="btn slim push" @click="abort?.abort()">{{ tx('停止') }}</button>
            <button v-else type="button" class="btn slim push" @click="close">{{ tx('新会诊') }}</button>
          </div>
          <p v-if="error" class="fault" role="alert">{{ tr(error) }}</p>
          <ul class="flow">
            <li v-for="(s, i) in stages" :key="s" :class="{ did: shown ? i < stages.length - 1 : i <= stageAt }">
              <i class="dot" :class="shown ? (i < stages.length - 1 || shown.status !== 'pending' ? 'on' : '') : i < stageAt ? 'on' : i === stageAt && running ? 'run' : 'off'" />{{ tx(s) }}
            </li>
          </ul>
          <ul v-if="run.aml && !shown" class="roles">
            <li v-for="s in run.seats" :key="s.name" class="seat"><i class="dot" :class="s.status === 'running' ? 'run' : s.status === 'done' ? 'on' : 'off'" />{{ agentLabel(s.name) }} <span class="mute">{{ s.status === 'running' ? s.doing : s.status === 'error' ? tx('没有完成') : tr(s.vote) }}</span></li>
          </ul>
          <VoteGrid v-else-if="seats.length && !shown" :rows="seats" />
          <details class="fold" :open="running">
            <summary>{{ tx('会诊过程，{0} 步', run.log.length) }}</summary>
            <ProcessLog :log="run.log" :running="running" />
          </details>
          <ThoughtBox :thoughts="run.thoughts" :running="running" />
        </section>
        <template v-if="shown">
          <button type="button" class="quiet small back" @click="opened = shown.alert_id">{{ tx('在风险总览中查看') }}</button>
          <AlertReport :key="shown.alert_id + shown.status" :alert="shown" :decide="decide" />
        </template>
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
.right .small { display: block; margin-top: 3px; line-height: 1.3; }
.desk { flex: 1; min-width: 0; overflow: auto; }
.idle { min-height: 100%; display: flex; flex-direction: column; justify-content: center; gap: 24px; max-width: 680px; margin: auto; padding: 32px; }
.lineup { display: flex; align-items: center; gap: 10px; margin-top: 12px; padding-left: 14px; }
.lineup select { height: 34px; }
.sheet { max-width: 800px; margin: 0 auto; padding: 30px 32px 60px; }
.run { display: flex; flex-direction: column; gap: 14px; margin-bottom: 40px; }
.back { margin-bottom: 14px; }
.roles { list-style: none; }
.roles li { display: flex; align-items: center; gap: 10px; padding: 6px 0; }
.flow { display: flex; margin: 12px 0 10px; }
.flow li { list-style: none; flex: 1; position: relative; font-size: 13px; color: var(--mute); }
.flow li .dot { display: block; margin-bottom: 8px; }
.flow li:not(:last-child)::after { content: ""; position: absolute; left: 17px; right: 8px; top: 3.5px; border-top: 2px dotted var(--off); }
.flow li.did { color: var(--fg); }
.flow li.did::after { border-color: var(--fg); }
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
