<script setup lang="ts">
/** 左边是待处理的预警，右边是选中的那条：它走过的链路、会诊材料、结论和人工确认。 */
import { computed, onMounted, onUnmounted, reactive, ref, watch } from 'vue';
import { friendlyError } from '../../utils/errors';
import { prefer, prefs } from '../../utils/mine';
import { holdingsVersion } from '../../utils/holdings';
import { tr, tx } from '../../utils/i18n';
import {
  LEVELS, STAGE_ORDER, TRIGGERS, applyMessage, clock, isCase, liveAlerts, opened, plainTitle, requested, statusText, streamConsultation,
  type Alert, type AlertDetail, type AlertList, type AlertSource, type Decision, type FlowStep, type Holding, type LiveRun, type Message, type Subject, type Team,
} from '../../utils/risk';
import { call, loadWorkflows, riskFlow, wanted, workflows } from '../../utils/studio';
import { trend } from '../../utils/theme';
import { fullCanvas, toGraph, type Graph } from '../../utils/workflow';
import ProcessLog from '../dots/ProcessLog.vue';
import RiskDots from '../dots/RiskDots.vue';
import ThoughtBox from '../dots/ThoughtBox.vue';
import type { NodeRun } from '../studio/AgentNode.vue';
import AlertReport from './AlertReport.vue';
import ChainView from './ChainView.vue';
import StarButton from '../StarButton.vue';

interface Scan { scanned_at: string; portfolios: string[]; own?: boolean; holdings: Holding[]; failed: string[] }
const props = withDefaults(defineProps<{ source?: AlertSource; shown?: boolean }>(), { source: () => liveAlerts, shown: true });
const emit = defineEmits<{ studio: []; rules: [] }>();

const filter = reactive({ category: '', risk_level: '', status: 'pending' });
const HANDLED: [string, string][] = [['pending', '待处理'], ['handled', '已处理']];
const filtering = ref(false);
/** The conclusion comes first; how it was reached is the second tab */
const tab = ref<'result' | 'process'>('result');
const found = ref<AlertList | null>(null);
const loading = ref(false);
const listError = ref('');
const detail = ref<AlertDetail | null>(null);
const team = ref<Team | null>(null);
const kind = ref('');
const error = ref('');
/** 新会诊的入口页；false 且没有 detail = 正在看一场还没有预警编号的会诊 */
const idle = ref(true);
/** 只有最后一次请求的结果算数 */
let listTurn = 0, openTurn = 0;

async function load() {
  const mine = ++listTurn;
  loading.value = true;
  listError.value = '';
  try {
    const body = await props.source.list({ ...filter });
    if (mine === listTurn) found.value = body;
  } catch (e) {
    if (mine === listTurn) listError.value = friendlyError(e);
  } finally {
    if (mine === listTurn) loading.value = false;
  }
}
async function open(id: string) {
  const mine = ++openTurn;
  error.value = '';
  try {
    const body = await props.source.detail(id);
    if (mine !== openTurn) return;
    if (detail.value?.alert.alert_id !== id) {
      kind.value = '';
      tab.value = run.value?.alertId === id && running.value ? 'process' : 'result';
    }
    detail.value = body;
    idle.value = false;
    team.value = null;
    const known = await props.source.team(id);
    if (mine === openTurn) team.value = known;
  } catch (e) {
    if (mine === openTurn) error.value = friendlyError(e);
  }
}
function home() {
  openTurn++;
  detail.value = null;
  idle.value = true;
  error.value = '';
}

// ── 会诊 ──
const flowId = computed({ get: () => riskFlow.value ?? '', set: (v) => (riskFlow.value = v) });
const riskFlows = computed(() => workflows.value.filter((w) => w.mode === 'risk'));
const run = ref<(LiveRun & { alertId: string }) | null>(null);
const running = ref(false);
const seconds = ref(0);
let abort: AbortController | undefined;
let timer: ReturnType<typeof setInterval> | undefined;

/** 屏幕上这条预警的会诊；别的会诊在后台跑时是 null */
const here = computed(() => (run.value && !idle.value && run.value.alertId === (detail.value?.alert.alert_id ?? '') ? run.value : null));
const bank = computed(() => (detail.value ? isCase(detail.value.alert) : !!here.value?.aml));
const flow = computed(() => (bank.value ? undefined : riskFlows.value.find((w) => w.id === flowId.value)));
const canConsult = computed(() => !!(props.source.live || props.source.consult) && detail.value?.alert.status === 'pending' && !!detail.value.event);
/** 会诊过的显示当时的链路；没会诊过或正在会诊的显示这次要用的 */
const past = computed(() => !!detail.value?.alert.consulted && !here.value);
const materials = computed(() => (past.value && detail.value?.alert.materials) || team.value?.materials || null);
const graph = computed<Graph>(() => {
  const a = detail.value?.alert;
  if (past.value && a?.workflow) return a.workflow;
  if (past.value && !bank.value) return { nodes: a!.agent_votes.map((v) => v.agent).filter((n) => n !== 'sentinel-rule'), edges: [] };
  if (flow.value) return toGraph(flow.value.nodes.map((n) => n.agent), flow.value.edges);
  return { nodes: team.value?.roles ?? here.value?.seats.map((s) => s.name) ?? [], edges: team.value?.edges ?? [] };
});
const runs = computed<Record<string, NodeRun>>(() => {
  const a = detail.value?.alert;
  if (here.value) {
    const seats = Object.fromEntries(here.value.seats.map((s): [string, NodeRun] => [s.name, { status: s.status, vote: s.vote, doing: s.doing }]));
    return running.value ? { ...Object.fromEntries(graph.value.nodes.map((n): [string, NodeRun] => [n, { status: 'waiting' }])), ...seats } : seats;
  }
  if (a?.aml_panel) return Object.fromEntries(a.aml_panel.opinions.map((o) => [o.agent, { status: o.recommendation ? 'done' : 'error', vote: o.recommendation ?? '' }]));
  return Object.fromEntries((a?.agent_votes ?? []).map((v) => [v.agent, { status: v.degraded ? 'error' : 'done', vote: v.vote }]));
});
const NEW_STEPS: FlowStep[] = [
  { step: '预警', state: 'done', text: '你发起的会诊', at: null },
  ...['关联对象', '分级', '人工确认', '推送'].map((step): FlowStep => ({ step, state: 'none', text: '等待会诊结论', at: null })),
];
const listed = computed(() => (materials.value ?? []).filter((m) => !kind.value || m.kind === kind.value));

async function start(subject: Subject, title: string) {
  if (running.value) return;
  const aml = 'aml' in subject && subject.aml;
  const alertId = 'alert_id' in subject ? subject.alert_id : '';
  if (!alertId) {
    openTurn++;
    detail.value = null;
    team.value = null;
  }
  idle.value = false;
  tab.value = 'process';
  error.value = '';
  const live: LiveRun & { alertId: string } = reactive({ alertId, title, aml, startedAt: Date.now(), stage: STAGE_ORDER[0]!, seats: [], log: [], thoughts: {} });
  run.value = live;
  running.value = true;
  seconds.value = 0;
  timer = setInterval(() => (seconds.value = Math.floor((Date.now() - live.startedAt) / 1000)), 500);
  const mine = (abort = new AbortController());
  const chosen = aml ? undefined : riskFlows.value.find((w) => w.id === flowId.value);
  let result = '', problem = '';
  try {
    const hear = (m: Message) => {
      if (m.type === 'result') result = m.alert_id;
      else if (m.type === 'error') problem = m.error;
      else applyMessage(live, m);
    };
    if (props.source.consult) await props.source.consult(alertId, hear, mine.signal);
    else await streamConsultation(
      {
        ...('alert_id' in subject ? { alert_id: subject.alert_id } : { event: subject.event }),
        ...(chosen ? { workflow: toGraph(chosen.nodes.map((n) => n.agent), chosen.edges) } : {}),
      },
      hear,
      mine.signal,
    );
    if (!result && !problem) problem = tx('连接中断，没有收到结论');
  } catch (e) {
    problem = mine.signal.aborted ? tx('已停止') : friendlyError(e);
  }
  clearInterval(timer);
  running.value = false;
  for (const s of live.seats) if (s.status === 'running') s.status = 'error';
  const watching = here.value === live;
  if (result) {
    if (watching) {
      await open(result);
      tab.value = 'result';
    }
    live.alertId = result;
  }
  if (watching) error.value = problem ? tr(problem) : error.value;
  await load();
}
const consult = (a: Alert) => start({ alert_id: a.alert_id, aml: isCase(a) }, plainTitle(a));
/** 去编排页改这条链路；没有选工作流时，把默认的链路作为草稿带过去 */
function edit() {
  wanted.value = flow.value ? { id: flow.value.id } : { name: tx('风险会诊'), mode: 'risk', ...fullCanvas(team.value?.roles ?? [], team.value?.edges ?? []) };
  emit('studio');
}
const decide = computed(() => {
  const save = props.source.decide;
  if (!save) return undefined;
  return async (d: Decision) => {
    const id = detail.value!.alert.alert_id;
    await save(id, d);
    await Promise.all([open(id), load()]);
  };
});

/** After a decision: the most urgent one still open */
const next = computed(() => (filter.status === 'pending' ? found.value?.alerts.find((a) => a.status === 'pending' && a.alert_id !== detail.value?.alert.alert_id) : undefined));
/** 只看一个来源的预警 */
function only(category: string) {
  Object.assign(filter, { category, risk_level: '', status: 'pending' });
  filtering.value = !!category;
  home();
}
defineExpose({ home, only });

// ── 新会诊：持仓或一段消息 ──
const text = ref('');
const scan = ref<Scan | null>(null);
const scanning = ref(false);
const scanError = ref('');
const IDEAS = ['美国 CPI 高于预期，科技股盘前走弱', '台积电下调明年资本开支', '英伟达最大客户宣布自研芯片'];
const pct = (v: number) => `${v < 0 ? '−' : '+'}${Math.abs(v * 100).toFixed(1)}%`;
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

/** 别的页面要求打开一条预警或发起会诊；正在会诊时不打断，只说明原因 */
function take(): boolean {
  if (requested.value) {
    const asked = requested.value;
    requested.value = null;
    if (running.value) error.value = tx('上一场会诊还没结束，结束后再发起新的');
    else void start(asked, asked.title);
    return true;
  }
  if (!opened.value) return false;
  void open(opened.value);
  opened.value = null;
  return true;
}
watch([requested, opened], take);
watch(filter, load);
async function showDemo(box: HTMLInputElement) {
  if (!(await prefer({ demo_data: box.checked }))) box.checked = !!prefs.value?.demo_data;
  else {
    home();
    await Promise.all([load(), loadScan()]);
  }
}
if (props.source.live) watch(holdingsVersion, () => void loadScan());
// Imports, feeds and workflows may have changed on another page.
watch(() => props.shown, (now) => {
  if (!now) return;
  void load();
  if (props.source.live) void refreshFlows();
  if (detail.value && !running.value) void open(detail.value.alert.alert_id);
});
async function refreshFlows() {
  await loadWorkflows().catch(() => {});
  // The newest risk workflow is the default until the person chooses.
  if (riskFlow.value === null && riskFlows.value.length) flowId.value = riskFlows.value[0]!.id;
}
onMounted(async () => {
  const asked = take();
  if (props.source.live) {
    void loadScan();
    void refreshFlows();
  }
  await load();
  const first = found.value?.alerts[0];
  // On a narrow screen the list comes first.
  if (!asked && first && idle.value && !matchMedia('(max-width: 1020px)').matches) await open(first.alert_id);
});
onUnmounted(() => {
  abort?.abort();
  clearInterval(timer);
});
</script>

<template>
  <div class="work" :class="{ picked: !idle }">
    <aside>
      <button v-if="running && !here" type="button" class="item" @click="run!.alertId ? open(run!.alertId) : ((detail = null), (idle = false))"><i class="dot run" /><span class="grow"><b>{{ run!.title }}</b><span class="small mute">{{ tx('会诊进行中') }}</span></span></button>
      <div class="flex heads">
        <div class="tabs" role="tablist" :aria-label="tx('状态')">
          <button v-for="[id, name] in HANDLED" :key="id" type="button" role="tab" :aria-selected="filter.status === id" @click="filter.status = id"><i class="dot" />{{ tx(name) }}<span v-if="id === 'pending' && found" class="small mute">{{ found.counts.pending }}</span></button>
        </div>
        <button type="button" class="quiet small push" :aria-expanded="filtering" data-test="filter" @click="filtering = !filtering">{{ filter.category || filter.risk_level ? tx('筛选中') : tx('筛选') }}</button>
      </div>
      <div v-if="filtering" class="filters">
        <select v-model="filter.category" class="field" :aria-label="tx('来源')">
          <option value="">{{ tx('全部来源') }}</option>
          <option v-for="c in found?.categories ?? []" :key="c.id" :value="c.id">{{ tx(c.label) }} {{ c.count }}</option>
        </select>
        <select v-model="filter.risk_level" class="field" :aria-label="tx('等级')">
          <option value="">{{ tx('全部等级') }}</option>
          <option v-for="(name, id) in LEVELS" :key="id" :value="id">{{ tx(name) }}</option>
        </select>
        <label v-if="source.live && prefs" class="tick small"><input type="checkbox" :checked="prefs.demo_data" @change="showDemo($event.target as HTMLInputElement)" />{{ tx('显示演示用的模拟数据') }}</label>
      </div>
      <p v-if="listError" class="fault small hint" role="alert">{{ listError }}</p>
      <p v-if="loading && !found" class="small mute hint" role="status"><i class="dot run" /> {{ tx('加载中') }}</p>
      <p v-else-if="found && !found.alerts.length" class="small mute hint">{{ filter.category || filter.risk_level ? tx('没有符合条件的预警。') : filter.status === 'pending' ? tx('都处理完了。') : tx('还没有处理过的预警。') }}</p>
      <button
        v-for="a in found?.alerts ?? []" :key="a.alert_id" type="button" class="item" data-testid="alert-row"
        :class="{ sel: detail?.alert.alert_id === a.alert_id, done: a.status !== 'pending' }" @click="open(a.alert_id)"
      >
        <RiskDots :level="a.risk_level" />
        <span class="grow"><b>{{ plainTitle(a) }}</b><span class="small mute">{{ tx(a.category_label ?? '其他') }}{{ tx('，') }}{{ tx(statusText(a)) }}<template v-if="a.is_simulated">{{ tx('，') }}{{ tx('模拟数据') }}</template></span></span>
      </button>
      <p v-if="found && found.alerts.length >= 200" class="small mute hint">{{ tx('只显示最紧急的 200 条，请用筛选缩小范围。') }}</p>
    </aside>

    <div class="desk">
      <div v-if="idle" class="idle">
        <template v-if="source.live">
          <h1>{{ tx('今天有什么风险需要会诊？') }}</h1>
          <form @submit.prevent="start({ event: text.trim() }, text.trim().slice(0, 80))">
            <div class="askbar">
              <input v-model="text" maxlength="2000" :placeholder="tx('粘贴一条新闻或公告')" :aria-label="tx('事件内容')" />
              <button type="submit" class="btn main" :disabled="!text.trim() || running">{{ tx('开始会诊') }}</button>
            </div>
          </form>
          <p v-if="error" class="fault" role="alert">{{ error }}</p>
          <div><button v-for="t in IDEAS" :key="t" type="button" class="item" @click="text = tx(t)"><i class="dot off" />{{ tx(t) }}</button></div>
          <section>
            <div class="flex"><h3>{{ scan?.own ? tx('我的持仓') : tx('组合持仓') }}</h3><button type="button" class="quiet small push" :disabled="scanning" @click="loadScan(true)">{{ tx('重新扫描') }}</button></div>
            <p v-if="scanning" class="small mute" role="status"><i class="dot run" /> {{ tx('正在检查最新行情') }}</p>
            <p v-else-if="scanError" class="fault small">{{ scanError }}</p>
            <p v-else-if="scan" class="small mute">{{ tx('{0} 检查 {1} 只，{2}{3}', scan.scanned_at.slice(11, 16), scan.holdings.length, abnormal ? tx('{0} 只异动', abnormal) : tx('没有异动'), scan.failed.length ? tx('，{0} 只取数失败', scan.failed.length) : '') }}</p>
            <div class="stocks">
              <button
                v-for="a in scan?.holdings ?? []" :key="a.symbol" type="button" class="item" :disabled="running"
                :title="tx('对{0}发起会诊', tr(a.name))" @click="start({ event: a.event }, tr(String(a.event.title)))"
              >
                <i class="dot" :class="a.triggers.length ? 'on' : 'off'" />
                <span class="grow"><b>{{ tr(a.name) }}</b><span class="small mute">{{ a.triggers.length ? a.triggers.map((t) => tx(TRIGGERS[t] ?? t)).join(tx('、')) : tx('正常') }}</span></span>
                <span class="num move" :class="trend(a.return_1d)">{{ pct(a.return_1d) }}</span>
              </button>
            </div>
          </section>
        </template>
        <p v-else class="mute">{{ tx('选一条预警，看它的处理链路') }}</p>
      </div>

      <div v-else class="sheet">
        <button type="button" class="quiet back" @click="home">{{ tx('返回') }}</button>
        <h2>{{ detail ? plainTitle(detail.alert) : run?.title }}</h2>
        <div class="flex head">
          <template v-if="detail"><RiskDots :level="detail.alert.risk_level" text /><span v-if="detail.alert.is_simulated" class="tag">{{ tx('模拟数据') }}</span><span class="mute">{{ tx(statusText(detail.alert)) }}{{ tx('，') }}{{ detail.alert.created_at.slice(0, 16).replace('T', ' ') }}</span></template>
          <span v-if="here" class="mute" role="status">{{ tx('{0}，用时 {1}', running ? tx(here.stage) : error ? tx('没有完成') : tx('会诊完成'), clock(seconds * 1000)) }}</span>
          <span v-if="source.live" class="flex push">
            <StarButton v-if="detail" :item="{ kind: 'alert', key: detail.alert.alert_id, title: plainTitle(detail.alert).slice(0, 400), source: (detail.alert.category_label ?? '').slice(0, 100), at: detail.alert.created_at }" />
            <button v-if="running && here" type="button" class="btn slim" @click="abort?.abort()">{{ tx('停止') }}</button>
          </span>
        </div>
        <p v-if="error" class="fault" role="alert">{{ error }}</p>
        <p v-if="detail?.note" class="small mute" role="status" data-test="note">{{ tx(detail.note) }}</p>
        <div class="tabs views" role="tablist" :aria-label="tx('这条预警')">
          <button type="button" role="tab" :aria-selected="tab === 'result'" :disabled="!detail" @click="tab = 'result'"><i class="dot" />{{ tx('结论') }}</button>
          <button type="button" role="tab" :aria-selected="tab === 'process'" data-test="process" @click="tab = 'process'"><i class="dot" :class="{ run: running && here }" />{{ detail && !past && !here ? tx('会诊流程和材料') : tx('会诊过程') }}</button>
        </div>
        <template v-if="tab === 'process'">
        <ChainView
          :steps="detail?.flow ?? NEW_STEPS" :graph="graph" :materials="materials" :runs="runs" :running="running && !!here"
          :kind="kind" @pick="kind = $event" @rules="source.live && emit('rules')"
        />
        <section v-if="detail" class="materials">
          <div class="flex"><h3>{{ past ? tx('会诊用到的材料') : tx('会诊会用到的材料') }}</h3><button v-if="kind" type="button" class="quiet small push" @click="kind = ''">{{ tx('显示全部') }}</button></div>
          <p v-if="!materials && !error" class="mute" role="status"><i class="dot run" /> {{ tx('正在汇总各个数据源') }}</p>
          <p v-else-if="materials && !listed.length" class="mute">{{ tx('没有找到相关记录。') }}</p>
          <details v-for="(m, i) in listed" :key="i" class="fold">
            <summary><span class="small mute">{{ tx(m.label) }}{{ m.date ? ` ${m.date}` : '' }}</span> {{ tr(m.title) }}<span v-if="m.simulated" class="small mute sim">{{ tx('模拟数据') }}</span></summary>
            <p>{{ tr(m.detail) }}</p>
            <p v-if="!m.for_roles" class="small mute">{{ tx('只用于计算和显示，不发给角色。') }}</p>
            <button v-if="m.alert_id" type="button" class="quiet small" @click="open(m.alert_id)">{{ tx('打开这条预警') }}</button>
          </details>
        </section>

        <section v-if="here" class="process">
          <details class="fold" :open="running"><summary>{{ tx('会诊过程，{0} 步', here.log.length) }}</summary><ProcessLog :log="here.log" :running="running" /></details>
          <ThoughtBox :thoughts="here.thoughts" :running="running" />
        </section>
        </template>
        <p v-else-if="running && here" class="mute" role="status"><i class="dot run" /> {{ tx('正在会诊，完成后这里会更新') }}</p>
        <AlertReport v-if="detail && tab === 'result'" :key="detail.alert.alert_id + detail.alert.status + detail.alert.consulted" :alert="detail.alert" bare :with-steps="!here" :decide="running && here ? undefined : decide">
          <template #consult>
            <div v-if="canConsult && !(running && here)" class="consult">
              <div>
                <p>{{ detail.alert.consulted ? source.live ? tx('Agent 已经会诊过，可以换个流程再来一次。') : tx('Agent 已经会诊过，可以再来一次。') : source.live ? tx('拿不准？先让 Agent 会诊，通常 2 到 4 分钟。') : tx('拿不准？先让 Agent 会诊，通常不到 1 分钟。') }}</p>
                <p v-if="bank" class="small mute">{{ tx('可疑交易和付款指令固定由这三个角色会诊，不使用自己编排的工作流。') }}</p>
                <p v-else-if="source.live && !detail.alert.private" class="small mute">{{ tx('这条预警所有账号共用。用到你的私有数据时，结论只写进你自己的副本。') }}</p>
              </div>
              <div class="flex">
                <button type="button" class="btn slim" :disabled="running" @click="consult(detail.alert)">{{ detail.alert.consulted ? tx('重新会诊') : tx('发起会诊') }}</button>
                <template v-if="source.live && !bank">
                  <select v-model="flowId" class="field flow" :aria-label="tx('会诊工作流')" :disabled="running">
                    <option value="">{{ tx('默认链路') }}</option>
                    <option v-for="w in riskFlows" :key="w.id" :value="w.id">{{ w.name }}</option>
                  </select>
                  <button type="button" class="quiet small" :disabled="running || (!team && !flow)" @click="edit">{{ tx('编辑流程') }}</button>
                </template>
              </div>
            </div>
          </template>
          <template #next>
            <button v-if="detail.alert.status !== 'pending' && next" type="button" class="btn slim next" @click="open(next.alert_id)">{{ tx('下一条待处理') }}</button>
          </template>
        </AlertReport>
      </div>
    </div>
  </div>
</template>

<style scoped>
.sim { margin-left: 8px; }
.work { flex: 1; min-height: 0; display: flex; }
aside { width: 310px; flex: none; border-right: 1px solid var(--line); overflow: auto; padding: 16px 12px; }
.heads { padding: 0 10px 8px; flex-wrap: nowrap; }
.heads .tabs { gap: 16px; }
.views { border-bottom: 1px solid var(--line); }
.consult { display: flex; flex-direction: column; gap: 12px; margin-bottom: 18px; padding-bottom: 18px; border-bottom: 1px solid var(--line); }
.next { margin-top: 14px; }
.filters { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 8px; }
.filters select { height: 36px; font-size: 13px; padding-left: 14px; }
.filters .tick { grid-column: 1 / -1; padding-left: 10px; }
.hint { padding: 4px 10px; }
.item { display: flex; align-items: center; gap: 12px; width: 100%; padding: 10px; border-radius: 10px; }
.item:hover, .item.sel { background: var(--soft); }
.item.done b { color: var(--mute); }
.grow { flex: 1; min-width: 0; }
.item b { display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; font-weight: 500; line-height: 1.4; overflow-wrap: anywhere; }
.item b + span { display: block; margin-top: 2px; }
.desk { flex: 1; min-width: 0; overflow: auto; }
.idle { display: flex; flex-direction: column; gap: 24px; max-width: 760px; margin: auto; padding: 40px 32px; }
.stocks { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 0 12px; margin-top: 8px; }
.sheet { display: flex; flex-direction: column; gap: 14px; max-width: 1180px; margin: 0 auto; padding: 26px 32px 60px; }
.sheet > :deep(article), .materials, .process { max-width: 800px; }
.sheet h2 { overflow-wrap: anywhere; }
.back { display: none; align-self: flex-start; }
.head { min-height: 40px; }
.flow { height: 34px; max-width: 190px; font-size: 13px; }
.tag { padding: 1px 8px; border: 1px solid var(--fg); border-radius: 999px; font-size: 12px; font-weight: 600; white-space: nowrap; }
.materials { margin-top: 18px; }
.materials h3 { margin-bottom: 6px; }
.materials summary { cursor: pointer; overflow-wrap: anywhere; }
@media (max-width: 1020px) {
  .work { flex-direction: column; overflow: auto; }
  aside { width: auto; border: 0; border-bottom: 1px solid var(--line); overflow: visible; }
  .desk { overflow: visible; }
  .picked aside { display: none; }
  .back { display: block; }
  .idle { margin: 0; }
}
@media (max-width: 720px) { .idle, .sheet { padding: 24px 18px 40px; } }
</style>
