<script setup lang="ts">
/** Agent 编排：在画布上连出有向无环图，管理角色，直接运行并看到每个节点的进度。 */
import { tx } from '../../utils/i18n';
import { computed, nextTick, onActivated, onMounted, ref, watch } from 'vue';
import { VueFlow, useVueFlow, type Connection } from '@vue-flow/core';
import '@vue-flow/core/dist/style.css';
import { agentLabel } from '../../utils/agents';
import type { ChatProgress } from '../../utils/chat';
import { friendlyError } from '../../utils/errors';
import { askPush } from '../../utils/push';
import { agents, call, loadAgents, loadWorkflows, riskFlow, wanted, workflows } from '../../utils/studio';
import {
  MAX_NODES, SOURCES, arrange, connectError, fullCanvas, isSource, kindOf, sourceId, stepEdges, stepPlaces, toGraph,
  type Edge, type FlowNode, type Graph, type Mode, type Workflow,
} from '../../utils/workflow';
import SourcePanel from '../risk/SourcePanel.vue';
import AgentAvatar from './AgentAvatar.vue';
import AgentEditor from './AgentEditor.vue';
import AgentNode, { type NodeRun } from './AgentNode.vue';
import SourceNode from './SourceNode.vue';
import StepNode from '../risk/StepNode.vue';
import WorkflowGallery, { type Start } from './WorkflowGallery.vue';

const props = defineProps<{ loading: boolean; progress: ChatProgress | null }>();
const emit = defineEmits<{
  run: [question: string, flow: Graph];
  'open-chat': [];
  'open-risk': [];
}>();

const { fitView, screenToFlowCoordinate, onPaneReady, viewport } = useVueFlow('agent-studio');
/** 画布背景的圆点跟着缩放和平移走 */
const grid = computed(() => {
  const { x, y, zoom } = viewport.value;
  return { backgroundSize: `${22 * zoom}px ${22 * zoom}px`, backgroundPosition: `${x}px ${y}px` };
});

/** 先选或新建一个工作流，再进画布 */
const home = ref(true);
const id = ref('');
const name = ref('');
const nodes = ref<FlowNode[]>([]);
const edges = ref<Edge[]>([]);
const mode = ref<Mode>('chat');
const savedState = ref('');
const picked = ref<{ node?: string; edge?: string }>({});
const editing = ref<{ name: string | null } | null>(null);
/** 右侧正在设置的数据源 */
const source = ref('');
function edit(name: string | null) {
  source.value = name === '分级' ? 'grading' : name && isSource(name) ? kindOf(name) : '';
  editing.value = source.value ? null : { name };
}
const label = (id: string) => (isSource(id) ? tx(SOURCES[kindOf(id)]?.label ?? '') : agentLabel(id));
const question = ref('');
const notice = ref('');
const failed = ref(false);
const busy = ref(false);
const confirming = ref<'delete' | 'discard' | ''>('');
const runs = ref<Record<string, NodeRun>>({});
const finished = ref(false);
const mine = ref(false);

const names = computed(() => nodes.value.map((n) => n.agent));
const state = computed(() => JSON.stringify([name.value, nodes.value, edges.value, mode.value]));
const dirty = computed(() => state.value !== savedState.value);
const known = computed(() => new Set(agents.value.map((a) => a.name)));
const roles = computed(() => names.value.filter((n) => !isSource(n)));
const missing = computed(() => roles.value.filter((n) => !known.value.has(n)));

/** 风控模式里首尾固定的环节，只显示，不能改 */
const STEPS: Record<string, string> = {
  预警: '哨兵巡检、信息源或导入的数据触发', 关联对象: '匹配持仓、上下游和交易方', 分级: '汇总各角色意见，按规则定级。双击修改规则',
  人工确认: '由人逐项核对后下结论', 推送: '高、中风险发到你连接的渠道。双击设置推送',
};
const fixed = computed(() => (mode.value === 'risk' ? stepPlaces(nodes.value) : []));
const flowNodes = computed(() => [
  ...fixed.value.map(({ step, x, y }) => ({ id: step, type: 'step', position: { x, y }, draggable: false, selectable: false, connectable: false })),
  ...nodes.value.map((n) => ({ id: n.agent, type: isSource(n.agent) ? 'source' : 'agent', position: { x: n.x, y: n.y } })),
]);
const edgeId = ([a, b]: Edge) => `${a}>${b}`;
const flowEdges = computed(() =>
  [...edges.value, ...(fixed.value.length ? stepEdges(names.value, edges.value) : [])].map((e) => ({
    id: edgeId(e),
    source: e[0],
    target: e[1],
    class: { picked: picked.value.edge === edgeId(e), running: runs.value[e[1]]?.status === 'running' },
  })),
);

function say(text: string, bad = false) {
  notice.value = text;
  failed.value = bad;
}
async function attempt(work: () => Promise<void>) {
  busy.value = true;
  say('');
  try {
    await work();
  } catch (e) {
    say(friendlyError(e), true);
  } finally {
    busy.value = false;
  }
}
const refit = () => nextTick(() => setTimeout(() => fitView({ padding: 0.25, maxZoom: 1 }), 30));

function open(w?: Workflow) {
  home.value = false;
  id.value = w?.id ?? '';
  name.value = w?.name ?? '';
  nodes.value = (w?.nodes ?? []).map((n) => ({ ...n }));
  edges.value = (w?.edges ?? []).map((e) => [...e] as Edge);
  mode.value = w?.mode ?? 'chat';
  savedState.value = state.value;
  picked.value = {};
  runs.value = {};
  finished.value = false;
  confirming.value = '';
  refit();
}
/** 回到全部工作流前，若有未保存的修改，先让用户确认。 */
function leave() {
  if (dirty.value && nodes.value.length) confirming.value = 'discard';
  else close();
}
function close() {
  open();
  home.value = true;
  say('');
}
const RISK_ROLES = ['anomaly-attribution', 'technical-nerd', 'morefit', 'sentiment-analyzer', 'risk-manager'];
const CHAT_ROLES = ['technical-nerd', 'morefit', 'sentiment-analyzer'];
/** 模板只是起点：先摆好，想怎么改都行 */
function create(from: Start) {
  open();
  if (from === 'blank') return;
  const pickRoles = (names: string[]) => {
    const team = names.filter((r) => known.value.has(r));
    return team.length ? team : agents.value.slice(0, 3).map((a) => a.name);
  };
  if (from === 'risk') {
    const canvas = fullCanvas(pickRoles(RISK_ROLES), []);
    mode.value = 'risk';
    nodes.value = canvas.nodes;
    edges.value = canvas.edges;
  } else {
    const team = pickRoles(CHAT_ROLES), judge = known.value.has('risk-manager') && !team.includes('risk-manager') ? ['risk-manager'] : [];
    edges.value = judge.flatMap((j) => team.map((t): Edge => [t, j]));
    nodes.value = arrange([...team, ...judge].map((agent) => ({ agent, x: 0, y: 0 })), edges.value);
  }
  refit();
}

function add(agent: string, at?: { x: number; y: number }) {
  if (names.value.includes(agent)) return say(tx('{0}已经在画布上了', label(agent)));
  if (!isSource(agent) && roles.value.length >= MAX_NODES) return say(tx('最多 {0} 个角色', MAX_NODES), true);
  const last = nodes.value[nodes.value.length - 1];
  nodes.value.push({ agent, ...(at ?? { x: last?.x ?? 0, y: last ? last.y + 110 : 0 }) });
  say('');
  if (!at) refit();
}
function drop(e: DragEvent) {
  const agent = e.dataTransfer?.getData('application/fingent-agent');
  if (!agent) return;
  const p = screenToFlowCoordinate({ x: e.clientX, y: e.clientY });
  add(agent, { x: p.x - 100, y: p.y - 39 });
}
function connect(c: Connection) {
  if (!names.value.includes(c.source) || !names.value.includes(c.target)) return;
  const problem = connectError(names.value, edges.value, c.source, c.target);
  if (problem) return say(problem, true);
  edges.value.push([c.source, c.target]);
  say('');
}
function removePicked() {
  const { node, edge } = picked.value;
  if (node) {
    nodes.value = nodes.value.filter((n) => n.agent !== node);
    edges.value = edges.value.filter((e) => !e.includes(node));
  } else if (edge) edges.value = edges.value.filter((e) => edgeId(e) !== edge);
  picked.value = {};
}
function onKey(e: KeyboardEvent) {
  if ((e.key === 'Backspace' || e.key === 'Delete') && !props.loading) removePicked();
}
function moved(e: { nodes: { id: string; position: { x: number; y: number } }[] }) {
  for (const m of e.nodes) {
    const n = nodes.value.find((x) => x.agent === m.id);
    if (n) Object.assign(n, { x: Math.round(m.position.x), y: Math.round(m.position.y) });
  }
}
function tidy() {
  nodes.value = arrange(nodes.value, edges.value);
  refit();
}

const save = (copy = false) =>
  attempt(async () => {
    const target = copy ? '' : id.value;
    const body = {
      name: copy ? tx('{0} 副本', name.value.trim()).slice(0, 30) : name.value.trim(),
      nodes: nodes.value,
      edges: edges.value,
      mode: mode.value,
    };
    const { workflow } = await call<{ workflow: Workflow }>(
      `/studio/workflows${target ? `/${target}` : ''}`, target ? 'PUT' : 'POST', body,
    );
    id.value = workflow.id;
    name.value = workflow.name;
    savedState.value = state.value;
    await loadWorkflows();
    say(tx('已保存'));
  });
const remove = () =>
  attempt(async () => {
    await call(`/studio/workflows/${id.value}`, 'DELETE');
    await loadWorkflows();
    close();
    say(tx('已删除'));
  });

async function agentSaved(agent: string) {
  const isNew = !known.value.has(agent);
  editing.value = null;
  await attempt(loadAgents);
  if (isNew) add(agent);
}
async function agentDeleted() {
  editing.value = null;
  await attempt(loadAgents);
}

function run() {
  if (!question.value.trim() || !roles.value.length || props.loading) return;
  mine.value = true;
  finished.value = false;
  runs.value = Object.fromEntries(roles.value.map((n) => [n, { status: 'waiting' }]));
  say('');
  emit('run', question.value.trim(), toGraph(names.value, edges.value));
}
watch(
  () => props.progress,
  (p) => {
    if (!mine.value || !p) return;
    for (const a of p.seats) runs.value[a.name] = { status: a.status, vote: a.vote, doing: a.doing };
  },
  { deep: true },
);
watch(
  () => props.loading,
  (now) => {
    if (now || !mine.value) return;
    mine.value = false;
    finished.value = true;
    // Never leave a node "running" once the request is over.
    for (const [n, r] of Object.entries(runs.value))
      if (r.status === 'waiting' || r.status === 'running') runs.value[n] = { status: 'error' };
  },
);

onMounted(() =>
  attempt(async () => {
    await Promise.all([loadAgents(), loadWorkflows()]);
    take();
  }),
);
/** 从风险指挥中心点“编辑流程”过来；没保存的修改不会被覆盖 */
function take(): boolean {
  const w = wanted.value;
  if (!w) return false;
  wanted.value = null;
  if (dirty.value && nodes.value.length) {
    say(tx('画布上有没保存的修改，请先保存或放弃，再从风险指挥中心打开'), true);
    return true;
  }
  if ('id' in w) open(workflows.value.find((x) => x.id === w.id));
  else {
    open();
    name.value = w.name;
    nodes.value = w.nodes;
    edges.value = w.edges;
    mode.value = w.mode;
    refit();
  }
  return true;
}
// The side panel changes the canvas width.
watch(() => !!editing.value || !!source.value, refit);
onPaneReady(refit);
onActivated(() => {
  if (!take() && !home.value) refit();
});
</script>

<template>
  <WorkflowGallery v-if="home" :workflows="workflows" :notice="notice" :failed="failed" @open="open" @create="create" />
  <div v-else class="studio">
    <aside class="palette">
      <div class="title"><h3>{{ tx('角色') }}</h3><button type="button" class="quiet small" @click="edit(null)">{{ tx('新建') }}</button></div>
      <p class="small mute">{{ tx('拖到画布，或点击加入') }}</p>
      <div v-for="a in agents" :key="a.name" class="item" :class="{ used: names.includes(a.name) }">
        <button
          type="button" class="pick" draggable="true" :title="a.description" :disabled="loading" @click="add(a.name)"
          @dragstart="$event.dataTransfer?.setData('application/fingent-agent', a.name)"
        ><AgentAvatar :name="a.name" :size="46" /><span>{{ agentLabel(a.name) }}</span></button>
        <button type="button" class="quiet small" :aria-label="tx('编辑 {0}', agentLabel(a.name))" @click="edit(a.name)">{{ tx('编辑') }}</button>
      </div>
      <h3 class="second">{{ tx('数据源') }}</h3>
      <p class="small mute">{{ tx('连到哪个角色，哪个角色就能看到它的记录') }}</p>
      <div v-for="(s, kind) in SOURCES" :key="kind" class="item" :class="{ used: names.includes(sourceId(kind)) }">
        <button
          type="button" class="pick src" draggable="true" :title="tx(s.about)" :disabled="loading" @click="add(sourceId(kind))"
          @dragstart="$event.dataTransfer?.setData('application/fingent-agent', sourceId(kind))"
        ><i class="dot" />{{ tx(s.label) }}</button>
        <button type="button" class="quiet small" :aria-label="tx('设置 {0}', tx(s.label))" @click="edit(sourceId(kind))">{{ tx('设置') }}</button>
      </div>
    </aside>

    <section class="work">
      <div class="flex tools">
        <button type="button" class="btn back" :disabled="loading" :title="tx('全部工作流')" @click="leave"><svg class="glyph" viewBox="0 0 24 24"><path d="M19 12H5M11 6l-6 6 6 6" /></svg>{{ tx('返回') }}</button>
        <input v-model="name" class="field" maxlength="30" :placeholder="tx('给工作流起个名字')" :aria-label="tx('工作流名称')" />
        <fieldset class="seg small" :aria-label="tx('用在哪里')" :disabled="loading">
          <label><input v-model="mode" type="radio" value="chat" />{{ tx('智能对话') }}</label>
          <label><input v-model="mode" type="radio" value="risk" />{{ tx('风险会诊') }}</label>
        </fieldset>
        <button type="button" class="btn" :disabled="busy || !name.trim() || !roles.length || !dirty" @click="save()">{{ tx('保存') }}</button>
        <span v-if="dirty && nodes.length" class="small mute">{{ name.trim() ? tx('未保存') : tx('起个名字就能保存') }}</span>
        <span class="flex push">
          <button v-if="picked.node || picked.edge" type="button" class="btn slim" :disabled="loading" @click="removePicked">{{ tx('移除{0}', picked.node ? (isSource(picked.node) ? tx('数据源') : tx('角色')) : tx('连线')) }}</button>
          <button type="button" class="quiet small" :disabled="!nodes.length || loading" @click="tidy">{{ tx('自动排列') }}</button>
          <button v-if="id" type="button" class="quiet small" :disabled="busy" @click="save(true)">{{ tx('另存为') }}</button>
          <button v-if="id" type="button" class="quiet small" :disabled="busy || loading" @click="confirming = 'delete'">{{ tx('删除') }}</button>
        </span>
      </div>
      <div v-if="confirming" class="flex ask" role="alert">
        <span>{{ confirming === 'delete' ? tx('删除工作流“{0}”？', name) : tx('当前修改还没保存，要放弃吗？') }}</span>
        <button v-if="confirming === 'delete'" type="button" class="btn slim" @click="remove">{{ tx('删除') }}</button>
        <button v-else type="button" class="btn slim" @click="close">{{ tx('放弃修改') }}</button>
        <button type="button" class="quiet small" @click="confirming = ''">{{ tx('取消') }}</button>
      </div>
      <p v-if="notice || missing.length" class="notice" :class="{ fault: failed || missing.length }" role="status">
        {{ notice || tx('有角色已不存在，运行前请移除：{0}', missing.join(tx('、'))) }}
      </p>

      <div class="canvas" tabindex="0" :aria-label="tx('工作流画布')" :style="grid" @drop.prevent="drop" @dragover.prevent @keydown="onKey">
        <VueFlow
          id="agent-studio" :nodes="flowNodes" :edges="flowEdges" :nodes-draggable="!loading" :nodes-connectable="!loading"
          :delete-key-code="null" :min-zoom="0.3" :max-zoom="1.6" :connection-radius="35"
          @connect="connect" @node-drag-stop="moved" @node-click="names.includes($event.node.id) && (picked = { node: $event.node.id })"
          @node-double-click="$event.node.id === '推送' ? (askPush = true) : (names.includes($event.node.id) || $event.node.id === '分级') && edit($event.node.id)" @edge-click="edges.some((e) => edgeId(e) === $event.edge.id) && (picked = { edge: $event.edge.id })" @pane-click="picked = {}"
        >
          <template #node-agent="{ id: agent }">
            <AgentNode :id="agent" :selected="picked.node === agent" :run="runs[agent]" :missing="agents.length > 0 && !known.has(agent)" />
          </template>
          <template #node-step="{ id: s }"><StepNode :step="{ step: s, state: 'waiting', text: tx(STEPS[s] ?? ''), at: null }" /></template>
          <template #node-source="{ id: s }"><SourceNode :id="s" :selected="picked.node === s" /></template>
        </VueFlow>
        <p v-if="!nodes.length" class="empty mute">{{ tx('把左边的角色和数据源拖进来，再从右侧的圆点拉线到下一个角色') }}</p>
        <p v-else class="legend small mute">{{ tx('连线表示后一个角色能看到前一个节点的内容。画布上没有数据源时，会诊中的每个角色都能看到全部材料。双击节点可以设置。') }}</p>
      </div>

      <div v-if="mode === 'risk'" class="run flex risk-run">
        <span class="mute">{{ id && !dirty ? tx('风险指挥中心会用保存的风控工作流会诊。') : tx('保存后，在风险指挥中心选一条预警运行。') }}</span>
        <button type="button" class="btn main" :disabled="!id || dirty" @click="riskFlow = id; emit('open-risk')">{{ tx('去风险指挥中心运行') }}</button>
      </div>
      <form v-else class="run" @submit.prevent="run">
        <div class="askbar">
          <input v-model="question" :placeholder="tx('输入问题，例如：英伟达现在风险大吗')" :aria-label="tx('要分析的问题')" />
          <button v-if="finished" type="button" class="btn" @click="emit('open-chat')">{{ tx('查看结论') }}</button>
          <button type="submit" class="btn main" :disabled="loading || !question.trim() || !roles.length || missing.length > 0">{{ loading ? tx('运行中') : tx('运行') }}</button>
        </div>
      </form>
    </section>

    <aside v-if="editing" class="editor-side">
      <AgentEditor :key="editing.name ?? 'new'" :name="editing.name" @saved="agentSaved" @deleted="agentDeleted" @close="editing = null" />
    </aside>
    <aside v-else-if="source" class="editor-side">
      <div class="flex side-head"><h3>{{ source === 'grading' ? tx('分级规则') : tx(SOURCES[source]!.label) }}</h3><button type="button" class="quiet small push" @click="source = ''">{{ tx('关闭') }}</button></div>
      <SourcePanel :key="source" :kind="source" />
    </aside>
  </div>
</template>

<style scoped>
.studio { position: relative; flex: 1; min-height: 0; display: flex; }
.palette { width: 232px; flex: none; padding: 18px 12px; overflow: auto; border-right: 1px solid var(--line); }
.title { display: flex; justify-content: space-between; align-items: center; }
.title, .palette > p { padding: 0 8px 4px; }
.item { display: flex; align-items: center; gap: 6px; padding: 0 8px; border-radius: 10px; }
.item:hover { background: var(--soft); }
.item > .quiet { flex: none; opacity: 0; }
.item:hover > .quiet, .item > .quiet:focus-visible { opacity: 1; }
.pick { flex: 1; min-width: 0; display: flex; align-items: center; gap: 10px; padding: 4px 0; cursor: grab; line-height: 1.35; }
.used .pick { opacity: 0.4; }
.src { min-height: 38px; }
.second { margin-top: 22px; padding: 0 8px 4px; }
.side-head { padding: 18px 20px 0; }
.work { position: relative; flex: 1; min-width: 0; display: flex; flex-direction: column; }
.tools, .ask, .notice { padding: 10px 18px; }
.tools { border-bottom: 1px solid var(--line); }
.back { gap: 6px; padding: 0 16px 0 12px; }
.tools > input { width: 190px; }
.ask { background: var(--soft); }
.notice { flex: none; }
.canvas { position: relative; flex: 1; min-height: 240px; overflow: hidden; background-image: radial-gradient(var(--line) 1.2px, transparent 1.3px); }
.canvas:focus-visible { outline-offset: -2px; }
.empty { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; padding: 24px; text-align: center; pointer-events: none; }
.legend { position: absolute; left: 18px; right: 18px; bottom: 8px; text-align: center; pointer-events: none; }
.run { padding: 6px 18px 18px; }
.askbar { max-width: 760px; margin: 0 auto; }
.risk-run { justify-content: center; }
.editor-side { width: 380px; flex: none; overflow: auto; border-left: 1px solid var(--line); background: var(--bg); }
.canvas :deep(.vue-flow__edge-path), .canvas :deep(.vue-flow__connection-path) { stroke: var(--mute); stroke-width: 3; stroke-dasharray: 0.1 8; stroke-linecap: round; fill: none; }
.canvas :deep(.picked .vue-flow__edge-path) { stroke: var(--fg); stroke-width: 5; }
.canvas :deep(.running .vue-flow__edge-path) { stroke: var(--blue-dot); animation: flow 0.5s linear infinite; }
@keyframes flow { to { stroke-dashoffset: -8.1; } }
@media (max-width: 1180px) { .editor-side { position: absolute; inset: 0 0 0 auto; z-index: 5; max-width: 100%; } }
@media (max-width: 720px) {
  .studio { flex-direction: column; overflow: auto; }
  .palette { width: auto; border: 0; border-bottom: 1px solid var(--line); display: flex; gap: 4px; padding: 10px; }
  .palette > p { display: none; }
  .title, .item { flex: none; }
  .pick span:last-child { font-size: 13px; }
  .item > .quiet { opacity: 1; }
  .work { flex: none; height: 640px; max-height: 90dvh; }
}
</style>
