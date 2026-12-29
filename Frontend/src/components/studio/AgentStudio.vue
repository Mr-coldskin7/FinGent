<script setup lang="ts">
/** Agent 编排：在画布上连出有向无环图，管理角色，直接运行并看到每个节点的进度。 */
import { computed, nextTick, onActivated, onMounted, ref, watch } from 'vue';
import { VueFlow, useVueFlow, type Connection } from '@vue-flow/core';
import { Background } from '@vue-flow/background';
import '@vue-flow/core/dist/style.css';
import { agentLabel } from '../../utils/agents';
import { friendlyError } from '../../utils/errors';
import { agents, call, loadAgents, loadWorkflows, workflows } from '../../utils/studio';
import { MAX_NODES, arrange, connectError, type Edge, type FlowNode, type Workflow } from '../../utils/workflow';
import AgentAvatar from './AgentAvatar.vue';
import AgentEditor from './AgentEditor.vue';
import AgentNode, { type NodeRun } from './AgentNode.vue';

interface Progress {
  stage: string;
  agents: { name: string; status: 'running' | 'done' | 'error'; vote?: string }[];
}
const props = defineProps<{ loading: boolean; progress: Progress | null }>();
const emit = defineEmits<{
  run: [question: string, flow: { nodes: string[]; edges: Edge[] }];
  'open-chat': [];
}>();

const { fitView, screenToFlowCoordinate, onPaneReady } = useVueFlow('agent-studio');

const id = ref('');
const name = ref('');
const nodes = ref<FlowNode[]>([]);
const edges = ref<Edge[]>([]);
const savedState = ref('');
const picked = ref<{ node?: string; edge?: string }>({});
const editing = ref<{ name: string | null } | null>(null);
const question = ref('');
const notice = ref('');
const failed = ref(false);
const busy = ref(false);
const confirming = ref<'delete' | 'discard' | ''>('');
const pending = ref('');
const runs = ref<Record<string, NodeRun>>({});
const finished = ref(false);
const mine = ref(false);

const names = computed(() => nodes.value.map((n) => n.agent));
const state = computed(() => JSON.stringify([name.value, nodes.value, edges.value]));
const dirty = computed(() => state.value !== savedState.value);
const known = computed(() => new Set(agents.value.map((a) => a.name)));
const missing = computed(() => names.value.filter((n) => !known.value.has(n)));

const flowNodes = computed(() =>
  nodes.value.map((n) => ({ id: n.agent, type: 'agent', position: { x: n.x, y: n.y } })),
);
const edgeId = ([a, b]: Edge) => `${a}>${b}`;
const flowEdges = computed(() =>
  edges.value.map((e) => ({
    id: edgeId(e),
    source: e[0],
    target: e[1],
    markerEnd: 'arrowclosed',
    animated: runs.value[e[1]]?.status === 'running',
    class: picked.value.edge === edgeId(e) ? 'picked' : '',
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
  id.value = w?.id ?? '';
  name.value = w?.name ?? '';
  nodes.value = (w?.nodes ?? []).map((n) => ({ ...n }));
  edges.value = (w?.edges ?? []).map((e) => [...e] as Edge);
  savedState.value = state.value;
  picked.value = {};
  runs.value = {};
  finished.value = false;
  confirming.value = '';
  refit();
}
/** 切换前若有未保存的修改，先让用户确认。 */
function request(target: string) {
  pending.value = target;
  if (dirty.value && nodes.value.length) confirming.value = 'discard';
  else open(workflows.value.find((w) => w.id === target));
}

function add(agent: string, at?: { x: number; y: number }) {
  if (names.value.includes(agent)) return say(`${agentLabel(agent)}已经在画布上了`);
  if (nodes.value.length >= MAX_NODES) return say(`最多 ${MAX_NODES} 个角色`, true);
  const last = nodes.value[nodes.value.length - 1];
  nodes.value.push({ agent, ...(at ?? { x: last?.x ?? 0, y: last ? last.y + 110 : 0 }) });
  say('');
  if (!at) refit();
}
function drop(e: DragEvent) {
  const agent = e.dataTransfer?.getData('application/fingent-agent');
  if (!agent) return;
  const p = screenToFlowCoordinate({ x: e.clientX, y: e.clientY });
  add(agent, { x: p.x - 100, y: p.y - 31 });
}
function connect(c: Connection) {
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
      name: copy ? `${name.value.trim()} 副本`.slice(0, 30) : name.value.trim(),
      nodes: nodes.value,
      edges: edges.value,
    };
    const { workflow } = await call<{ workflow: Workflow }>(
      `/studio/workflows${target ? `/${target}` : ''}`, target ? 'PUT' : 'POST', body,
    );
    id.value = workflow.id;
    name.value = workflow.name;
    savedState.value = state.value;
    await loadWorkflows();
    say('已保存');
  });
const remove = () =>
  attempt(async () => {
    await call(`/studio/workflows/${id.value}`, 'DELETE');
    await loadWorkflows();
    open(workflows.value[0]);
    say('已删除');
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
  if (!question.value.trim() || !nodes.value.length || props.loading) return;
  mine.value = true;
  finished.value = false;
  runs.value = Object.fromEntries(names.value.map((n) => [n, { status: 'waiting' }]));
  say('');
  emit('run', question.value.trim(), { nodes: names.value, edges: edges.value });
}
watch(
  () => props.progress,
  (p) => {
    if (!mine.value || !p) return;
    for (const a of p.agents) runs.value[a.name] = { status: a.status, vote: a.vote };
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
    if (!nodes.value.length) open(workflows.value[0]);
  }),
);
// The side panel changes the canvas width.
watch(() => !!editing.value, refit);
onPaneReady(refit);
onActivated(refit);
</script>

<template>
  <div class="studio">
    <aside class="palette">
      <div class="title"><strong>角色</strong><button type="button" @click="editing = { name: null }">新建</button></div>
      <p class="hint">拖到画布，或点击加入</p>
      <div v-for="a in agents" :key="a.name" class="item" :class="{ used: names.includes(a.name) }">
        <button
          type="button"
          class="plain pick"
          draggable="true"
          :title="a.description"
          :disabled="loading"
          @click="add(a.name)"
          @dragstart="$event.dataTransfer?.setData('application/fingent-agent', a.name)"
        >
          <AgentAvatar :name="a.name" :size="36" /><span>{{ agentLabel(a.name) }}</span>
        </button>
        <button type="button" class="plain" :aria-label="`编辑 ${agentLabel(a.name)}`" @click="editing = { name: a.name }">编辑</button>
      </div>
    </aside>

    <section class="work">
      <div class="bar">
        <select :value="id" aria-label="选择工作流" :disabled="loading" @change="request(($event.target as HTMLSelectElement).value)">
          <option value="">新工作流</option>
          <option v-for="w in workflows" :key="w.id" :value="w.id">{{ w.name }}</option>
        </select>
        <input v-model="name" maxlength="30" placeholder="工作流名称" aria-label="工作流名称" />
        <button type="button" class="primary" :disabled="busy || !name.trim() || !nodes.length || !dirty" @click="save()">保存</button>
        <button v-if="id" type="button" :disabled="busy" @click="save(true)">另存为</button>
        <button type="button" :disabled="!nodes.length || loading" @click="tidy">自动排列</button>
        <button v-if="picked.node || picked.edge" type="button" :disabled="loading" @click="removePicked">移除{{ picked.node ? '角色' : '连线' }}</button>
        <button v-if="id" type="button" :disabled="busy || loading" @click="confirming = 'delete'">删除</button>
        <span v-if="dirty && nodes.length" class="hint">未保存</span>
      </div>
      <div v-if="confirming" class="bar ask" role="alert">
        <span>{{ confirming === 'delete' ? `删除工作流“${name}”？` : '当前修改还没保存，要放弃吗？' }}</span>
        <button v-if="confirming === 'delete'" type="button" class="danger" @click="remove">删除</button>
        <button v-else type="button" class="danger" @click="open(workflows.find((w) => w.id === pending))">放弃修改</button>
        <button type="button" @click="confirming = ''">取消</button>
      </div>
      <p v-if="notice || missing.length" class="notice" :class="{ bad: failed || missing.length }" role="status">
        {{ notice || `有角色已不存在，运行前请移除：${missing.join('、')}` }}
      </p>

      <div class="canvas" tabindex="0" aria-label="工作流画布" @drop.prevent="drop" @dragover.prevent @keydown="onKey">
        <VueFlow
          id="agent-studio"
          :nodes="flowNodes"
          :edges="flowEdges"
          :nodes-draggable="!loading"
          :nodes-connectable="!loading"
          :delete-key-code="null"
          :min-zoom="0.3"
          :max-zoom="1.6"
          :connection-radius="35"
          @connect="connect"
          @node-drag-stop="moved"
          @node-click="picked = { node: $event.node.id }"
          @node-double-click="editing = { name: $event.node.id }"
          @edge-click="picked = { edge: $event.edge.id }"
          @pane-click="picked = {}"
        >
          <Background :gap="22" pattern-color="#34343a" />
          <template #node-agent="{ id: agent }">
            <AgentNode :id="agent" :selected="picked.node === agent" :run="runs[agent]" :missing="agents.length > 0 && !known.has(agent)" />
          </template>
        </VueFlow>
        <p v-if="!nodes.length" class="empty">把左侧的角色拖进来，再从右边的圆点拉线到下一个角色</p>
      </div>
      <p class="hint">连线表示“等它完成，并能看到它的结论”；没有连线的角色同时进行。所有角色都会参与最后的投票。</p>

      <form class="bar" @submit.prevent="run">
        <input v-model="question" class="ask-input" placeholder="输入问题，例如：英伟达现在风险大吗" aria-label="要分析的问题" />
        <button type="submit" class="primary" :disabled="loading || !question.trim() || !nodes.length || missing.length > 0">{{ loading ? '运行中…' : '运行' }}</button>
        <button v-if="finished" type="button" @click="emit('open-chat')">查看结论</button>
      </form>
    </section>

    <aside v-if="editing" class="side">
      <AgentEditor :key="editing.name ?? 'new'" :name="editing.name" @saved="agentSaved" @deleted="agentDeleted" @close="editing = null" />
    </aside>
  </div>
</template>

<style scoped>
.studio { flex: 1; min-height: 0; display: flex; color: #e4e4e7; font-size: 0.86rem; }
.palette { width: 230px; flex-shrink: 0; padding: 1rem 0.75rem; overflow: auto; border-right: 1px solid rgba(255, 255, 255, 0.08); }
.side { width: 340px; flex-shrink: 0; overflow: auto; border-left: 1px solid rgba(255, 255, 255, 0.08); }
.work { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 0.6rem; padding: 0.9rem; }
.title, .bar, .item { display: flex; align-items: center; gap: 0.5rem; }
.title { justify-content: space-between; }
.bar { flex-wrap: wrap; }
.item { padding: 0.15rem 0; }
.pick { flex: 1; min-width: 0; display: flex; align-items: center; gap: 0.55rem; padding: 0.25rem; cursor: grab; text-align: left; }
.pick span:last-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.used .pick { opacity: 0.45; }
.canvas { position: relative; flex: 1; min-height: 260px; border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; overflow: hidden; background: #151517; }
.canvas:focus-visible { outline: 2px solid #fbbf24; }
.empty { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; pointer-events: none; color: rgba(255, 255, 255, 0.45); }
.hint { font-size: 0.76rem; color: rgba(255, 255, 255, 0.45); }
.notice { color: rgba(255, 255, 255, 0.75); }
.bad { color: #f87171; }
.ask-input { flex: 1; min-width: 200px; }
.bar input, select { padding: 0.45rem 0.65rem; border: 1px solid rgba(255, 255, 255, 0.15); border-radius: 7px; background: #1b1b1f; color: inherit; font: inherit; }
.studio :deep(button) {
  padding: 0.42rem 0.8rem; border: 1px solid rgba(255, 255, 255, 0.16); border-radius: 7px;
  background: #1f1f24; color: inherit; font: inherit; cursor: pointer; white-space: nowrap;
}
.studio :deep(button.plain) { border: 0; background: none; padding: 0.25rem 0.35rem; }
.studio :deep(button.primary) { background: #fbbf24; border-color: #fbbf24; color: #1a1405; }
.studio :deep(button.danger) { border-color: #f87171; color: #f87171; }
.studio :deep(button:disabled) { opacity: 0.4; cursor: not-allowed; }
.studio :deep(button:focus-visible) { outline: 2px solid #fbbf24; outline-offset: 1px; }
.canvas :deep(.vue-flow__edge-path) { stroke: #71717a; stroke-width: 2; }
.canvas :deep(.picked .vue-flow__edge-path), .canvas :deep(.animated .vue-flow__edge-path) { stroke: #fbbf24; }
</style>
