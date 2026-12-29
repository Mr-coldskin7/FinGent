<script setup lang="ts">
/** Agent 编排：在画布上连出有向无环图，管理角色，直接运行并看到每个节点的进度。 */
import { tx } from '../../utils/i18n';
import { computed, nextTick, onActivated, onMounted, ref, watch } from 'vue';
import { VueFlow, useVueFlow, type Connection } from '@vue-flow/core';
import '@vue-flow/core/dist/style.css';
import { agentLabel } from '../../utils/agents';
import type { ChatProgress } from '../../utils/chat';
import { friendlyError } from '../../utils/errors';
import { agents, call, loadAgents, loadWorkflows, workflows } from '../../utils/studio';
import { MAX_NODES, arrange, connectError, type Edge, type FlowNode, type Workflow } from '../../utils/workflow';
import AgentAvatar from './AgentAvatar.vue';
import AgentEditor from './AgentEditor.vue';
import AgentNode, { type NodeRun } from './AgentNode.vue';

const props = defineProps<{ loading: boolean; progress: ChatProgress | null }>();
const emit = defineEmits<{
  run: [question: string, flow: { nodes: string[]; edges: Edge[] }];
  'open-chat': [];
}>();

const { fitView, screenToFlowCoordinate, onPaneReady, viewport } = useVueFlow('agent-studio');
/** 画布背景的圆点跟着缩放和平移走 */
const grid = computed(() => {
  const { x, y, zoom } = viewport.value;
  return { backgroundSize: `${22 * zoom}px ${22 * zoom}px`, backgroundPosition: `${x}px ${y}px` };
});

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
  if (names.value.includes(agent)) return say(tx('{0}已经在画布上了', agentLabel(agent)));
  if (nodes.value.length >= MAX_NODES) return say(tx('最多 {0} 个角色', MAX_NODES), true);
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
    open(workflows.value[0]);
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
      <div class="title"><h3>{{ tx('角色') }}</h3><button type="button" class="quiet small" @click="editing = { name: null }">{{ tx('新建') }}</button></div>
      <p class="small mute">{{ tx('拖到画布，或点击加入') }}</p>
      <div v-for="a in agents" :key="a.name" class="item" :class="{ used: names.includes(a.name) }">
        <button
          type="button" class="pick" draggable="true" :title="a.description" :disabled="loading" @click="add(a.name)"
          @dragstart="$event.dataTransfer?.setData('application/fingent-agent', a.name)"
        ><AgentAvatar :name="a.name" :size="46" /><span>{{ agentLabel(a.name) }}</span></button>
        <button type="button" class="quiet small" :aria-label="tx('编辑 {0}', agentLabel(a.name))" @click="editing = { name: a.name }">{{ tx('编辑') }}</button>
      </div>
    </aside>

    <section class="work">
      <div class="flex tools">
        <select class="field" :value="id" :aria-label="tx('选择工作流')" :disabled="loading" @change="request(($event.target as HTMLSelectElement).value)">
          <option value="">{{ tx('新工作流') }}</option>
          <option v-for="w in workflows" :key="w.id" :value="w.id">{{ w.name }}</option>
        </select>
        <input v-model="name" class="field" maxlength="30" :placeholder="tx('给工作流起个名字')" :aria-label="tx('工作流名称')" />
        <button type="button" class="btn" :disabled="busy || !name.trim() || !nodes.length || !dirty" @click="save()">{{ tx('保存') }}</button>
        <span v-if="dirty && nodes.length" class="small mute">{{ name.trim() ? tx('未保存') : tx('起个名字就能保存') }}</span>
        <span class="flex push">
          <button v-if="picked.node || picked.edge" type="button" class="btn slim" :disabled="loading" @click="removePicked">{{ tx('移除{0}', picked.node ? tx('角色') : tx('连线')) }}</button>
          <button type="button" class="quiet small" :disabled="!nodes.length || loading" @click="tidy">{{ tx('自动排列') }}</button>
          <button v-if="id" type="button" class="quiet small" :disabled="busy" @click="save(true)">{{ tx('另存为') }}</button>
          <button v-if="id" type="button" class="quiet small" :disabled="busy || loading" @click="confirming = 'delete'">{{ tx('删除') }}</button>
        </span>
      </div>
      <div v-if="confirming" class="flex ask" role="alert">
        <span>{{ confirming === 'delete' ? tx('删除工作流“{0}”？', name) : tx('当前修改还没保存，要放弃吗？') }}</span>
        <button v-if="confirming === 'delete'" type="button" class="btn slim" @click="remove">{{ tx('删除') }}</button>
        <button v-else type="button" class="btn slim" @click="open(workflows.find((w) => w.id === pending))">{{ tx('放弃修改') }}</button>
        <button type="button" class="quiet small" @click="confirming = ''">{{ tx('取消') }}</button>
      </div>
      <p v-if="notice || missing.length" class="notice" :class="{ fault: failed || missing.length }" role="status">
        {{ notice || tx('有角色已不存在，运行前请移除：{0}', missing.join(tx('、'))) }}
      </p>

      <div class="canvas" tabindex="0" :aria-label="tx('工作流画布')" :style="grid" @drop.prevent="drop" @dragover.prevent @keydown="onKey">
        <VueFlow
          id="agent-studio" :nodes="flowNodes" :edges="flowEdges" :nodes-draggable="!loading" :nodes-connectable="!loading"
          :delete-key-code="null" :min-zoom="0.3" :max-zoom="1.6" :connection-radius="35"
          @connect="connect" @node-drag-stop="moved" @node-click="picked = { node: $event.node.id }"
          @node-double-click="editing = { name: $event.node.id }" @edge-click="picked = { edge: $event.edge.id }" @pane-click="picked = {}"
        >
          <template #node-agent="{ id: agent }">
            <AgentNode :id="agent" :selected="picked.node === agent" :run="runs[agent]" :missing="agents.length > 0 && !known.has(agent)" />
          </template>
        </VueFlow>
        <p v-if="!nodes.length" class="empty mute">{{ tx('把左边的角色拖进来，再从右侧的圆点拉线到下一个角色') }}</p>
        <p v-else class="legend small mute">{{ tx('连线表示后一个角色等前一个完成，并能看到它的结论。没有连线的同时进行，最后一起投票。') }}</p>
      </div>

      <form class="run" @submit.prevent="run">
        <div class="askbar">
          <input v-model="question" :placeholder="tx('输入问题，例如：英伟达现在风险大吗')" :aria-label="tx('要分析的问题')" />
          <button v-if="finished" type="button" class="btn" @click="emit('open-chat')">{{ tx('查看结论') }}</button>
          <button type="submit" class="btn main" :disabled="loading || !question.trim() || !nodes.length || missing.length > 0">{{ loading ? tx('运行中') : tx('运行') }}</button>
        </div>
      </form>
    </section>

    <aside v-if="editing" class="editor-side">
      <AgentEditor :key="editing.name ?? 'new'" :name="editing.name" @saved="agentSaved" @deleted="agentDeleted" @close="editing = null" />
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
.work { position: relative; flex: 1; min-width: 0; display: flex; flex-direction: column; }
.tools, .ask, .notice { padding: 10px 18px; }
.tools { border-bottom: 1px solid var(--line); }
.tools select { width: 170px; } .tools input { width: 190px; }
.ask { background: var(--soft); }
.notice { flex: none; }
.canvas { position: relative; flex: 1; min-height: 240px; overflow: hidden; background-image: radial-gradient(var(--line) 1.2px, transparent 1.3px); }
.canvas:focus-visible { outline-offset: -2px; }
.empty { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; padding: 24px; text-align: center; pointer-events: none; }
.legend { position: absolute; left: 18px; right: 18px; bottom: 8px; text-align: center; pointer-events: none; }
.run { padding: 6px 18px 18px; }
.askbar { max-width: 760px; margin: 0 auto; }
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
