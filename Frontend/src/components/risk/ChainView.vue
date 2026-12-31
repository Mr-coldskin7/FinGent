<script setup lang="ts">
/** 一条预警的链路：预警 → 数据源 → 角色 → 分级 → 人工确认和推送。和 Agent 编排用同一套节点，这里只看不改。 */
import { computed, nextTick, onActivated, watch } from 'vue';
import { VueFlow, useVueFlow } from '@vue-flow/core';
import '@vue-flow/core/dist/style.css';
import { tx } from '../../utils/i18n';
import { askPush } from '../../utils/push';
import type { FlowStep, Material } from '../../utils/risk';
import { SOURCES, arrange, isSource, kindOf, sourceId, stepEdges, stepPlaces, type Edge, type Graph } from '../../utils/workflow';
import AgentNode, { type NodeRun } from '../studio/AgentNode.vue';
import SourceNode from '../studio/SourceNode.vue';
import AlertFlow from './AlertFlow.vue';
import StepNode from './StepNode.vue';

const props = defineProps<{
  steps: FlowStep[];
  graph: Graph;
  /** null = 还不知道 */
  materials: Material[] | null;
  runs: Record<string, NodeRun>;
  running?: boolean;
  kind: string;
}>();
const emit = defineEmits<{ pick: [kind: string]; rules: [] }>();

const { fitView, onPaneReady } = useVueFlow('risk-chain');
const refit = () => nextTick(() => setTimeout(() => fitView({ padding: 0.06, maxZoom: 1 }), 30));
const count = (kind: string) => props.materials?.filter((m) => m.kind === kind).length ?? 0;
const step = (name: string): FlowStep => props.steps.find((s) => s.step === name) ?? { step: name, state: 'none', text: '', at: null };

/** 只画有记录的数据源的连线：没有记录就没有内容流向角色 */
const chain = computed(() => {
  const roles = props.graph.nodes;
  const kinds = Object.keys(SOURCES);
  const all: Edge[] = kinds.flatMap((k) =>
    roles.filter((r) => !props.graph.inputs || props.graph.inputs.some(([a, b]) => a === k && b === r)).map((r): Edge => [sourceId(k), r]));
  const placed = arrange([...kinds.map(sourceId), ...roles].map((agent) => ({ agent, x: 0, y: 0 })), [...all, ...props.graph.edges]);
  return { placed, links: [...all.filter(([a]) => count(kindOf(a)) > 0), ...props.graph.edges] };
});
const nodes = computed(() => {
  const { placed } = chain.value;
  return [
    ...stepPlaces(placed).map(({ step: id, x, y }) => ({ id, type: 'step', position: { x, y } })),
    ...placed.map((n) => ({ id: n.agent, type: isSource(n.agent) ? 'source' : 'agent', position: { x: n.x, y: n.y } })),
  ];
});
const edges = computed(() => {
  const { links } = chain.value;
  const used = [...new Set(links.map(([a]) => a).filter(isSource)), ...props.graph.nodes];
  return [...links, ...stepEdges(used, props.graph.edges)].map(([source, target]) => ({
    id: `${source}>${target}`, source, target,
    class: { running: props.running && (props.runs[target]?.status === 'running' || (target === '分级' && props.runs[source]?.status === 'done')) },
  }));
});
const note = (kind: string) => (props.materials ? (count(kind) ? tx('{0} 条', count(kind)) : tx('无记录')) : '…');
function click(id: string) {
  if (id === '分级') emit('rules');
  if (id === '推送') askPush.value = true;
  else if (isSource(id)) emit('pick', props.kind === kindOf(id) ? '' : kindOf(id));
}

onPaneReady(refit);
onActivated(refit);
watch(() => props.graph.nodes.join() + props.graph.edges.length, refit);
</script>

<template>
  <div class="chain" :aria-label="tx('处理链路')">
    <VueFlow
      id="risk-chain" :nodes="nodes" :edges="edges" :nodes-connectable="false" :delete-key-code="null" :min-zoom="0.3" :max-zoom="1.4"
      :zoom-on-scroll="false" :prevent-scrolling="false" @node-click="click($event.node.id)"
    >
      <template #node-step="{ id }"><StepNode :step="step(id)" :running="running && id === '分级' && graph.nodes.every((n) => runs[n]?.status === 'done')" /></template>
      <template #node-source="{ id }"><SourceNode :id="id" :selected="kind === kindOf(id)" :note="note(kindOf(id))" :empty="!!materials && !count(kindOf(id))" /></template>
      <template #node-agent="{ id }"><AgentNode :id="id" :run="runs[id]" /></template>
    </VueFlow>
  </div>
  <AlertFlow class="narrow" :steps="steps" />
</template>

<style scoped>
.chain { height: clamp(320px, 46vh, 520px); border: 1px solid var(--line); border-radius: 18px; overflow: hidden; background-image: radial-gradient(var(--line) 1.2px, transparent 1.3px); background-size: 22px 22px; }
.chain :deep(.vue-flow__edge-path) { stroke: var(--off); stroke-width: 3; stroke-dasharray: 0.1 8; stroke-linecap: round; fill: none; }
.chain :deep(.running .vue-flow__edge-path) { stroke: var(--blue-dot); animation: flow 0.5s linear infinite; }
@keyframes flow { to { stroke-dashoffset: -8.1; } }
.narrow { display: none; }
@media (max-width: 860px) {
  .chain { display: none; }
  .narrow { display: grid; }
}
</style>
