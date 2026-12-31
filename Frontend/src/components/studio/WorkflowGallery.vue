<script lang="ts">
export type Start = 'blank' | 'chat' | 'risk';
</script>
<script setup lang="ts">
/** Agent 编排的首页：从空白或模板新建，或者打开已有的工作流。 */
import { agentLabel } from '../../utils/agents';
import { tx } from '../../utils/i18n';
import { isSource, type Workflow } from '../../utils/workflow';

defineProps<{ workflows: Workflow[]; notice: string; failed: boolean }>();
const emit = defineEmits<{ open: [w: Workflow]; create: [from: Start] }>();
const STARTS: [Start, string, string][] = [
  ['blank', '空白画布', '自己把角色和数据源拖进来，连成流程'],
  ['chat', '默认分析团队', '几个分析角色各看各的，最后由风控汇总'],
  ['risk', '默认风险会诊', '数据源、角色和分级都摆好，用在风险指挥中心'],
];
/** 缩略图：按画布上的位置等比缩小 */
function mini(w: Workflow) {
  const xs = w.nodes.map((n) => n.x), ys = w.nodes.map((n) => n.y);
  const left = Math.min(...xs), top = Math.min(...ys);
  const scale = Math.min(180 / Math.max(1, Math.max(...xs) - left), 76 / Math.max(1, Math.max(...ys) - top), 0.5);
  const dx = (200 - (Math.max(...xs) - left) * scale) / 2, dy = (96 - (Math.max(...ys) - top) * scale) / 2;
  const at = Object.fromEntries(w.nodes.map((n) => [n.agent, { x: dx + (n.x - left) * scale, y: dy + (n.y - top) * scale }]));
  return { dots: w.nodes.map((n) => ({ ...at[n.agent]!, source: isSource(n.agent) })), lines: w.edges.filter(([a, b]) => at[a] && at[b]).map(([a, b]) => [at[a]!, at[b]!] as const) };
}
const cast = (w: Workflow) => w.nodes.filter((n) => !isSource(n.agent)).map((n) => agentLabel(n.agent).replace(/ ?[（(].*[）)]$/, '')).join(tx('、'));
</script>

<template>
  <div class="view">
    <div class="pad home">
      <section>
        <h2>{{ tx('新建工作流') }}</h2>
        <div class="grid">
          <button v-for="[from, name, about] in STARTS" :key="from" type="button" class="card" :class="{ blank: from === 'blank' }" @click="emit('create', from)">
            <b>{{ tx(name) }}</b><span class="mute">{{ tx(about) }}</span>
          </button>
        </div>
      </section>
      <p v-if="notice" :class="{ fault: failed }" role="status">{{ notice }}</p>
      <section>
        <h2>{{ tx('我的工作流') }}</h2>
        <p v-if="!workflows.length" class="mute">{{ tx('还没有。从上面选一个开始，保存后会出现在这里。') }}</p>
        <div v-else class="grid">
          <button v-for="w in workflows" :key="w.id" type="button" class="card" data-testid="workflow" @click="emit('open', w)">
            <svg viewBox="0 0 200 96" aria-hidden="true">
              <line v-for="([a, b], i) in mini(w).lines" :key="i" :x1="a.x" :y1="a.y" :x2="b.x" :y2="b.y" />
              <circle v-for="(d, i) in mini(w).dots" :key="i" :cx="d.x" :cy="d.y" :r="d.source ? 3 : 5.5" :class="{ source: d.source }" />
            </svg>
            <b>{{ w.name }}</b><span class="small mute">{{ w.mode === 'risk' ? tx('风险会诊') : tx('智能对话') }}{{ tx('，') }}{{ cast(w) }}</span>
          </button>
        </div>
      </section>
    </div>
  </div>
</template>

<style scoped>
.home { display: flex; flex-direction: column; gap: 40px; max-width: 1040px; }
h2 { margin-bottom: 14px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 14px; }
.card { display: flex; flex-direction: column; gap: 6px; min-height: 116px; padding: 20px; border: 1px solid var(--line); border-radius: 18px; text-align: left; line-height: 1.5; overflow-wrap: anywhere; }
.card:hover { border-color: var(--fg); }
.card b { font-size: 17px; font-weight: 500; }
.blank { border-style: dashed; border-color: var(--off); }
svg { width: 100%; height: 96px; margin-bottom: 8px; }
line { stroke: var(--off); stroke-width: 1.5; stroke-dasharray: 0.1 4; stroke-linecap: round; }
circle { fill: var(--fg); }
circle.source { fill: var(--bg); stroke: var(--fg); stroke-width: 1.5; }
</style>
