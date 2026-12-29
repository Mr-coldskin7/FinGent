<script setup lang="ts">
import { computed } from 'vue';
import { Handle, Position } from '@vue-flow/core';
import { agentColor, agentLabel } from '../../utils/agents';
import AgentAvatar from './AgentAvatar.vue';

export interface NodeRun {
  status: 'waiting' | 'running' | 'done' | 'error';
  vote?: string;
}
const props = defineProps<{ id: string; selected?: boolean; run?: NodeRun; missing?: boolean }>();

const VOTES: Record<string, string> = {
  STRONG_BUY: '强烈买入', BUY: '买入', HOLD: '观望', REDUCE: '减仓', SELL: '卖出', STRONG_SELL: '强烈卖出',
};
const mood = computed(() => {
  if (props.missing || props.run?.status === 'error') return 'sad';
  return props.run?.status === 'running' ? 'busy' : props.run?.status === 'done' ? 'happy' : 'idle';
});
const state = computed(() => {
  if (props.missing) return '角色已不存在';
  switch (props.run?.status) {
    case 'waiting': return '等待中';
    case 'running': return '分析中…';
    case 'error': return '未完成';
    case 'done': return VOTES[props.run.vote ?? ''] ?? props.run.vote ?? '已完成';
    default: return '';
  }
});
</script>

<template>
  <div class="node" :class="[run?.status, { selected, missing }]" :style="{ '--tint': agentColor(id) }">
    <Handle type="target" :position="Position.Left" />
    <AgentAvatar :name="id" :size="46" :mood="mood" />
    <div class="text">
      <strong>{{ agentLabel(id) }}</strong>
      <small v-if="state">{{ state }}</small>
    </div>
    <Handle type="source" :position="Position.Right" />
  </div>
</template>

<style scoped>
.node {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  width: 200px;
  min-height: 62px;
  padding: 0.6rem 0.9rem;
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 12px;
  background: #1b1b1f;
  color: #e4e4e7;
}
.node.selected { border-color: var(--tint); box-shadow: 0 0 0 1px var(--tint); }
.node.running { border-color: var(--tint); animation: pulse 1.4s ease-in-out infinite; }
.node.waiting { opacity: 0.55; }
.node.error, .node.missing { border-color: #f87171; }
.text { min-width: 0; display: flex; flex-direction: column; gap: 0.15rem; }
strong { font-size: 0.88rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
small { font-size: 0.74rem; color: rgba(255, 255, 255, 0.6); }
.done small { color: var(--tint); }
.error small, .missing small { color: #f87171; }
.node :deep(.vue-flow__handle) { width: 13px; height: 13px; border-radius: 50%; background: #121214; border: 2px solid var(--tint); }
@keyframes pulse { 50% { box-shadow: 0 0 18px -2px var(--tint); } }
@media (prefers-reduced-motion: reduce) { .node.running { animation: none; } }
</style>
