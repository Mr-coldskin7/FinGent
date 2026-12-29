<script setup lang="ts">
import { tx } from '../../utils/i18n';
import { computed } from 'vue';
import { Handle, Position } from '@vue-flow/core';
import { agentLabel } from '../../utils/agents';
import { voteLabel } from '../../utils/chat';
import AgentAvatar from './AgentAvatar.vue';

export interface NodeRun {
  status: 'waiting' | 'running' | 'done' | 'error';
  vote?: string;
  doing?: string;
}
const props = defineProps<{ id: string; selected?: boolean; run?: NodeRun; missing?: boolean }>();

const mood = computed(() => {
  if (props.missing || props.run?.status === 'error') return 'sad';
  return props.run?.status === 'running' ? 'busy' : props.run?.status === 'done' ? 'happy' : 'idle';
});
const state = computed(() => {
  if (props.missing) return tx('角色已不存在');
  switch (props.run?.status) {
    case 'waiting': return tx('等待中');
    case 'running': return props.run.doing || tx('正在分析');
    case 'error': return tx('未完成');
    case 'done': return voteLabel(props.run.vote) || tx('已完成');
    default: return '';
  }
});
const DOT = { waiting: 'off', running: 'run', done: 'on', error: '' };
</script>

<template>
  <div class="node" :class="[run?.status, { selected, missing }]">
    <Handle type="target" :position="Position.Left" />
    <AgentAvatar :name="id" :size="60" :mood="mood" />
    <div class="text">
      <b>{{ agentLabel(id) }}</b>
      <span v-if="state" class="small mute"><i v-if="run" class="dot" :class="DOT[run.status]" /><span class="line" :title="state">{{ state }}</span></span>
    </div>
    <Handle type="source" :position="Position.Right" />
  </div>
</template>

<style scoped>
.node { display: flex; align-items: center; gap: 10px; width: 200px; min-height: 78px; padding: 8px 14px 8px 10px; border: 1px solid var(--line); border-radius: 16px; background: var(--bg); color: var(--fg); }
.node:hover, .node.selected { border-color: var(--fg); }
.node.running { border-color: var(--blue-dot); }
.node.waiting .text { color: var(--mute); }
.node.missing { border-style: dashed; }
.text { min-width: 0; line-height: 1.35; }
b { display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; font-weight: 500; }
.line { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.text > span { display: flex; align-items: center; gap: 7px; margin-top: 2px; }
.node :deep(.vue-flow__handle) { width: 13px; height: 13px; border-radius: 50%; background: var(--bg); border: 2px solid var(--fg); }
.node :deep(.vue-flow__handle:hover) { background: var(--fg); }
</style>
