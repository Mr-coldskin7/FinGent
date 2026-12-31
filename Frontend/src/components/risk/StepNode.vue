<script setup lang="ts">
/** 链路上不是角色也不是数据源的环节，状态来自后端的记录。 */
import { Handle, Position } from '@vue-flow/core';
import { tr, tx } from '../../utils/i18n';
import type { FlowStep } from '../../utils/risk';

defineProps<{ step: FlowStep; running?: boolean }>();
const DOT = { done: 'on', waiting: '', none: 'off', failed: 'off', dry_run: '' };
</script>

<template>
  <div class="step" :data-state="step.state">
    <Handle type="target" :position="Position.Left" />
    <p class="name"><i class="dot" :class="running ? 'run' : DOT[step.state]" /><b>{{ tx(step.step) }}</b></p>
    <p class="small text" :class="step.state === 'failed' ? 'fault' : 'mute'" :title="tr(step.text)">{{ tr(step.text) }}</p>
    <Handle type="source" :position="Position.Right" />
  </div>
</template>

<style scoped>
.step { width: 200px; padding: 12px 16px; border: 1px solid var(--line); border-radius: 16px; background: var(--bg); color: var(--fg); }
.name { display: flex; align-items: center; gap: 9px; }
b { font-weight: 500; }
.text { margin-top: 4px; line-height: 1.4; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
.step :deep(.vue-flow__handle) { opacity: 0; }
</style>
