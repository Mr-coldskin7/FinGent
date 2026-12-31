<script setup lang="ts">
/** 画布上的数据源：只有输出，没有投票。 */
import { Handle, Position } from '@vue-flow/core';
import { tx } from '../../utils/i18n';
import { SOURCES, kindOf } from '../../utils/workflow';

defineProps<{ id: string; selected?: boolean; note?: string; empty?: boolean }>();
</script>

<template>
  <div class="data" :class="{ selected, empty }" :title="tx(SOURCES[kindOf(id)]?.about ?? '')">
    <Handle type="target" :position="Position.Left" :connectable="false" class="hidden" />
    <i class="dot" :class="empty ? 'off' : 'on'" />
    <b>{{ tx(SOURCES[kindOf(id)]?.label ?? '') }}</b>
    <span v-if="note" class="small mute">{{ note }}</span>
    <Handle type="source" :position="Position.Right" />
  </div>
</template>

<style scoped>
.data { display: flex; align-items: center; gap: 10px; width: 200px; min-height: 50px; padding: 8px 16px; border: 1px solid var(--line); border-radius: 25px; background: var(--soft); color: var(--fg); }
.data:hover, .data.selected { border-color: var(--fg); }
.empty { background: var(--bg); color: var(--mute); border-style: dashed; }
b { font-weight: 500; }
.small { margin-left: auto; white-space: nowrap; }
.data :deep(.vue-flow__handle) { width: 13px; height: 13px; border-radius: 50%; background: var(--bg); border: 2px solid var(--fg); }
.empty :deep(.vue-flow__handle) { border-color: var(--off); }
.data :deep(.hidden) { opacity: 0; pointer-events: none; }
</style>
