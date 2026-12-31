<script setup lang="ts">
/** 一条预警走到了哪一步。每一步只按存下来的记录显示，没做过就写没做。 */
import { tr, tx } from '../../utils/i18n';
import type { FlowStep } from '../../utils/risk';

defineProps<{ steps: FlowStep[] }>();
const DOT = { done: 'on', waiting: '', none: 'off', failed: 'off', dry_run: '' };
</script>

<template>
  <ol class="steps" :aria-label="tx('处理进度')">
    <li v-for="s in steps" :key="s.step" :data-state="s.state" :class="{ todo: s.state === 'none' }">
      <i class="dot" :class="DOT[s.state]" />
      <b>{{ tx(s.step) }}</b>
      <span class="small" :class="s.state === 'failed' ? 'fault' : 'mute'">{{ tr(s.text) }}</span>
      <time v-if="s.at" class="small mute">{{ s.at.slice(5, 16).replace('T', ' ') }}</time>
    </li>
  </ol>
</template>

<style scoped>
.steps { list-style: none; display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 14px; margin: 22px 0; }
li { display: flex; flex-direction: column; gap: 4px; overflow-wrap: anywhere; }
li b { font-weight: 500; }
li.todo b { color: var(--mute); }
@media (max-width: 860px) {
  .steps { grid-template-columns: 1fr; gap: 10px; }
  li { flex-direction: row; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; }
}
</style>
