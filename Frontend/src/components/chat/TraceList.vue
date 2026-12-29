<script setup lang="ts">
/** 分析过程：默认收起，展开后逐条看查了什么、拿到什么。 */
import { tr, tx } from '../../utils/i18n';
import { agentLabel } from '../../utils/agents';
import type { TraceStep } from '../../utils/chat';

defineProps<{ steps: TraceStep[] }>();
</script>

<template>
  <details v-if="steps.length" class="trace">
    <summary class="mute small">{{ tx('分析过程，{0} 步', steps.length) }}</summary>
    <ol>
      <li v-for="(s, i) in steps" :key="i">
        <i class="dot on" />
        <div>
          <p><span v-if="s.agent" class="mute">{{ agentLabel(s.agent) }}{{ tx('，') }}</span>{{ tr(s.title) }}</p>
          <p v-if="s.text" class="mute">{{ tr(s.text) }}</p>
          <pre v-if="s.detail">{{ tr(s.detail) }}</pre>
        </div>
      </li>
    </ol>
  </details>
</template>

<style scoped>
.trace { margin-top: 18px; }
summary { cursor: pointer; }
ol { list-style: none; margin-top: 12px; font-size: 13px; }
li { position: relative; display: flex; gap: 14px; padding-bottom: 14px; }
li .dot { margin-top: 6px; }
li:not(:last-child)::before { content: ""; position: absolute; left: 3.5px; top: 20px; bottom: -2px; border-left: 2px dotted var(--off); }
li > div { min-width: 0; overflow-wrap: anywhere; }
pre { margin-top: 4px; max-height: 180px; overflow: auto; padding: 10px 12px; border-radius: 10px; background: var(--soft); font: 12px/1.6 ui-monospace, Menlo, monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
</style>
