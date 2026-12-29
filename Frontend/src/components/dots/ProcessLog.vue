<script setup lang="ts">
/** 逐条过程：时间、谁、做了什么；点开看完整内容。新内容到来时跟到底部，除非用户在往上翻。 */
import { tr, tx } from '../../utils/i18n';
import { nextTick, ref, watch } from 'vue';
import { agentLabel } from '../../utils/agents';
import { brief, clock, type LogEntry } from '../../utils/risk';

const props = defineProps<{ log: LogEntry[]; running: boolean }>();
const box = ref<HTMLElement>();

watch(
  () => props.log.length,
  async () => {
    const el = box.value;
    const following = !el || el.scrollHeight - el.scrollTop - el.clientHeight < 40;
    await nextTick();
    if (following) box.value?.scrollTo?.({ top: box.value.scrollHeight });
  },
);
</script>

<template>
  <ol ref="box" class="log" :aria-label="tx('过程')">
    <li v-for="(l, i) in log" :key="i">
      <time class="mute">{{ clock(l.t_ms) }}</time>
      <details>
        <summary><template v-if="l.agent_label || l.agent">{{ l.agent_label ? tr(l.agent_label) : agentLabel(l.agent) }}{{ tx('，') }}</template>{{ brief(l).title }} <span class="mute">{{ brief(l).text }}</span></summary>
        <p class="mute">{{ tr(l.detail) || tx('没有更多内容') }}</p>
      </details>
    </li>
    <li v-if="running && !log.length" class="mute">{{ tx('等待第一条数据') }}</li>
  </ol>
</template>

<style scoped>
.log { list-style: none; max-height: 300px; overflow: auto; margin-top: 8px; font-size: 13px; }
li { display: flex; gap: 14px; padding: 5px 0; }
time { font-family: var(--serif); font-size: 15px; font-variant-numeric: tabular-nums; }
details { flex: 1; min-width: 0; }
summary { cursor: pointer; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
details p { padding: 4px 0 8px; overflow-wrap: anywhere; white-space: pre-wrap; }
</style>
