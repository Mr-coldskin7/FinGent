<script setup lang="ts">
/** 哨兵的真实状态，每分钟刷新；点开去风险指挥中心。 */
import { tx } from '../utils/i18n';
import { computed, onMounted, onUnmounted, ref } from 'vue';
import { call } from '../utils/studio';

interface Status {
  monitored_symbols: string[];
  alert_counts: { pending?: number };
  recent_runs: { started_at?: string }[];
}
const status = ref<Status | null>(null);
const failed = ref(false);
let timer: ReturnType<typeof setInterval> | undefined;

const last = computed(() => status.value?.recent_runs[0]?.started_at);
const pending = computed(() => status.value?.alert_counts.pending ?? 0);
const title = computed(() => {
  if (failed.value) return tx('哨兵没有连上');
  if (pending.value) return tx('{0} 条预警待确认', pending.value);
  return tx('哨兵盯着 {0} 只股票', status.value?.monitored_symbols.length ?? 0);
});
const detail = computed(() => {
  if (failed.value) return tx('后端没启动或版本太旧');
  return last.value ? tx('上次巡检 {0}', last.value.slice(5, 16).replace('T', ' ')) : tx('还没有巡检过');
});

async function refresh() {
  try {
    status.value = await call<Status>('/sentinel/status');
    failed.value = false;
  } catch {
    failed.value = true;
  }
}
onMounted(() => {
  void refresh();
  timer = setInterval(refresh, 60_000);
});
onUnmounted(() => clearInterval(timer));
</script>

<template>
  <button v-if="status || failed" type="button">
    <i class="dot" :class="!failed && last ? 'on' : 'off'" />
    <span><span class="line">{{ title }}</span><span class="line mute">{{ detail }}</span></span>
  </button>
</template>

<style scoped>
button { display: flex; align-items: baseline; gap: 12px; width: 100%; padding: 8px 12px; border-radius: 10px; font-size: 13px; line-height: 1.5; }
button:hover { background: var(--soft); }
.dot { width: 7px; height: 7px; }
.line { display: block; }
</style>
