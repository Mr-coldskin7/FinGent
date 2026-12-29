<script setup lang="ts">
/** 当前页标题、哨兵的真实状态、黑白切换。 */
import { onMounted, onUnmounted, ref } from 'vue';
import { call } from '../utils/studio';
import { theme, toggleTheme } from '../utils/theme';

defineProps<{ title: string }>();
const emit = defineEmits<{ menu: [] }>();

interface Status {
  monitored_symbols: string[];
  alert_counts: { pending?: number };
  recent_runs: { started_at?: string }[];
}
const text = ref('');
const on = ref(false);
let timer: ReturnType<typeof setInterval> | undefined;

async function refresh() {
  try {
    const s = await call<Status>('/sentinel/status');
    const last = s.recent_runs[0]?.started_at;
    const pending = s.alert_counts.pending ?? 0;
    on.value = !!last;
    text.value = [
      `哨兵名单 ${s.monitored_symbols.length} 只`,
      last ? `上次巡检 ${last.slice(5, 16).replace('T', ' ')}` : '还没有巡检过',
      ...(pending ? [`${pending} 条待确认`] : []),
    ].join('，');
  } catch {
    on.value = false;
    text.value = '哨兵状态未知';
  }
}
onMounted(() => {
  void refresh();
  timer = setInterval(refresh, 60_000);
});
onUnmounted(() => clearInterval(timer));
</script>

<template>
  <header>
    <button type="button" class="icon-btn menu" aria-label="打开菜单" @click="emit('menu')">
      <svg class="glyph" viewBox="0 0 24 24"><path d="M4 8h16M4 16h16" /></svg>
    </button>
    <span class="name">{{ title }}</span>
    <slot />
    <span v-if="text" class="push small mute state"><i class="dot" :class="on ? 'on' : 'off'" />{{ text }}</span>
    <button type="button" class="icon-btn" :aria-label="theme === 'dark' ? '切换到白色主题' : '切换到黑色主题'" @click="toggleTheme">
      <svg class="glyph" viewBox="0 0 24 24"><circle cx="12" cy="12" r="8" /><path d="M12 4a8 8 0 0 1 0 16z" fill="currentColor" /></svg>
    </button>
  </header>
</template>

<style scoped>
header { flex: none; display: flex; align-items: center; gap: 8px; min-height: 58px; padding: 0 20px; border-bottom: 1px solid var(--line); }
.name { white-space: nowrap; }
.state { display: flex; align-items: center; gap: 10px; min-width: 0; white-space: nowrap; overflow: hidden; }
.menu { display: none; }
@media (max-width: 720px) {
  header { padding: 0 10px; }
  .menu { display: inline-grid; }
  .state { font-size: 0; gap: 0; }
}
</style>
