<script setup lang="ts">
/** 有符合条件的新消息时，在任何页面都提醒一下；页面在后台时用系统通知。 */
import { computed, onMounted, onUnmounted, watch } from 'vue';
import { tx } from '../utils/i18n';
import { due, loadMessages, markSeen } from '../utils/inbox';
import { opened } from '../utils/risk';

const list = computed(() => due.value.slice(0, 3));
const told = new Set<string>();
watch(due, (now) => {
  const fresh = now.filter((m) => !told.has(m.event.event_id));
  fresh.forEach((m) => told.add(m.event.event_id));
  if (!fresh.length) return;
  if (document.hidden && typeof Notification !== 'undefined' && Notification.permission === 'granted')
    new Notification(tx('{0} 有新消息', fresh[0]!.source), { body: fresh[0]!.title });
});
function look(id: string) {
  markSeen();
  opened.value = id;
}
const poll = () => void loadMessages().catch(() => {});
let timer: ReturnType<typeof setInterval> | undefined;
onMounted(() => {
  poll();
  timer = setInterval(poll, 30_000);
});
onUnmounted(() => clearInterval(timer));
</script>

<template>
  <aside v-if="list.length" class="toast" role="status">
    <div class="flex"><b>{{ tx('收到 {0} 条新消息', due.length) }}</b><button type="button" class="quiet small push" @click="markSeen()">{{ tx('知道了') }}</button></div>
    <button v-for="m in list" :key="m.event.event_id" type="button" class="row" @click="look(m.alert_id!)"><i class="dot on" /><span>{{ m.title }}<span class="small mute">{{ m.source }}</span></span></button>
  </aside>
</template>

<style scoped>
.toast { position: fixed; z-index: 30; right: 22px; bottom: 22px; width: min(360px, calc(100% - 32px)); padding: 16px 18px; border: 1px solid var(--fg); border-radius: 16px; background: var(--bg); }
.row { display: flex; align-items: baseline; gap: 12px; width: 100%; padding: 10px 0 0; text-align: left; line-height: 1.45; }
.row > span { min-width: 0; overflow-wrap: anywhere; }
.row .small { display: block; }
</style>
