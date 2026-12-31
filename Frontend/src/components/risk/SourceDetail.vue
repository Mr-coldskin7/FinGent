<script setup lang="ts">
/** 一个已接入的来源：状态、设置，以及它送来的消息。 */
import { computed, onMounted, onUnmounted, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { tr, tx } from '../../utils/i18n';
import { isNew, loadMessages, loadSources, markSeen, messages, sourceRule, sourceStatus, sources, type Message, type Source } from '../../utils/inbox';
import { opened, requested } from '../../utils/risk';
import { call } from '../../utils/studio';
import InboxAddress from './InboxAddress.vue';
import SourceForm from './SourceForm.vue';

const props = defineProps<{ id: string }>();
const emit = defineEmits<{ gone: [] }>();
const editing = ref('');
const fresh = ref<{ id: string; key: string } | null>(null);
const loading = ref(true);
const error = ref('');
const notice = ref('');
const busy = ref('');
/** 打开时哪些是新的；看过之后仍然标着，直到离开 */
const unseen = ref(new Set<string>());

const source = computed(() => sources.value.find((s) => s.id === props.id));
const shown = computed(() => messages.value.filter((m) => m.source_id === props.id));
const time = (iso: string | null) => (iso ? iso.slice(5, 16).replace('T', ' ') : '');
async function refresh() {
  await Promise.all([loadMessages(), loadSources()]);
  unseen.value = new Set([...unseen.value, ...messages.value.filter(isNew).map((m) => m.event.event_id)]);
  markSeen();
}
async function attempt(what: string, work: () => Promise<void>) {
  busy.value = what;
  error.value = '';
  notice.value = '';
  try {
    await work();
  } catch (e) {
    error.value = tr(friendlyError(e));
  } finally {
    busy.value = '';
  }
}
const check = (s: Source) => attempt('check', async () => {
  try {
    const { new_alerts } = await call<{ new_alerts: number }>(`/rss/sources/${s.id}/check`, 'POST');
    notice.value = new_alerts ? tx('发现 {0} 条新预警。', new_alerts) : tx('已检查，没有新的命中内容。');
  } finally {
    await refresh();
  }
});
const pause = (s: Source) => attempt('pause', async () => {
  await call(`/rss/sources/${s.id}`, 'PATCH', { paused: !s.paused });
  await loadSources();
});
const renew = (s: Source) => {
  if (!confirm(tx('更换「{0}」的地址？旧地址会立刻失效。', s.name))) return;
  void attempt('key', async () => void (fresh.value = { id: s.id, key: (await call<{ key: string }>(`/rss/inboxes/${s.id}/key`, 'POST')).key }));
};
const remove = (s: Source) => {
  if (!confirm(tx('删除「{0}」？已产生的预警会保留。', s.name))) return;
  void attempt('remove', async () => {
    await call(`/rss/sources/${s.id}`, 'DELETE');
    await refresh();
    emit('gone');
  });
};
async function changed() {
  editing.value = '';
  await attempt('', refresh);
}
const consult = (m: Message) => (requested.value = { event: m.event as unknown as Record<string, unknown>, title: m.title });

let timer: ReturnType<typeof setInterval> | undefined;
onMounted(async () => {
  timer = setInterval(() => void refresh().catch(() => {}), 10_000);
  await attempt('', refresh);
  loading.value = false;
});
onUnmounted(() => clearInterval(timer));
</script>

<template>
    <div class="list">
      <section v-if="source" class="about">
        <p class="flex"><i class="dot" :class="source.paused ? 'off' : source.last_error ? '' : 'on'" /><span class="mute">{{ source.kind === 'inbox' ? tx('内部系统') : tx('订阅') }}{{ tx('，') }}{{ sourceStatus(source) }}</span></p>
        <p class="small">{{ sourceRule(source) }}<template v-if="source.symbols.length">{{ tx('；关联 {0}', source.symbols.join(tx('、'))) }}</template><template v-if="source.push">{{ tx('；会推送') }}</template></p>
        <p v-if="source.url" class="small mute url">{{ source.url }}</p>
        <p v-if="source.kind === 'feed'" class="small mute">{{ source.last_checked_at ? tx('上次检查 {0}', time(source.last_checked_at)) : tx('还没有检查过') }}<template v-if="source.last_error">{{ tx('，') }}{{ tr(source.last_error) }}</template></p>
        <div class="flex small acts">
          <button v-if="source.kind === 'feed'" type="button" class="quiet" :disabled="!!busy" @click="check(source)">{{ busy === 'check' ? tx('请稍候') : tx('立即检查') }}</button>
          <button v-else type="button" class="quiet" :disabled="!!busy" @click="renew(source)">{{ tx('更换地址') }}</button>
          <button type="button" class="quiet" @click="editing = editing ? '' : source.id">{{ tx('修改') }}</button>
          <button type="button" class="quiet" :disabled="!!busy" @click="pause(source)">{{ source.paused ? tx('继续接收') : tx('暂停') }}</button>
          <button type="button" class="quiet" :disabled="!!busy" @click="remove(source)">{{ tx('删除') }}</button>
        </div>
        <InboxAddress v-if="fresh?.id === source.id" :source="source" :address="fresh.key" />
        <SourceForm v-if="editing === source.id" :key="source.id" :kind="source.kind" :source="source" @saved="changed" @cancel="editing = ''" />
      </section>

      <p v-if="error" class="fault" role="alert">{{ error }}</p>
      <p v-if="notice" role="status">{{ notice }}</p>
      <p v-if="loading" class="flex mute" role="status"><i class="dot run" />{{ tx('加载中') }}</p>
      <p v-else-if="!shown.length && !error" class="mute">{{ tx('还没有收到消息') }}</p>
      <article v-for="m in shown" :key="m.event.event_id" data-testid="message">
        <i class="dot" :class="unseen.has(m.event.event_id) ? 'run' : m.alert_id ? 'on' : 'off'" />
        <div class="grow">
          <a v-if="m.url" :href="m.url" target="_blank" rel="noopener noreferrer">{{ m.title }}</a><b v-else>{{ m.title }}</b>
          <p v-if="m.summary && m.summary !== m.title" class="small text">{{ m.summary }}</p>
          <p class="small mute">{{ time(m.published_at) }}{{ tx('，') }}{{ m.alert_id ? tx('已生成预警') : m.matched ? tx('接入前就有的内容，没有预警') : tx('没有命中条件，只收下') }}<template v-if="m.words.length">{{ tx('，命中 {0}', m.words.slice(0, 4).join(tx('、'))) }}</template></p>
        </div>
        <button v-if="m.alert_id" type="button" class="btn slim" @click="opened = m.alert_id">{{ tx('查看预警') }}</button>
        <button v-else type="button" class="btn slim" @click="consult(m)">{{ tx('发起会诊') }}</button>
      </article>
    </div>
</template>

<style scoped>
.list { display: flex; flex-direction: column; gap: 12px; }
.about { display: flex; flex-direction: column; gap: 6px; padding-bottom: 16px; border-bottom: 1px solid var(--line); }
.about > :is(form, .address) { margin-top: 14px; }
.grow { flex: 1; min-width: 0; overflow-wrap: anywhere; }
.url { overflow-wrap: anywhere; }
.acts { gap: 4px 18px; }
.acts button { min-height: 36px; }
article { display: flex; align-items: baseline; gap: 14px; padding: 12px 0; border-bottom: 1px solid var(--line); }
article b { font-weight: 500; }
.text { display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; margin: 2px 0; }
@media (max-width: 720px) { article { flex-wrap: wrap; } article .grow { flex-basis: 80%; } }
</style>
