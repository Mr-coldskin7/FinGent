<script setup lang="ts">
/** 官网的“导入信息源”：选每天定时读取的官方公告，或粘贴自己的消息。只留在页面里。 */
import { computed, onMounted, ref, shallowRef } from 'vue';
import { lang } from '../utils/i18n';
import type { Text } from './content';
import { addSource } from './review-tape';

const emit = defineEmits<{ close: []; added: [] }>();
const t = (text: Text) => text[lang.value === 'en' ? 1 : 0];
interface Feed { name_zh: string; name_en: string; ok: boolean; items: { title: string; url: string; published_at: string }[] }
const PER_FEED = 3, MOST = 5, LONGEST = 500;
const OFFICIAL: Text = [`定时巡检读到的真实公告，加入最新 ${PER_FEED} 条。`, `Real announcements read by our scheduled patrol. Adds the latest ${PER_FEED}.`];
const EACH: Text = [`消息，一行一条，最多 ${MOST} 条`, `Messages, one per line, up to ${MOST}`];
const CUT: Text = [`只会加入前 ${MOST} 条。`, `Only the first ${MOST} will be added.`];
const feeds = shallowRef<Feed[]>([]);
const name = ref('');
const symbol = ref('');
const text = ref('');
const dialog = ref<HTMLDialogElement>();
const lines = computed(() => text.value.split('\n').map((l) => l.trim()).filter(Boolean));
const safe = (url: string) => (/^https?:\/\//.test(url) ? url : '');
const today = () => new Intl.DateTimeFormat('sv-SE', { timeZone: 'Asia/Shanghai', dateStyle: 'short' }).format(new Date());

function done() {
  emit('added');
  dialog.value?.close();
}
function take(f: Feed) {
  addSource(t([f.name_zh, f.name_en]), f.items.slice(0, PER_FEED).map((i) => ({ title: i.title, url: safe(i.url), date: i.published_at.slice(0, 10) })));
  done();
}
function paste() {
  if (!lines.value.length) return;
  addSource(name.value.trim() || t(['我的消息', 'My messages']), lines.value.slice(0, MOST).map((l) => ({ title: l.slice(0, LONGEST), date: today(), symbol: symbol.value })));
  done();
}
onMounted(async () => {
  dialog.value?.showModal();
  try {
    const r = await fetch('./rss.json');
    const body = r.ok ? ((await r.json()) as { feeds?: Feed[] }) : {};
    feeds.value = (body.feeds ?? []).filter((f) => f.ok && f.items?.length);
  } catch {
    feeds.value = []; // pasting still works
  }
});
</script>

<template>
  <dialog ref="dialog" :aria-label="t(['导入信息源', 'Add a source'])" @close="emit('close')" @click.self="dialog?.close()">
    <form class="body" @submit.prevent="paste">
      <header class="flex"><h2>{{ t(['导入信息源', 'Add a source']) }}</h2><button type="button" class="quiet push" @click="dialog?.close()">{{ t(['关闭', 'Close']) }}</button></header>
      <section v-if="feeds.length">
        <h3>{{ t(['官方公告', 'Official announcements']) }}</h3>
        <p class="small mute">{{ t(OFFICIAL) }}</p>
        <div class="flex picks"><button v-for="f in feeds" :key="f.name_zh" type="button" class="btn slim" @click="take(f)">{{ t([f.name_zh, f.name_en]) }}</button></div>
      </section>
      <section>
        <h3>{{ t(['粘贴自己的消息', 'Paste your own']) }}</h3>
        <label class="small mute">{{ t(['信息源名字', 'Source name']) }}<input v-model="name" class="field" maxlength="20" :placeholder="t(['我的消息', 'My messages'])" /></label>
        <label class="small mute">{{ t(['股票代码（可选，填了会合并成同一件事）', 'Ticker (optional; joins the messages into one matter)']) }}<input v-model="symbol" class="field" maxlength="12" pattern="[A-Za-z0-9.\-]*" placeholder="SIVB" /></label>
        <label class="small mute">{{ t(EACH) }}<textarea v-model="text" class="field" rows="5" :maxlength="MOST * LONGEST" required /></label>
        <p v-if="lines.length > MOST" class="small fault" role="alert">{{ t(CUT) }}</p>
        <p class="small mute">{{ t(['审查时，这些内容会经过我们的转发程序发给 Cloudflare 上的开源模型。不要粘贴客户资料或机密内容。', 'During a review this text goes through our relay to an open model on Cloudflare. Do not paste customer data or anything confidential.']) }}</p>
        <button type="submit" class="btn main" :disabled="!lines.length">{{ t(['加入', 'Add']) }}</button>
      </section>
    </form>
  </dialog>
</template>

<style scoped>
dialog { width: min(640px, calc(100% - 32px)); max-height: 90dvh; margin: auto; overflow: auto; padding: 0; border: 1px solid var(--line); border-radius: 18px; background: var(--bg); color: var(--fg); }
dialog::backdrop { background: rgba(0, 0, 0, 0.6); }
.body { display: flex; flex-direction: column; gap: 24px; padding: 26px; }
section { display: flex; flex-direction: column; gap: 12px; }
.picks { flex-wrap: wrap; gap: 8px; }
label .field { display: block; width: 100%; margin-top: 4px; color: var(--fg); }
textarea { line-height: 1.6; resize: vertical; }
section > button { align-self: flex-start; }
</style>
