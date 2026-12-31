<script setup lang="ts">
/** 接入或修改一个消息来源：订阅链接，或者给内部系统用的接收地址。 */
import { computed, reactive, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { lang, tr, tx } from '../../utils/i18n';
import { MODES, sources, suggested, type Mode, type Source } from '../../utils/inbox';
import { call } from '../../utils/studio';
import PushHint from '../PushHint.vue';

const props = defineProps<{ kind: 'feed' | 'inbox'; source?: Source }>();
const emit = defineEmits<{ saved: [source: Source, key: string]; cancel: [] }>();

interface Row { title: string; matched: boolean }
const s = props.source;
const form = reactive({
  url: '', name: s?.name ?? '', mode: (s?.mode ?? (props.kind === 'inbox' ? 'all' : 'keywords')) as Mode,
  keywords: s?.keywords.join('，') ?? '', symbols: s?.symbols.join('，') ?? '', push: s?.push ?? false, remind: s?.remind ?? true,
});
const preview = ref<{ title: string; total: number; matched: number; items: Row[] } | null>(null);
const working = ref<'' | 'preview' | 'save'>('');
const error = ref('');
const words = (text: string) => [...new Set(text.split(/[,，、;；\n]+/).map((w) => w.trim()).filter(Boolean))];
const ready = computed(() =>
  (!!s || (props.kind === 'feed' ? !!form.url.trim() : !!form.name.trim())) && (form.mode !== 'keywords' || words(form.keywords).length > 0));
const unused = computed(() => suggested.value.filter((x) => !sources.value.some((y) => y.url === x.url)));

async function attempt(step: 'preview' | 'save', work: () => Promise<void>) {
  if (working.value) return;
  working.value = step;
  error.value = '';
  try {
    await work();
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    working.value = '';
  }
}
const test = () => attempt('preview', async () => {
  preview.value = null;
  preview.value = await call('/rss/preview', 'POST', { url: form.url.trim(), mode: form.mode, keywords: words(form.keywords) });
  if (!form.name.trim()) form.name = preview.value!.title.slice(0, 60);
});
function pick(x: (typeof suggested.value)[number]) {
  form.url = x.url;
  form.name = lang.value === 'en' ? x.name_en : x.name_zh;
  void test();
}
/** 系统通知要先得到浏览器同意，而且只能在点击时询问 */
function allow() {
  if (form.remind && typeof Notification !== 'undefined' && Notification.permission === 'default') void Notification.requestPermission();
}
const save = () => ready.value && attempt('save', async () => {
  const { name, ...rest } = { name: form.name.trim(), mode: form.mode, keywords: words(form.keywords), symbols: words(form.symbols), push: form.push, remind: form.remind };
  const done = s
    ? await call<{ source: Source; key?: string }>(`/rss/sources/${s.id}`, 'PATCH', name ? { name, ...rest } : rest)
    : props.kind === 'feed'
      ? await call<{ source: Source; key?: string }>('/rss/sources', 'POST', { url: form.url.trim(), name, ...rest })
      : await call<{ source: Source; key?: string }>('/rss/inboxes', 'POST', { name, ...rest });
  emit('saved', done.source, done.key ?? '');
});
</script>

<template>
  <form @submit.prevent="save">
    <template v-if="kind === 'feed' && !s">
      <div class="flex line">
        <input v-model="form.url" class="field grow" type="url" maxlength="2000" autocomplete="off" placeholder="https://" :aria-label="tx('订阅链接')" />
        <button type="button" class="btn" :disabled="!form.url.trim() || !!working" @click="test">{{ working === 'preview' ? tx('正在读取') : tx('测试链接') }}</button>
      </div>
      <p v-if="unused.length" class="flex small"><span class="mute">{{ tx('可以试试') }}</span><button v-for="x in unused" :key="x.url" type="button" class="quiet" :disabled="!!working" @click="pick(x)">{{ lang === 'en' ? x.name_en : x.name_zh }}</button></p>
      <div v-if="preview" class="preview" role="status">
        <p><b>{{ preview.title }}</b> <span class="mute">{{ tx('可以读取，共 {0} 条，其中 {1} 条符合条件', preview.total, preview.matched) }}</span></p>
        <ul class="small"><li v-for="(p, i) in preview.items.slice(0, 4)" :key="i"><i class="dot" :class="p.matched ? 'on' : 'off'" /><span>{{ p.title }}</span></li></ul>
      </div>
    </template>
    <input v-model="form.name" class="field" maxlength="60" autocomplete="off" :placeholder="kind === 'inbox' ? tx('名称，例如：内部风控系统') : tx('名称，留空则用网站标题')" :aria-label="tx('名称')" />
    <div>
      <p class="ask">{{ tx('收到什么内容时预警') }}</p>
      <fieldset class="seg" :aria-label="tx('收到什么内容时预警')">
        <label v-for="[mode, text] in MODES" :key="mode"><input v-model="form.mode" type="radio" :value="mode" />{{ tx(text) }}</label>
      </fieldset>
      <p class="small mute">{{ form.mode === 'all' ? tx('没有命中风险词或关键词的内容记为低风险，只记录，不推送。') : form.mode === 'risk' ? tx('内置风险词包括制裁、出口管制、调查、下调指引、违约等，中英文都有。') : tx('多个词用逗号隔开，命中任意一个就预警。') }}</p>
    </div>
    <input v-if="form.mode !== 'risk'" v-model="form.keywords" class="field" autocomplete="off" :placeholder="form.mode === 'all' ? tx('关键词（可选），命中的记为中风险') : tx('关键词，例如：利率，inflation，英伟达')" :aria-label="tx('关键词')" />
    <input v-model="form.symbols" class="field" autocomplete="off" :placeholder="tx('关联股票代码（可选），例如 NVDA，0700.HK')" :aria-label="tx('关联股票代码')" />
    <div>
      <p class="ask">{{ tx('怎么提醒我') }}</p>
      <label class="tick"><input v-model="form.remind" type="checkbox" @change="allow" />{{ tx('在 FinGent 里弹出提醒，页面在后台时用系统通知') }}</label>
      <label class="tick"><input v-model="form.push" type="checkbox" />{{ tx('推送到我连接的渠道（飞书、企业微信、邮箱、微信），低风险的不推') }}</label>
      <template v-if="form.push"><PushHint /><p class="small mute">{{ tx('渠道由这台服务器上的所有账号共用，群里的人都能看到。') }}</p></template>
    </div>
    <p v-if="error" class="fault" role="alert">{{ tr(error) }}</p>
    <div class="flex">
      <button type="submit" class="btn main" :disabled="!ready || !!working">{{ working === 'save' ? tx('请稍候') : s ? tx('保存') : kind === 'inbox' ? tx('生成接收地址') : tx('添加') }}</button>
      <button type="button" class="btn" @click="emit('cancel')">{{ tx('取消') }}</button>
    </div>
  </form>
</template>

<style scoped>
form { display: flex; flex-direction: column; gap: 14px; }
.grow { flex: 1; min-width: 0; }
.line .field { flex-basis: 220px; }
.ask { margin-bottom: 8px; font-weight: 500; }
.seg + p { margin-top: 8px; }
.preview { border-left: 3px solid var(--line); padding-left: 14px; }
.preview ul { list-style: none; margin-top: 6px; }
.preview li { display: flex; align-items: baseline; gap: 10px; padding: 3px 0; }
.preview span { overflow-wrap: anywhere; }
</style>
