<script setup lang="ts">
/** 信息源：添加自己的 RSS，设好追踪条件，哨兵每轮巡检时检查；也能对某一条直接发起会诊。 */
import { computed, onMounted, reactive, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { lang, tr, tx } from '../../utils/i18n';
import { opened as openedAlert, requested } from '../../utils/risk';
import { call } from '../../utils/studio';

type Mode = 'keywords' | 'risk' | 'all';
interface Source {
  id: string; name: string; url: string; mode: Mode; keywords: string[]; symbols: string[];
  push: boolean; paused: boolean; last_checked_at: string | null; last_ok_at: string | null; last_error: string | null;
}
interface Row { title: string; url: string; published_at: string; matched: boolean; words: string[] }
interface Item extends Row { alert_id: string | null; event: Record<string, unknown> }
interface Suggested { name_zh: string; name_en: string; url: string }

const MODES: [Mode, string][] = [['keywords', '命中我的关键词'], ['risk', '命中内置风险词'], ['all', '所有新内容']];
const sources = ref<Source[]>([]);
const suggested = ref<Suggested[]>([]);
const limit = ref(20);
const loading = ref(true);
const error = ref('');
const notice = ref('');
const busy = ref('');

const opened = ref('');
const items = ref<Item[]>([]);
const itemsLoading = ref(false);

/** null = 表单关着；'' = 新增；其余 = 正在修改的信息源 */
const editing = ref<string | null>(null);
const form = reactive({ url: '', name: '', mode: 'keywords' as Mode, keywords: '', symbols: '', push: false });
const preview = ref<{ title: string; total: number; matched: number; items: Row[] } | null>(null);
const working = ref<'' | 'preview' | 'save'>('');
const formError = ref('');

const words = (text: string) => [...new Set(text.split(/[,，、;；\n]+/).map((w) => w.trim()).filter(Boolean))];
const ready = computed(() => !!form.url.trim() && (form.mode !== 'keywords' || words(form.keywords).length > 0));
const unused = computed(() => suggested.value.filter((s) => !sources.value.some((x) => x.url === s.url)));
const time = (iso: string | null) => (iso ? iso.slice(5, 16).replace('T', ' ') : '');
const modeText = (s: Source) =>
  s.mode === 'keywords' ? tx('关键词：{0}', s.keywords.join(tx('、'))) : tx(MODES.find(([m]) => m === s.mode)![1]);
function put(source: Source) {
  sources.value = sources.value.map((s) => (s.id === source.id ? source : s));
}

async function load() {
  loading.value = true;
  error.value = '';
  try {
    const body = await call<{ sources: Source[]; suggested: Suggested[]; limit: number }>('/rss/sources');
    sources.value = body.sources;
    suggested.value = body.suggested;
    limit.value = body.limit;
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    loading.value = false;
  }
}

function openForm(source?: Source) {
  editing.value = source?.id ?? '';
  Object.assign(form, source
    ? { ...source, keywords: source.keywords.join('，'), symbols: source.symbols.join('，') }
    : { url: '', name: '', mode: 'keywords', keywords: '', symbols: '', push: false });
  preview.value = null;
  formError.value = '';
  notice.value = '';
}
function pick(s: Suggested) {
  form.url = s.url;
  form.name = lang.value === 'en' ? s.name_en : s.name_zh;
  void test();
}

async function test() {
  if (!form.url.trim() || working.value) return;
  working.value = 'preview';
  formError.value = '';
  preview.value = null;
  try {
    preview.value = await call('/rss/preview', 'POST', { url: form.url.trim(), mode: form.mode, keywords: words(form.keywords) });
    if (!form.name.trim()) form.name = preview.value!.title.slice(0, 60);
  } catch (e) {
    formError.value = friendlyError(e);
  } finally {
    working.value = '';
  }
}
async function save() {
  if (!ready.value || working.value) return;
  working.value = 'save';
  formError.value = '';
  const values = { name: form.name.trim(), mode: form.mode, keywords: words(form.keywords), symbols: words(form.symbols), push: form.push };
  try {
    if (editing.value) {
      const id = editing.value;
      const { name, ...rest } = values;
      put((await call<{ source: Source }>(`/rss/sources/${id}`, 'PATCH', name ? values : rest)).source);
      if (opened.value === id) await loadItems(id);
    } else {
      const { source } = await call<{ source: Source }>('/rss/sources', 'POST', { url: form.url.trim(), ...values });
      sources.value.push(source);
      notice.value = tx('已添加。现有内容只列出，之后出现的新内容命中条件才会预警。');
      await show(source.id);
    }
    editing.value = null;
  } catch (e) {
    formError.value = friendlyError(e);
  } finally {
    working.value = '';
  }
}

async function loadItems(id: string) {
  itemsLoading.value = true;
  try {
    const found = (await call<{ items: Item[] }>(`/rss/sources/${id}/items`)).items;
    if (opened.value === id) items.value = found;
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    itemsLoading.value = false;
  }
}
async function show(id: string) {
  opened.value = id;
  items.value = [];
  await loadItems(id);
}
/** 对一个信息源做一件事，期间它的按钮不可点 */
async function act(source: Source, work: () => Promise<void>) {
  busy.value = source.id;
  error.value = '';
  notice.value = '';
  try {
    await work();
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = '';
  }
}
const check = (s: Source) => act(s, async () => {
  try {
    const { new_alerts, source } = await call<{ new_alerts: number; source: Source }>(`/rss/sources/${s.id}/check`, 'POST');
    put(source);
    notice.value = new_alerts ? tx('发现 {0} 条新预警，可在「风险指挥中心」里查看。', new_alerts) : tx('已检查，没有新的命中内容。');
    if (opened.value === s.id) await loadItems(s.id);
  } catch (e) {
    await load();
    throw e;
  }
});
const pause = (s: Source) => act(s, async () => put((await call<{ source: Source }>(`/rss/sources/${s.id}`, 'PATCH', { paused: !s.paused })).source));
const remove = (s: Source) => {
  if (!confirm(tx('删除「{0}」？已产生的预警会保留。', s.name))) return;
  void act(s, async () => {
    await call(`/rss/sources/${s.id}`, 'DELETE');
    sources.value = sources.value.filter((x) => x.id !== s.id);
    if (opened.value === s.id) opened.value = '';
    if (editing.value === s.id) editing.value = null;
  });
};
const consult = (item: Item) => (requested.value = { event: item.event, title: item.title });

onMounted(load);
</script>

<template>
  <div class="view">
    <div class="pad">
      <div class="flex">
        <h2>{{ tx('信息源') }}</h2>
        <button v-if="editing === null" type="button" class="btn main push" :disabled="loading || sources.length >= limit" @click="openForm()">{{ tx('添加信息源') }}</button>
      </div>
      <p class="mute lead">{{ tx('填一个 RSS 链接和你关心的词。哨兵运行时每轮都会检查，新内容命中后生成预警。') }}</p>

      <form v-if="editing !== null" class="card" @submit.prevent="save">
        <h3>{{ editing ? tx('修改信息源') : tx('添加信息源') }}</h3>
        <template v-if="!editing">
          <div class="flex line">
            <input v-model="form.url" class="field grow" type="url" maxlength="2000" autocomplete="off" placeholder="https://" :aria-label="tx('RSS 链接')" />
            <button type="button" class="btn" :disabled="!form.url.trim() || !!working" @click="test">{{ working === 'preview' ? tx('正在读取') : tx('测试链接') }}</button>
          </div>
          <p v-if="unused.length" class="flex small"><span class="mute">{{ tx('可以试试') }}</span><button v-for="s in unused" :key="s.url" type="button" class="quiet" :disabled="!!working" @click="pick(s)">{{ lang === 'en' ? s.name_en : s.name_zh }}</button></p>
        </template>
        <input v-model="form.name" class="field" maxlength="60" autocomplete="off" :placeholder="tx('名称，留空则用网站标题')" :aria-label="tx('名称')" />
        <fieldset class="seg" :aria-label="tx('什么时候预警')">
          <label v-for="[mode, text] in MODES" :key="mode"><input v-model="form.mode" type="radio" :value="mode" />{{ tx(text) }}</label>
        </fieldset>
        <p class="small mute">{{ form.mode === 'all' ? tx('没有命中风险词或关键词的内容记为低风险，只记录，不推送。') : form.mode === 'risk' ? tx('内置风险词包括制裁、出口管制、调查、下调指引、违约等，中英文都有。') : tx('多个词用逗号隔开，命中任意一个就预警。') }}</p>
        <input v-if="form.mode !== 'risk'" v-model="form.keywords" class="field" autocomplete="off" :placeholder="form.mode === 'all' ? tx('关键词（可选），命中的记为中风险') : tx('关键词，例如：利率，inflation，英伟达')" :aria-label="tx('关键词')" />
        <input v-model="form.symbols" class="field" autocomplete="off" :placeholder="tx('关联股票代码（可选），例如 NVDA，0700.HK')" :aria-label="tx('关联股票代码')" />
        <div>
          <label class="tick"><input v-model="form.push" type="checkbox" />{{ tx('同时推送到飞书或微信') }}</label>
          <p class="small mute">{{ tx('推送会发到这台服务器配置的群，群里的人都能看到。') }}</p>
        </div>
        <p v-if="formError" class="fault" role="alert">{{ tr(formError) }}</p>
        <div v-if="preview" class="preview" role="status">
          <p><b>{{ preview.title }}</b> <span class="mute">{{ tx('可以读取，共 {0} 条，其中 {1} 条符合条件', preview.total, preview.matched) }}</span></p>
          <ul class="small"><li v-for="(p, i) in preview.items.slice(0, 5)" :key="i"><i class="dot" :class="p.matched ? 'on' : 'off'" /><span>{{ p.title }}</span></li></ul>
        </div>
        <div class="flex">
          <button type="submit" class="btn main" :disabled="!ready || !!working">{{ working === 'save' ? tx('请稍候') : editing ? tx('保存') : tx('添加') }}</button>
          <button type="button" class="btn" @click="editing = null">{{ tx('取消') }}</button>
        </div>
      </form>

      <p v-if="error" class="fault" role="alert">{{ tr(error) }}</p>
      <p v-if="notice" role="status">{{ notice }}</p>
      <p v-if="loading" class="flex mute" role="status"><i class="dot run" />{{ tx('加载中') }}</p>
      <p v-else-if="!sources.length && editing === null && !error" class="mute">{{ tx('还没有信息源。') }}</p>

      <section v-for="s in sources" :key="s.id" class="card" data-testid="rss-source">
        <div class="flex">
          <i class="dot" :class="s.paused ? 'off' : s.last_error ? '' : 'on'" />
          <h3>{{ s.name }}</h3>
          <span class="small mute">{{ s.paused ? tx('已暂停') : s.last_error ? tx('读取失败') : tx('追踪中') }}</span>
        </div>
        <p class="small">{{ modeText(s) }}<template v-if="s.symbols.length">{{ tx('；关联 {0}', s.symbols.join(tx('、'))) }}</template><template v-if="s.push">{{ tx('；会推送') }}</template></p>
        <p class="small mute url">{{ s.url }}</p>
        <p class="small mute">{{ s.last_checked_at ? tx('上次检查 {0}', time(s.last_checked_at)) : tx('还没有检查过') }}<template v-if="s.last_error">{{ tx('，') }}{{ tr(s.last_error) }}</template></p>
        <div class="flex small acts">
          <button type="button" class="quiet" :aria-expanded="opened === s.id" @click="opened === s.id ? (opened = '') : show(s.id)">{{ opened === s.id ? tx('收起内容') : tx('查看内容') }}</button>
          <button type="button" class="quiet" :disabled="busy === s.id" @click="check(s)">{{ busy === s.id ? tx('请稍候') : tx('立即检查') }}</button>
          <button type="button" class="quiet" @click="openForm(s)">{{ tx('修改') }}</button>
          <button type="button" class="quiet" :disabled="busy === s.id" @click="pause(s)">{{ s.paused ? tx('继续追踪') : tx('暂停') }}</button>
          <button type="button" class="quiet" :disabled="busy === s.id" @click="remove(s)">{{ tx('删除') }}</button>
        </div>
        <div v-if="opened === s.id" class="items">
          <p v-if="itemsLoading" class="small mute" role="status">{{ tx('加载中') }}</p>
          <p v-else-if="!items.length" class="small mute">{{ tx('还没有内容') }}</p>
          <div v-for="(item, i) in items" :key="i" class="row">
            <i class="dot" :class="item.matched ? 'on' : 'off'" />
            <div class="grow">
              <a v-if="item.url" :href="item.url" target="_blank" rel="noopener noreferrer">{{ item.title }}</a><span v-else>{{ item.title }}</span>
              <p class="small mute">{{ time(item.published_at) }}<template v-if="item.words.length">{{ tx('，命中 {0}', item.words.slice(0, 4).join(tx('、'))) }}</template><template v-if="item.alert_id">{{ tx('，已预警') }}</template></p>
            </div>
            <button v-if="item.alert_id" type="button" class="quiet small" @click="openedAlert = item.alert_id">{{ tx('查看预警') }}</button>
            <button type="button" class="btn slim" @click="consult(item)">{{ tx('发起会诊') }}</button>
          </div>
        </div>
      </section>
    </div>
  </div>
</template>

<style scoped>
.pad { display: flex; flex-direction: column; gap: 16px; }
.lead { margin-top: -8px; }
.card { display: flex; flex-direction: column; gap: 12px; border: 1px solid var(--line); padding: 18px 20px; }
section.card { gap: 6px; }
h3, .url, .row a, .row span, .preview span { overflow-wrap: anywhere; }
.grow { flex: 1; min-width: 0; }
.line .field { flex-basis: 220px; }
.acts { gap: 4px 18px; }
.acts button { min-height: 36px; }
.preview { border-left: 3px solid var(--line); padding-left: 14px; }
.preview ul { list-style: none; margin-top: 6px; }
.preview li { display: flex; align-items: baseline; gap: 10px; padding: 3px 0; }
.row { display: flex; align-items: baseline; gap: 12px; padding: 12px 0; border-top: 1px solid var(--line); }
</style>
