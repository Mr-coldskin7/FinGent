<script setup lang="ts">
/** 官网的风险指挥中心：录好的审查、一次巡检的记录、模拟案例和会诊回放，不连后端；单条会诊用 site-worker/ 的免费额度，用完就播放录好的。 */
import { computed, defineAsyncComponent, onMounted, ref, shallowRef, watch } from 'vue';
import AmlPanel from '../components/risk/AmlPanel.vue';
import FinancialsPanel from '../components/risk/FinancialsPanel.vue';
import PaymentPanel from '../components/risk/PaymentPanel.vue';
import Workspace from '../components/risk/Workspace.vue';
import { lang } from '../utils/i18n';
import aml from './aml-demo.json';
import type { Text } from './content';
import EvalNumbers from './EvalNumbers.vue';
import EvalPage from './EvalPage.vue';
import MonitorPage from './MonitorPage.vue';
import ReviewCase from './ReviewCase.vue';
import ReviewEval from './ReviewEval.vue';
import { financials, payments, recorded, recordedAt } from './recorded';

interface Item { title: string; url: string; published_at: string }
interface Feed { name_zh: string; name_en: string; url: string; ok: boolean; read_at: string | null; items: Item[] }
interface Snapshot { schema_version: string; checked_at: string; feeds: Feed[] }

const Replay = defineAsyncComponent(() => import('../replay/Replay.vue'));
const t = (text: Text) => text[lang.value === 'en' ? 1 : 0];
type Page = 'review' | 'eval' | 'monitor' | 'all' | 'sources' | 'replay';
/** #/eval and #/monitor are places on this page. */
const props = defineProps<{ open?: string }>();
const asked = (): Page => (props.open === 'eval' || props.open === 'monitor' ? props.open : 'review');
const page = ref<Page>(asked());
watch(() => props.open, () => (page.value = asked()));
const PAGES: [Page, Text][] = [['review', ['审查', 'Review']], ['eval', ['评测成绩', 'Evaluation']], ['monitor', ['实时监控', 'Live monitor']], ['all', ['单条预警', 'Single alerts']], ['sources', ['数据来源', 'Data sources']], ['replay', ['会诊回放', 'Consultation replay']]];
/** 数据来源里正在看的那一个 */
type Tab = 'aml' | 'payment' | 'financials' | 'rss';
const tab = ref<Tab>('payment');
const TABS: [Tab, Text][] = [
  ['aml', ['银行流水', 'Bank transactions']],
  ['payment', ['付款指令', 'Payment instructions']],
  ['financials', ['财报', 'Financials']],
  ['rss', ['信息源', 'Feeds']],
];

const snapshot = shallowRef<Snapshot | null>(null);
const failed = ref(false);
const keywords = ref('利率, 銀行, rate, fraud');
const only = ref(false);
const words = computed(() => keywords.value.split(/[,，、;；]+/).map((w) => w.trim().toLowerCase()).filter(Boolean));
/** 和后端 match_keywords 一致：英文和数字按整词匹配 */
const patterns = computed(() => words.value.map((w) => new RegExp(
  `${/^[a-z0-9]/.test(w) ? '(?<![a-z0-9])' : ''}${w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}${/[a-z0-9]$/.test(w) ? '(?![a-z0-9])' : ''}`)));
const rows = computed(() => (snapshot.value?.feeds ?? [])
  .flatMap((f) => f.items.map((i) => ({ ...i, feed: f, hit: patterns.value.some((p) => p.test(i.title.toLowerCase())) })))
  .sort((a, b) => Date.parse(b.published_at) - Date.parse(a.published_at)));
const hits = computed(() => rows.value.filter((r) => r.hit));
const summary = computed(() => t([`${rows.value.length} 条里有 ${hits.value.length} 条会触发预警`, `${hits.value.length} of ${rows.value.length} would raise an alert`]));
const shown = computed(() => (only.value ? hits.value : rows.value).slice(0, 40));
const clock = new Intl.DateTimeFormat('sv-SE', { timeZone: 'Asia/Shanghai', dateStyle: 'short', timeStyle: 'short' });
const when = (iso: string | null) => (iso && Number.isFinite(Date.parse(iso)) ? clock.format(new Date(iso)) : '—');
const safe = (url: string) => /^https?:\/\//.test(url);

onMounted(async () => {
  try {
    const response = await fetch('./rss.json', { cache: 'no-store' });
    const body = response.ok ? ((await response.json()) as Snapshot) : null;
    if (body?.schema_version !== '1.0' || !Array.isArray(body.feeds) || !body.feeds.every((f) => Array.isArray(f.items))) throw new Error();
    snapshot.value = body;
  } catch {
    failed.value = true;
  }
});
</script>

<template>
  <div class="risk">
    <EvalNumbers @more="page = 'eval'" />
    <nav class="tabs" role="tablist" :aria-label="t(['风险指挥中心', 'Risk command centre'])">
      <button v-for="[id, name] in PAGES" :key="id" type="button" role="tab" :aria-selected="page === id" @click="page = id"><i class="dot" />{{ t(name) }}</button>
    </nav>

    <div v-show="page === 'review'"><ReviewCase :shown="page === 'review'" /></div>

    <div v-if="page === 'eval'"><ReviewEval /><EvalPage /></div>
    <div v-if="page === 'monitor'"><MonitorPage /></div>

    <div v-show="page === 'all'">
      <p class="mute">{{ t(['左边选一条预警，先看发生了什么，再点「发起会诊」让几个 Agent 分头分析，最后由你确认或忽略。', 'Pick an alert on the left, read what happened, start a consultation to have several agents look into it, then confirm or ignore it yourself.']) }}</p>
      <p class="small mute">{{ t(['行情、新闻和财报来自一次真实巡检，推送是演练。会诊用 Cloudflare 的免费额度实时运行，额度用完时播放预先录好的，页面会写明。预警内容会经过我们的转发程序，不需要填 Key。可疑交易和付款指令是模拟数据。你的结论只留在这个页面。在完整版里可以拖拽编排这条链路，也能导入自己的表格。', 'Prices, news and statements come from one real patrol; pushes were a dry run. Consultations run live on a free Cloudflare allowance; when it is used up a recording plays instead, and the page says so. The alert passes through our relay; no key is needed. Transactions and payments are simulated. Your decisions stay on this page. In the full version you can rearrange the chain by dragging and import your own tables. Alert details are in Chinese.']) }} {{ t(['记录于', 'Recorded']) }} {{ when(recordedAt) }} UTC+8</p>
      <div class="frame"><Workspace :source="recorded" /></div>
    </div>

    <div v-show="page === 'sources'">
    <div class="flex small subs" role="tablist" :aria-label="t(['数据来源', 'Data sources'])"><button v-for="[id, name] in TABS" :key="id" type="button" role="tab" class="btn slim" :class="{ main: tab === id }" :aria-selected="tab === id" @click="tab = id">{{ t(name) }}</button></div>
    <div v-if="tab === 'payment'" class="aml"><PaymentPanel :demo="payments" /></div>
    <div v-if="tab === 'financials'" class="aml"><p class="small mute">{{ t(['记录于', 'Recorded']) }} {{ when(recordedAt) }} UTC+8</p><FinancialsPanel :demo="financials" /></div>

    <!-- v-show keeps the decisions while another tab is open -->
    <div v-show="tab === 'aml'" class="aml">
      <p class="mute">{{ t(['三条固定规则扫描模拟的香港银行流水，命中后由人逐项核对再下结论。可以直接操作，结论只留在这个页面，刷新就清空。', 'Three fixed rules scan simulated Hong Kong bank transfers, and a person checks each hit before deciding. Try it: decisions stay on this page and are gone after a reload.']) }}</p>
      <p v-if="lang === 'en'" class="small mute">The case details are in Chinese.</p>
      <AmlPanel :demo="aml" />
    </div>

    <div v-if="tab === 'rss'" class="rss">
      <p class="mute">{{ t(['下面是定时巡检读到的官方公告。改一改关键词，看看哪些会触发预警。在完整版里可以换成自己的 RSS 链接，命中后自动预警。', 'These are official announcements read by the scheduled patrol. Change the keywords to see which would raise an alert. In the full version you add your own RSS links and get alerts automatically.']) }}</p>
      <label class="words"><span class="small mute">{{ t(['关键词，用逗号隔开', 'Keywords, separated by commas']) }}</span><input v-model="keywords" class="field" maxlength="200" autocomplete="off" /></label>
      <template v-if="snapshot">
        <ul class="flex small feeds"><li v-for="f in snapshot.feeds" :key="f.url" class="flex"><i class="dot" :class="f.ok ? 'on' : 'off'" />{{ lang === 'en' ? f.name_en : f.name_zh }}<span v-if="!f.ok" class="mute">{{ t(['本次读取失败', 'not read this time']) }}</span></li></ul>
        <div class="flex count">
          <p role="status">{{ summary }}</p>
          <label class="tick small"><input v-model="only" type="checkbox" />{{ t(['只看命中的', 'Only these']) }}</label>
          <span class="small mute push">{{ t(['更新于', 'Updated']) }} {{ when(snapshot.checked_at) }} UTC+8</span>
        </div>
        <ul class="items">
          <li v-for="(r, i) in shown" :key="i" :class="{ hit: r.hit }"><i class="dot" :class="r.hit ? 'on' : 'off'" /><div><a v-if="safe(r.url)" :href="r.url" target="_blank" rel="noopener noreferrer">{{ r.title }}</a><span v-else>{{ r.title }}</span><p class="small mute">{{ lang === 'en' ? r.feed.name_en : r.feed.name_zh }} · {{ when(r.published_at) }}</p></div></li>
        </ul>
      </template>
      <p v-else-if="failed" class="fault" role="alert">{{ t(['公告暂时读取不到，请稍后刷新。', 'The announcements cannot be read right now. Please reload later.']) }}</p>
      <p v-else class="mute" role="status">{{ t(['加载中', 'Loading']) }}</p>
    </div>

    </div>
    <div v-if="page === 'replay'">
      <p class="mute">{{ t(['从发现异常、分头查证、辩论到人工确认的完整过程，播放的是事先录好的内容。', 'The whole process from spotting a problem to investigation, debate and human confirmation. This is a recording.']) }} <a href="./replay/">{{ t(['全屏打开', 'Open full screen']) }}</a></p>
      <div class="stage"><Replay embedded /></div>
    </div>
  </div>
</template>

<style scoped>
.risk { margin-top: 36px; }
nav { flex-wrap: wrap; margin-bottom: 24px; padding-bottom: 4px; border-bottom: 1px solid var(--line); }
.aml :deep(.pad) { max-width: none; padding: 24px 0 0; }
.words { display: block; margin-top: 22px; }
.words .field { width: 100%; margin-top: 6px; }
ul { list-style: none; }
.feeds { gap: 6px 20px; margin-top: 18px; }
.count { margin-top: 18px; padding-bottom: 12px; border-bottom: 1px solid var(--line); }
.items li { display: flex; align-items: baseline; gap: 14px; padding: 14px 0; border-bottom: 1px solid var(--line); }
.items a, .items span { overflow-wrap: anywhere; text-decoration: none; }
.items a:hover { text-decoration: underline; text-underline-offset: 4px; }
.items li:not(.hit) a { color: var(--mute); }
.subs { margin-bottom: 12px; }
.frame { display: flex; height: min(900px, 90svh); margin-top: 20px; border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
@media (max-width: 1020px) { .frame { height: auto; max-height: none; } }
.stage { display: flex; height: min(860px, 86svh); margin-top: 20px; border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
</style>
