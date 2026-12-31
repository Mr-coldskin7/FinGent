<script setup lang="ts">
/** 我的持仓：添加股票，看它们的新闻和公告；点一条消息就去会诊。 */
import { computed, onMounted, onUnmounted, ref } from 'vue';
import { friendlyError } from '../utils/errors';
import { holdingsVersion, listHoldings, listNews, money, removeHolding, type Mine, type NewsItem } from '../utils/holdings';
import { localTime } from '../utils/history';
import { tx } from '../utils/i18n';
import { prefs, setRiskCheck } from '../utils/mine';
import { trend } from '../utils/theme';
import HoldingDialog from './HoldingDialog.vue';

const emit = defineEmits<{ consult: [event: Record<string, unknown>, title: string]; analyze: [symbol: string, name: string] }>();
/** bare = 放在别的页面里，不自带留白和滚动 */
defineProps<{ bare?: boolean }>();
const REFRESH_MS = 5 * 60_000;

const rows = ref<Mine[] | null>(null);
const news = ref<NewsItem[]>([]);
const failed = ref<string[]>([]);
/** 打开的弹窗：'new' 是添加，否则是要修改的那一只 */
const editing = ref<Mine | 'new' | null>(null);
const error = ref('');
const newsError = ref('');
const saving = ref(false);
const loadingNews = ref(false);
const riskOnly = ref(false);
const only = ref('');
let timer: ReturnType<typeof setInterval> | undefined;

const nameOf = (symbol: string) => rows.value?.find((r) => r.symbol === symbol)?.name ?? symbol;
const shown = computed(() => news.value.filter((n) => (!riskOnly.value || n.risk) && (!only.value || n.symbols.includes(only.value))));
const signed = (n: number) => `${n > 0 ? '+' : n < 0 ? '−' : ''}${Math.abs(n).toFixed(2)}%`;

async function loadRows() {
  try {
    rows.value = await listHoldings();
    if (only.value && !rows.value.some((r) => r.symbol === only.value)) only.value = '';
  } catch (e) {
    error.value = friendlyError(e);
  }
}
async function loadNews(refresh = false) {
  if (loadingNews.value) return;
  loadingNews.value = true;
  newsError.value = '';
  try {
    const got = await listNews(refresh);
    news.value = got.items;
    failed.value = got.failed;
  } catch (e) {
    newsError.value = friendlyError(e);
  } finally {
    loadingNews.value = false;
  }
}
async function saved() {
  editing.value = null;
  await loadRows();
  void loadNews();
}
const checked = (symbol: string) => !prefs.value?.risk_skip.includes(symbol);
async function riskCheck(symbol: string, box: HTMLInputElement) {
  if (await setRiskCheck(symbol, box.checked)) holdingsVersion.value++;
  else box.checked = checked(symbol);
}
async function remove(row: Mine) {
  saving.value = true;
  error.value = '';
  try {
    await removeHolding(row.symbol);
  } catch (e) {
    error.value = friendlyError(e);
  }
  await loadRows();
  saving.value = false;
  void loadNews();
}

onMounted(async () => {
  await loadRows();
  void loadNews();
  timer = setInterval(() => {
    void loadRows();
    void loadNews();
  }, REFRESH_MS);
});
onUnmounted(() => clearInterval(timer));
</script>

<template>
  <div :class="{ view: !bare }">
    <div :class="{ pad: !bare }">
      <div class="flex">
        <p class="small mute lead">{{ tx('打开“风险监控”的股票，风险指挥中心才会检查。') }}</p>
        <button type="button" class="btn main push" @click="editing = 'new'">{{ tx('添加股票') }}</button>
      </div>
      <p v-if="error" class="fault" role="alert">{{ error }}</p>

      <p v-if="!rows && !error" class="flex mute" role="status"><i class="dot run" />{{ tx('正在取行情') }}</p>
      <p v-else-if="rows && !rows.length" class="mute">{{ tx('还没有股票。添加后可以看它们的行情和消息。') }}</p>
      <div v-else-if="rows" class="scroll-x">
        <table class="grid-table">
          <thead><tr><th>{{ tx('名称') }}</th><th class="r">{{ tx('现价') }}</th><th class="r">{{ tx('涨跌幅') }}</th><th class="r">{{ tx('持仓') }}</th><th>{{ tx('风险监控') }}</th><th>Agent</th><th /></tr></thead>
          <tbody>
            <tr v-for="r in rows" :key="r.symbol">
              <td class="who">{{ r.name }}<span class="small mute">{{ r.symbol }}</span></td>
              <td class="r num">{{ r.price === null ? tx('无') : r.price.toFixed(2) }}</td>
              <td class="r"><span class="num move" :class="r.change_pct === null ? '' : trend(r.change_pct)">{{ r.change_pct === null ? tx('无') : signed(r.change_pct) }}</span></td>
              <td class="r"><template v-if="r.shares">{{ tx('{0} 股', r.shares.toLocaleString('en-US', { maximumFractionDigits: 4 })) }}<span class="under small mute">{{ r.value === null ? '' : money(r.value, r.currency) + tx('，') }}{{ tx('占 {0}', `${((r.weight ?? 0) * 100).toFixed(1)}%`) }}</span></template><span v-else class="mute">{{ tx('只关注') }}</span></td>
              <td><label class="tick watch"><input type="checkbox" :checked="checked(r.symbol)" :aria-label="tx('让风险指挥中心检查{0}', r.name)" @change="riskCheck(r.symbol, $event.target as HTMLInputElement)" />{{ checked(r.symbol) ? tx('检查') : tx('不检查') }}</label></td>
              <td><span class="flex knows" :class="{ mute: !r.agent_sees }"><i class="dot" :class="r.agent_sees ? 'on' : 'off'" />{{ r.agent_sees ? tx('知道') : tx('不知道') }}</span></td>
              <td class="r acts">
                <button type="button" class="quiet" :aria-label="tx('分析{0}', r.name)" @click="emit('analyze', r.symbol, r.name)">{{ tx('分析') }}</button>
                <button type="button" class="quiet" :aria-label="tx('修改{0}', r.name)" @click="editing = r">{{ tx('修改') }}</button>
                <button type="button" class="quiet" :aria-label="tx('移除{0}', r.name)" :disabled="saving" @click="remove(r)">{{ tx('移除') }}</button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <section v-if="rows?.length">
        <div class="flex">
          <h2>{{ tx('最新消息') }}</h2>
          <button type="button" class="btn slim push" :disabled="loadingNews" @click="loadNews(true)">{{ loadingNews ? tx('更新中') : tx('刷新') }}</button>
        </div>
        <div class="flex filters">
          <label class="tick"><input v-model="riskOnly" type="checkbox" />{{ tx('只看风险消息') }}</label>
          <select v-model="only" class="field" :aria-label="tx('按股票筛选')"><option value="">{{ tx('全部股票') }}</option><option v-for="r in rows" :key="r.symbol" :value="r.symbol">{{ r.name }}</option></select>
        </div>
        <p v-if="newsError" class="fault" role="alert">{{ newsError }}</p>
        <p v-if="failed.length" class="small mute">{{ tx('这些股票的消息没有取全：{0}', failed.map(nameOf).join(tx('、'))) }}</p>
        <p v-if="loadingNews && !news.length" class="flex mute" role="status"><i class="dot run" />{{ tx('正在取消息') }}</p>
        <p v-else-if="!shown.length && !newsError" class="mute">{{ news.length ? tx('没有符合条件的消息。') : tx('最近两周没有消息。') }}</p>
        <ul>
          <li v-for="n in shown" :key="n.id">
            <i class="dot" :class="n.risk ? 'on' : 'off'" />
            <div class="grow">
              <a v-if="n.url" :href="n.url" target="_blank" rel="noopener noreferrer">{{ n.title }}</a><span v-else>{{ n.title }}</span>
              <span class="small mute">{{ n.symbols.map(nameOf).join(tx('、')) }}{{ tx('，') }}{{ n.kind === 'filing' ? tx('公告') : tx('新闻') }}{{ tx('，') }}{{ localTime(n.published_at) }}<b v-if="n.risk">{{ tx('，风险') }}</b></span>
            </div>
            <button type="button" class="btn slim" :aria-label="tx('对这条消息发起会诊：{0}', n.title)" @click="emit('consult', n.event, n.title)">{{ tx('会诊') }}</button>
          </li>
        </ul>
      </section>
    </div>
    <HoldingDialog v-if="editing" :row="editing === 'new' ? undefined : editing" @saved="saved" @close="editing = null" />
  </div>
</template>

<style scoped>
.flex .lead { margin-top: 0; }
.under { display: block; line-height: 1.4; }
.watch { gap: 8px; white-space: nowrap; }
.knows { gap: 7px; flex-wrap: nowrap; white-space: nowrap; }
.scroll-x, .fault, p, section { margin-top: 14px; }
section { margin-top: 38px; }
.who { min-width: 120px; line-height: 1.4; }
.who span { display: block; }
.acts { white-space: nowrap; }
.acts button + button { margin-left: 14px; }
.grid-table :is(th, td):last-child { padding-right: 0; }
.filters { margin-top: 10px; gap: 20px; }
.filters .field { height: 34px; max-width: 200px; }
ul { margin-top: 10px; }
li { list-style: none; display: flex; align-items: center; gap: 14px; padding: 12px 0; border-bottom: 1px solid var(--line); }
.grow { flex: 1; min-width: 0; overflow-wrap: anywhere; }
.grow a { text-decoration: none; }
.grow a:hover { text-decoration: underline; }
.grow .small { display: block; }
.grow b { color: var(--fg); font-weight: 600; }
@media (max-width: 720px) { .acts button + button { margin-left: 8px; } }
</style>
