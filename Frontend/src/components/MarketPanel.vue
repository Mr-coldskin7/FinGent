<script lang="ts">
type Market = 'zh' | 'us' | 'hk';
export interface MarketStockRow {
  market: Market;
  symbol: string;
  name: string;
  nameEn?: string;
  // null: suspended, never traded, or no source had a price
  price: number | null;
  change: number | null;
  changePercent: number | null;
  volume: number | null;
  turnover?: number;
  marketCap?: number;
}
interface MarketPage {
  success: boolean;
  error?: string;
  detail?: unknown;
  source: string;
  total: number | null;
  hasMore: boolean;
  stale: boolean;
  asOf: number;
  stocks: MarketStockRow[];
  indices?: MarketStockRow[];
}
interface Listing {
  indices: MarketStockRow[];
  stocks: MarketStockRow[];
  pages: number;
  total: number | null;
  hasMore: boolean;
  stale: boolean;
  source: string;
  asOf: number; // when the source was read
  timestamp: number; // when we asked
}
interface Found {
  stocks: MarketStockRow[];
  capped?: boolean;
  lookupFailed?: boolean;
  quotesFailed?: boolean;
}

// Kept at module level: coming back to this page shows the last list at once.
const cache: Partial<Record<Market, Listing>> = {};

const SOURCE_LABEL: Record<string, string> = { sina: '新浪财经', tencent: '腾讯行情' };
</script>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { API_BASE, apiFetch } from '../utils/api';
import { friendlyError, httpError } from '../utils/errors';
import { lang, tx } from '../utils/i18n';
import { trend } from '../utils/theme';

const emit = defineEmits<{
  analyze: [symbol: string, name: string];
  watch: [symbol: string, on: boolean];
}>();
/** bare = 放在别的页面里；watching = 已关注的代码 -> 是否有股数 */
const props = defineProps<{ bare?: boolean; watching?: Record<string, boolean> }>();
const plain = (symbol: string) => symbol.toUpperCase().replace(/^(SH|SZ|BJ)(?=\d{6}$)/, '').replace(/\.(SS|SZ|SH|BJ|HK)$/, '').replace(/^0+(?=\d{1,4}$)/, '');
/** 「我的」里对应的代码；两边的写法不同，例如 00700 和 0700.HK */
const mine = (symbol: string) => Object.keys(props.watching ?? {}).find((s) => plain(s) === plain(symbol));
const held = (symbol: string) => !!props.watching?.[mine(symbol) ?? ''];

const CACHE_TTL = 30000; // 30 秒内视为新鲜，不重复请求
const REFRESH_PAGES = 5; // a refresh reloads at most this many pages
const DEBOUNCE = 300;

const MARKETS = [['zh', 'A 股'], ['us', '美股'], ['hk', '港股']] as const;
const MARKET_LABEL = Object.fromEntries(MARKETS) as Record<Market, string>;

const activeTab = ref<Market>('zh');
const listing = ref<Listing>();
const loading = ref(false); // the first page, or a refresh behind the shown rows
const loadingMore = ref(false);
const error = ref('');
const moreError = ref('');
let listRun = 0; // answers of an older run are dropped

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await apiFetch(`${API_BASE}/api/v1/stocks${path}`, { signal });
  const data = await res.json();
  if (!res.ok) throw httpError(res.status, data.detail ?? data.error);
  if (!data.success) throw new Error(data.error || tx('获取数据失败'));
  return data;
}
const getPage = (market: Market, page: number) => getJson<MarketPage>(`?market=${market}&page=${page}`);

/** The ranking moves while people read, so a later page can repeat a stock: keep the first one. */
function unique(rows: MarketStockRow[]): MarketStockRow[] {
  return [...new Map([...rows].reverse().map((r) => [r.symbol, r])).values()].reverse();
}

async function loadList(force = false) {
  const market = activeTab.value;
  const known = cache[market];
  const run = ++listRun;
  listing.value = known;
  error.value = moreError.value = '';
  loading.value = loadingMore.value = false;
  if (known && !force && Date.now() - known.timestamp < CACHE_TTL) return;

  loading.value = true;
  try {
    const count = Math.min(known?.pages ?? 1, REFRESH_PAGES);
    const pages = await Promise.all(Array.from({ length: count }, (_, i) => getPage(market, i + 1)));
    const last = pages[pages.length - 1]!;
    const fresh: Listing = {
      indices: pages[0]!.indices ?? [],
      stocks: unique(pages.flatMap((p) => p.stocks)),
      pages: count,
      total: last.total,
      hasMore: last.hasMore,
      stale: pages.some((p) => p.stale),
      source: last.source,
      asOf: Math.min(...pages.map((p) => p.asOf)),
      timestamp: Date.now(),
    };
    if (run !== listRun) return;
    listing.value = cache[market] = fresh;
  } catch (e) {
    if (run === listRun) error.value = friendlyError(e);
  } finally {
    if (run === listRun) loading.value = false;
  }
}

async function loadMore() {
  const market = activeTab.value;
  const known = listing.value;
  if (!known || loadingMore.value || loading.value) return;
  const run = listRun;
  loadingMore.value = true;
  moreError.value = '';
  try {
    const next = await getPage(market, known.pages + 1);
    if (run !== listRun) return;
    listing.value = cache[market] = {
      ...known,
      stocks: unique([...known.stocks, ...next.stocks]),
      pages: known.pages + 1,
      total: next.total ?? known.total,
      hasMore: next.hasMore,
      stale: known.stale || next.stale,
      asOf: Math.min(known.asOf, next.asOf),
    };
  } catch (e) {
    if (run === listRun) moreError.value = friendlyError(e);
  } finally {
    if (run === listRun) loadingMore.value = false;
  }
}

const query = ref('');
const found = ref<Found>();
const searching = ref(false);
const searchError = ref('');
const wanted = computed(() => query.value.trim());
let timer: ReturnType<typeof setTimeout> | undefined;
let inFlight: AbortController | undefined;

async function runSearch() {
  clearTimeout(timer);
  inFlight?.abort();
  const mine = (inFlight = new AbortController());
  searching.value = true;
  searchError.value = '';
  try {
    const data = await getJson<Found>(`/search?q=${encodeURIComponent(wanted.value)}`, mine.signal);
    if (mine === inFlight) found.value = data;
  } catch (e) {
    if (mine !== inFlight) return;
    found.value = undefined;
    searchError.value = friendlyError(e);
  } finally {
    if (mine === inFlight) searching.value = false;
  }
}
function cancelSearch() {
  clearTimeout(timer);
  inFlight?.abort();
  inFlight = undefined;
}

watch(wanted, (text) => {
  cancelSearch();
  searchError.value = '';
  searching.value = !!text;
  if (text) timer = setTimeout(runSearch, DEBOUNCE);
  else found.value = undefined;
});

function openTab(market: Market) {
  query.value = '';
  if (activeTab.value === market) return;
  activeTab.value = market;
  void loadList();
}

onMounted(() => loadList());
onBeforeUnmount(() => {
  cancelSearch();
  listRun++;
});

const rows = computed(() =>
  wanted.value ? found.value?.stocks ?? [] : [...(listing.value?.indices ?? []), ...(listing.value?.stocks ?? [])],
);
const summary = computed(() => {
  const l = listing.value;
  if (!l) return '';
  const order = l.source === 'tencent' ? tx('按自带名单的顺序') : activeTab.value === 'us' ? tx('按市值从高到低') : tx('按成交额从高到低');
  return l.total ? tx('已显示 {0} 只，共 {1} 只，{2}', l.stocks.length, l.total, order) : tx('已显示 {0} 只，{1}', l.stocks.length, order);
});
const lastUpdated = computed(() => (listing.value ? new Date(listing.value.asOf * 1000).toLocaleTimeString('zh-CN') : ''));

function formatNumber(num?: number | null): string {
  if (!num) return tx('无');
  if (num >= 1e12) return tx('{0} 万亿', (num / 1e12).toFixed(2));
  if (num >= 1e8) return tx('{0} 亿', (num / 1e8).toFixed(2));
  if (num >= 1e4) return tx('{0} 万', (num / 1e4).toFixed(2));
  return num.toLocaleString('zh-CN');
}
const signed = (n: number | null, digits = 2, unit = '') =>
  n === null ? tx('无') : `${n > 0 ? '+' : n < 0 ? '−' : ''}${Math.abs(n).toFixed(digits)}${unit}`;
const digits = (row: MarketStockRow) => (row.price !== null && row.price < 1 ? 3 : 2); // penny stocks
const code = (symbol: string) => symbol.replace(/^(sh|sz|bj)(?=\d{6}$)/i, '');
const title = (row: MarketStockRow) => (lang.value === 'en' && row.nameEn) || row.name;
</script>

<template>
  <div :class="{ view: !bare }">
    <div :class="{ pad: !bare }">
      <div class="flex">
        <div class="tabs" role="tablist" :aria-label="tx('市场')">
          <button v-for="[id, label] in MARKETS" :key="id" type="button" role="tab" :aria-selected="!wanted && activeTab === id" @click="openTab(id)"><i class="dot" />{{ tx(label) }}</button>
        </div>
        <input v-model="query" class="field push find" type="search" maxlength="40" autocomplete="off" :placeholder="tx('搜代码或名称，三个市场一起找')" :aria-label="tx('搜索股票')" @keydown.enter="wanted && !$event.isComposing && runSearch()" />
      </div>

      <template v-if="wanted">
        <div v-if="searchError" class="fault" role="alert">{{ searchError }} <button type="button" class="quiet" @click="runSearch">{{ tx('重试') }}</button></div>
        <p v-else-if="searching" class="flex mute" role="status"><i class="dot run" />{{ tx('正在搜索') }}</p>
        <p v-else-if="found?.lookupFailed && !rows.length" class="fault" role="alert">{{ tx('在线查询暂时连不上，自带的名单里没有“{0}”，但不代表这只股票不存在。', wanted) }} <button type="button" class="quiet" @click="runSearch">{{ tx('重试') }}</button></p>
        <p v-else-if="found && !rows.length" class="mute" role="status">{{ tx('A 股、美股、港股里都没有找到“{0}”。可以换成代码，或名称里的几个字再试。', wanted) }}</p>
        <p v-else-if="found?.quotesFailed" class="fault" role="alert">{{ tx('找到了股票，但价格暂时取不到。') }} <button type="button" class="quiet" @click="runSearch">{{ tx('重试') }}</button></p>
        <p v-else-if="found?.lookupFailed" class="small mute">{{ tx('在线查询暂时连不上，这里只有自带名单里的结果。') }}</p>
        <p v-else-if="found?.capped" class="small mute">{{ tx('只列出最接近的 {0} 只，多输几个字可以缩小范围。', rows.length) }}</p>
      </template>
      <template v-else>
        <p v-if="error" class="fault" role="alert">{{ error }}<template v-if="listing">{{ tx('下面是 {0} 的数据。', lastUpdated) }}</template></p>
        <p v-else-if="loading && !listing" class="flex mute" role="status"><i class="dot run" />{{ tx('正在取行情') }}</p>
        <p v-else-if="listing?.stale" class="fault" role="alert">{{ tx('行情来源暂时连不上，下面是 {0} 的数据。', lastUpdated) }}</p>
        <div v-if="listing || error" class="flex small mute note">
          <span v-if="listing">{{ summary }}</span>
          <span class="push"><template v-if="listing">{{ tx('{0} 更新', lastUpdated) }}{{ tx('，来自 {0}', tx(SOURCE_LABEL[listing.source] ?? listing.source)) }}</template></span>
          <button type="button" class="btn slim" :disabled="loading" @click="loadList(true)">{{ loading ? tx('更新中') : tx('刷新') }}</button>
        </div>
      </template>

      <div v-if="rows.length" class="scroll-x" :class="{ old: wanted && searching }">
        <table class="grid-table">
          <thead>
            <tr><th>{{ tx('名称') }}</th><th class="r">{{ tx('现价') }}</th><th class="r amount">{{ tx('涨跌额') }}</th><th class="r">{{ tx('涨跌幅') }}</th><th class="r size">{{ tx('成交量') }}</th><th v-if="!wanted" class="r size">{{ activeTab === 'us' ? tx('市值') : tx('成交额') }}</th><th /></tr>
          </thead>
          <tbody>
            <tr v-for="stock in rows" :key="stock.symbol">
              <td class="who">{{ title(stock) }}<span class="small mute">{{ code(stock.symbol) }}<template v-if="wanted">{{ ' ' }}{{ tx(MARKET_LABEL[stock.market]) }}</template></span></td>
              <td class="r num">{{ stock.price === null ? tx('无') : stock.price.toFixed(digits(stock)) }}</td>
              <td class="r num amount">{{ signed(stock.change, digits(stock)) }}</td>
              <td class="r"><span class="num move" :class="trend(stock.changePercent ?? 0)">{{ signed(stock.changePercent, 2, '%') }}</span></td>
              <td class="r size">{{ formatNumber(stock.volume) }}</td>
              <td v-if="!wanted" class="r size">{{ formatNumber(activeTab === 'us' ? stock.marketCap : stock.turnover) }}</td>
              <td class="r acts"><button v-if="watching" type="button" class="quiet" :aria-pressed="!!mine(stock.symbol)" :disabled="held(stock.symbol)" :aria-label="tx('关注{0}', title(stock))" @click="emit('watch', mine(stock.symbol) ?? stock.symbol, !mine(stock.symbol))">{{ held(stock.symbol) ? tx('已持有') : mine(stock.symbol) ? tx('已关注') : tx('关注') }}</button><button type="button" class="quiet" :aria-label="tx('分析{0}', title(stock))" @click="emit('analyze', stock.symbol, title(stock))">{{ tx('分析') }}</button></td>
            </tr>
          </tbody>
        </table>
      </div>

      <template v-if="!wanted && listing">
        <p v-if="moreError" class="fault" role="alert">{{ moreError }}</p>
        <button v-if="listing.hasMore" type="button" class="btn more" :disabled="loadingMore || loading" @click="loadMore">{{ loadingMore ? tx('正在取行情') : moreError ? tx('重试') : tx('再看一些') }}</button>
      </template>
    </div>
  </div>
</template>

<style scoped>
.scroll-x, .fault, p, .note, .more { margin-top: 18px; }
.find { width: 300px; }
.old { opacity: 0.45; }
td { white-space: nowrap; }
.who { white-space: normal; min-width: 130px; line-height: 1.4; }
.who span { display: block; }
.acts button + button { margin-left: 14px; }
.grid-table :is(th, td):last-child { padding-right: 0; }
/* On a phone the percentage matters more than the amount. */
@media (max-width: 720px) {
  .amount { display: none; }
  .find { width: 100%; }
}
/* Leaves room for the button without scrolling sideways. */
@media (max-width: 480px) { .size { display: none; } }
</style>
