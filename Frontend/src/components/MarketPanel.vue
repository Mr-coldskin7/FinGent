<script lang="ts">
// 模块级缓存：组件卸载（切换到其它页面）后再回来仍能立即显示上一次的数据
export interface MarketStockRow {
  symbol: string;
  name: string;
  price: number;
  change: number;
  changePercent: number;
  volume: number;
  turnover?: number;
  high?: number;
  low?: number;
  open?: number;
  prevClose?: number;
  dayHigh?: number;
  dayLow?: number;
  yearHigh?: number;
  yearLow?: number;
  marketCap?: number;
}
const marketCache: Record<string, { data: MarketStockRow[]; timestamp: number; source: string }> = {};

// 数据来源显示名：后端 source 字段（美股 tiingo / yahoo，港股 yahoo），A 股固定 AKShare
const SOURCE_LABEL: Record<string, string> = { tiingo: 'Tiingo', yahoo: 'Yahoo Finance', akshare: 'AKShare' };
</script>

<script setup lang="ts">
import { tx } from '../utils/i18n';
import { API_BASE, apiFetch } from '../utils/api';
import { friendlyError } from '../utils/errors';
import { trend } from '../utils/theme';
import { ref, onMounted, watch } from 'vue';

const emit = defineEmits<{
  analyze: [symbol: string, name: string];
}>();

const CACHE_TTL = 30000; // 30 秒内视为新鲜，不重复请求

const activeTab = ref<'zh' | 'us' | 'hk'>('zh');
const stocks = ref<MarketStockRow[]>([]);
const loading = ref(false);     // 仅"没有任何可显示数据"时显示加载态
const refreshing = ref(false);  // 已有数据时的后台静默刷新，不遮挡内容
const error = ref('');
const lastUpdated = ref('');
const dataStale = ref(false);
const dataSource = ref('');

function showCached(key: string): boolean {
  const entry = marketCache[key];
  if (!entry) return false;
  stocks.value = entry.data;
  lastUpdated.value = new Date(entry.timestamp).toLocaleTimeString('zh-CN');
  dataSource.value = entry.source;
  return true;
}

async function fetchMarketData(force = false) {
  const key = activeTab.value;
  const entry = marketCache[key];
  const fresh = !!entry && Date.now() - entry.timestamp < CACHE_TTL;

  // 有旧数据：立即显示，不等待网络
  if (entry) showCached(key);
  else {
    stocks.value = [];
    lastUpdated.value = dataSource.value = '';
  }

  error.value = '';
  loading.value = refreshing.value = dataStale.value = false;
  if (fresh && !force) return;

  if (entry) refreshing.value = true;
  else loading.value = true;
  try {
    const res = await apiFetch(`${API_BASE}/api/v1/market?market=${key}&limit=50`);
    const data = await res.json();
    if (activeTab.value !== key) return; // 用户已切换市场，丢弃过期结果
    if (data.success) {
      const source = tx(SOURCE_LABEL[data.source] ?? '') || (key === 'zh' ? 'AKShare' : data.source || '');
      marketCache[key] = { data: data.stocks || [], timestamp: Date.now(), source };
      showCached(key);
      dataStale.value = !!data.stale;
    } else if (entry) dataStale.value = true;
    else error.value = data.error || tx('获取数据失败');
  } catch (e: any) {
    if (activeTab.value !== key) return;
    if (entry) dataStale.value = true;
    else error.value = friendlyError(e);
  } finally {
    // A newer request for another market owns the indicators now.
    if (activeTab.value === key) loading.value = refreshing.value = false;
  }
}

function formatNumber(num: number): string {
  if (num >= 1e12) return tx('{0} 万亿', (num / 1e12).toFixed(2));
  if (num >= 1e8) return tx('{0} 亿', (num / 1e8).toFixed(2));
  if (num >= 1e4) return tx('{0} 万', (num / 1e4).toFixed(2));
  return num.toLocaleString('zh-CN');
}
const signed = (n: number, unit = '') => `${n > 0 ? '+' : n < 0 ? '−' : ''}${Math.abs(n).toFixed(2)}${unit}`;
const code = (symbol: string) => symbol.replace(/^(sh|sz|bj)(?=\d{6}$)/i, '');

const MARKETS = [['zh', 'A 股'], ['us', '美股'], ['hk', '港股']] as const;

watch(activeTab, () => {
  fetchMarketData();
});

onMounted(() => {
  fetchMarketData();
});
</script>

<template>
  <div class="view">
    <div class="pad">
      <div class="flex">
        <div class="tabs" role="tablist" :aria-label="tx('市场')">
          <button v-for="[id, label] in MARKETS" :key="id" type="button" role="tab" :aria-selected="activeTab === id" @click="activeTab = id"><i class="dot" />{{ tx(label) }}</button>
        </div>
        <span v-if="lastUpdated" class="push small mute">{{ tx('{0} 更新', lastUpdated) }}<template v-if="dataSource">{{ tx('，来自 {0}', dataSource) }}</template><template v-if="dataStale">{{ tx('，数据源暂时不可用，这是上一次的数据') }}</template></span>
        <button type="button" class="btn slim" :class="{ push: !lastUpdated }" :disabled="loading || refreshing" @click="fetchMarketData(true)">{{ loading || refreshing ? tx('更新中') : tx('刷新') }}</button>
      </div>

      <p v-if="error" class="fault" role="alert">{{ error }}</p>
      <p v-else-if="loading && !stocks.length" class="flex mute" role="status"><i class="dot run" />{{ tx('正在取行情') }}</p>
      <p v-else-if="!stocks.length" class="mute">{{ tx('暂时没有行情数据。') }}</p>

      <div v-else class="scroll-x">
        <table class="grid-table">
          <thead>
            <tr><th>{{ tx('名称') }}</th><th class="r">{{ tx('现价') }}</th><th class="r">{{ tx('涨跌额') }}</th><th class="r">{{ tx('涨跌幅') }}</th><th class="r">{{ tx('成交量') }}</th><th v-if="activeTab === 'zh'" class="r">{{ tx('成交额') }}</th><th v-if="activeTab === 'us'" class="r">{{ tx('市值') }}</th><th /></tr>
          </thead>
          <tbody>
            <tr v-for="stock in stocks" :key="stock.symbol">
              <td class="who">{{ stock.name }}<span class="small mute">{{ code(stock.symbol) }}</span></td>
              <td class="r num">{{ stock.price.toFixed(2) }}</td>
              <td class="r num">{{ signed(stock.change) }}</td>
              <td class="r"><span class="num move" :class="trend(stock.changePercent)">{{ signed(stock.changePercent, '%') }}</span></td>
              <td class="r">{{ stock.volume ? formatNumber(stock.volume) : tx('无') }}</td>
              <td v-if="activeTab === 'zh'" class="r">{{ stock.turnover ? formatNumber(stock.turnover) : tx('无') }}</td>
              <td v-if="activeTab === 'us'" class="r">{{ stock.marketCap ? formatNumber(stock.marketCap) : tx('无') }}</td>
              <td class="r"><button type="button" class="quiet" :aria-label="tx('分析{0}', stock.name)" @click="emit('analyze', stock.symbol, stock.name)">{{ tx('分析') }}</button></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>

<style scoped>
.scroll-x, .fault, p { margin-top: 18px; }
td { white-space: nowrap; }
.who { white-space: normal; min-width: 130px; line-height: 1.4; }
.who span { display: block; }
.grid-table :is(th, td):last-child { padding-right: 0; }
/* On a phone the percentage matters more than the amount. */
@media (max-width: 720px) { .grid-table :is(th, td):nth-child(3) { display: none; } }
</style>
