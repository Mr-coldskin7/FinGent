<script setup lang="ts">
/** 市场动态：新闻、行情、宏观数据，都是用来知道外面发生了什么。 */
import { defineAsyncComponent, onMounted, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { listHoldings, removeHolding, saveHolding } from '../../utils/holdings';
import { tx } from '../../utils/i18n';
import { marketTab, newsTopic, type MarketTab } from '../../utils/news';
import MarketPanel from '../MarketPanel.vue';
import NewsFeed from './NewsFeed.vue';

const MacroPanel = defineAsyncComponent(() => import('../MacroPanel.vue'));
const emit = defineEmits<{ analyze: [symbol: string, name: string]; consult: [event: Record<string, unknown>, title: string] }>();
const TABS: [MarketTab, string][] = [['news', '新闻'], ['quotes', '行情'], ['macro', '宏观']];

/** 代码 -> 是否有股数；有股数的不能在这里取消关注 */
const watching = ref<Record<string, boolean>>();
const error = ref('');
async function load() {
  watching.value = Object.fromEntries((await listHoldings()).map((h) => [h.symbol, !!h.shares]));
}
async function watchStock(symbol: string, on: boolean) {
  error.value = '';
  try {
    await (on ? saveHolding({ query: symbol, agent_sees: false }) : removeHolding(symbol));
    await load();
  } catch (e) {
    error.value = friendlyError(e);
  }
}
function toNews(topic: string) {
  newsTopic.value = topic;
  marketTab.value = 'news';
}
onMounted(() => load().catch(() => {}));
</script>

<template>
  <div class="view">
    <div class="pad">
      <div class="tabs main-tabs" role="tablist" :aria-label="tx('市场动态')">
        <button v-for="[id, name] in TABS" :key="id" type="button" role="tab" :aria-selected="marketTab === id" @click="marketTab = id">{{ tx(name) }}</button>
      </div>
      <p v-if="error" class="fault" role="alert">{{ error }}</p>
      <NewsFeed v-if="marketTab === 'news'" @consult="(e, t) => emit('consult', e, t)" @macro="marketTab = 'macro'" />
      <MarketPanel v-else-if="marketTab === 'quotes'" bare :watching="watching" @watch="watchStock" @analyze="(s, n) => emit('analyze', s, n)" />
      <MacroPanel v-else bare @news="toNews" @analyze="(s, n) => emit('analyze', s, n)" />
    </div>
  </div>
</template>

<style scoped>
.main-tabs { gap: 26px; margin-bottom: 18px; border-bottom: 1px solid var(--line); }
.main-tabs button { font: 400 20px/1.3 var(--serif); min-height: 44px; margin-bottom: -1px; border-bottom: 2px solid transparent; }
.main-tabs [aria-selected="true"] { border-color: var(--fg); }
.fault { margin-bottom: 14px; }
</style>
