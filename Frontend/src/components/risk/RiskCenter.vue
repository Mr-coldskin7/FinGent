<script setup lang="ts">
/** 风险指挥中心：默认是风险总览，所有来源的预警都在那里；其余标签各管一个来源或一场会诊。 */
import { tx } from '../../utils/i18n';
import { defineAsyncComponent, onActivated, onDeactivated, ref, watch } from 'vue';
import { opened, requested } from '../../utils/risk';
import LiveDesk from './LiveDesk.vue';
import Overview from './Overview.vue';

const Replay = defineAsyncComponent(() => import('../../replay/Replay.vue'));
const AmlPanel = defineAsyncComponent(() => import('./AmlPanel.vue'));
const PaymentPanel = defineAsyncComponent(() => import('./PaymentPanel.vue'));
const FinancialsPanel = defineAsyncComponent(() => import('./FinancialsPanel.vue'));
const RssPanel = defineAsyncComponent(() => import('./RssPanel.vue'));
const tab = ref<'all' | 'live' | 'aml' | 'payment' | 'financials' | 'rss' | 'replay'>(requested.value ? 'live' : 'all');
watch(requested, (r) => r && (tab.value = 'live'));
watch(opened, (id) => id && (tab.value = 'all'));
const visible = ref(true);
onActivated(() => (visible.value = true));
onDeactivated(() => (visible.value = false));
</script>

<template>
  <div class="center">
    <nav class="tabs" role="tablist" :aria-label="tx('风险指挥中心')">
      <button type="button" role="tab" :aria-selected="tab === 'all'" @click="tab = 'all'"><i class="dot" />{{ tx('风险总览') }}</button>
      <button type="button" role="tab" :aria-selected="tab === 'live'" @click="tab = 'live'"><i class="dot" />{{ tx('现场会诊') }}</button>
      <button type="button" role="tab" :aria-selected="tab === 'aml'" @click="tab = 'aml'"><i class="dot" />{{ tx('可疑交易') }}</button>
      <button type="button" role="tab" :aria-selected="tab === 'payment'" @click="tab = 'payment'"><i class="dot" />{{ tx('付款指令') }}</button>
      <button type="button" role="tab" :aria-selected="tab === 'financials'" @click="tab = 'financials'"><i class="dot" />{{ tx('经营监测') }}</button>
      <button type="button" role="tab" :aria-selected="tab === 'rss'" @click="tab = 'rss'"><i class="dot" />{{ tx('信息源') }}</button>
      <button type="button" role="tab" :aria-selected="tab === 'replay'" @click="tab = 'replay'"><i class="dot" />{{ tx('历史回放') }}</button>
    </nav>
    <LiveDesk v-show="tab === 'live'" />
    <!-- 切走后保留筛选条件、没提交的复核备注和没保存的信息源 -->
    <KeepAlive><Overview v-if="tab === 'all'" /><AmlPanel v-else-if="tab === 'aml'" /><PaymentPanel v-else-if="tab === 'payment'" /><FinancialsPanel v-else-if="tab === 'financials'" /><RssPanel v-else-if="tab === 'rss'" /></KeepAlive>
    <Replay v-if="tab === 'replay' && visible" embedded />
  </div>
</template>

<style scoped>
.center { flex: 1; min-width: 0; min-height: 0; display: flex; flex-direction: column; }
nav { flex: none; overflow-x: auto; white-space: nowrap; padding: 4px 22px; border-bottom: 1px solid var(--line); }
</style>
