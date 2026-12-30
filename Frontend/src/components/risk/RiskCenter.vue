<script setup lang="ts">
/** 风险指挥中心：默认是现场会诊；可疑交易、信息源和历史回放是另外的标签，只在打开时加载。 */
import { tx } from '../../utils/i18n';
import { defineAsyncComponent, onActivated, onDeactivated, ref, watch } from 'vue';
import { requested } from '../../utils/risk';
import LiveDesk from './LiveDesk.vue';

const Replay = defineAsyncComponent(() => import('../../replay/Replay.vue'));
const AmlPanel = defineAsyncComponent(() => import('./AmlPanel.vue'));
const RssPanel = defineAsyncComponent(() => import('./RssPanel.vue'));
const tab = ref<'live' | 'aml' | 'rss' | 'replay'>('live');
watch(requested, (r) => r && (tab.value = 'live'));
const visible = ref(true);
onActivated(() => (visible.value = true));
onDeactivated(() => (visible.value = false));
</script>

<template>
  <div class="center">
    <nav class="tabs" role="tablist" :aria-label="tx('风险指挥中心')">
      <button type="button" role="tab" :aria-selected="tab === 'live'" @click="tab = 'live'"><i class="dot" />{{ tx('现场会诊') }}</button>
      <button type="button" role="tab" :aria-selected="tab === 'aml'" @click="tab = 'aml'"><i class="dot" />{{ tx('可疑交易') }}</button>
      <button type="button" role="tab" :aria-selected="tab === 'rss'" @click="tab = 'rss'"><i class="dot" />{{ tx('信息源') }}</button>
      <button type="button" role="tab" :aria-selected="tab === 'replay'" @click="tab = 'replay'"><i class="dot" />{{ tx('历史回放') }}</button>
    </nav>
    <LiveDesk v-show="tab === 'live'" />
    <!-- 切走后保留没提交的复核备注和没保存的信息源 -->
    <KeepAlive><AmlPanel v-if="tab === 'aml'" /><RssPanel v-else-if="tab === 'rss'" /></KeepAlive>
    <Replay v-if="tab === 'replay' && visible" embedded />
  </div>
</template>

<style scoped>
.center { flex: 1; min-width: 0; min-height: 0; display: flex; flex-direction: column; }
nav { flex: none; overflow-x: auto; white-space: nowrap; padding: 4px 22px; border-bottom: 1px solid var(--line); }
</style>
