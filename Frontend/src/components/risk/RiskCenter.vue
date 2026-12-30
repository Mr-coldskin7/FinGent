<script setup lang="ts">
/** 风险指挥中心：默认是现场会诊；历史事件回放是另一个标签，只在打开时加载。 */
import { tx } from '../../utils/i18n';
import { defineAsyncComponent, onActivated, onDeactivated, ref, watch } from 'vue';
import { requested } from '../../utils/risk';
import LiveDesk from './LiveDesk.vue';

const Replay = defineAsyncComponent(() => import('../../replay/Replay.vue'));
const tab = ref<'live' | 'replay'>('live');
watch(requested, (r) => r && (tab.value = 'live'));
const visible = ref(true);
onActivated(() => (visible.value = true));
onDeactivated(() => (visible.value = false));
</script>

<template>
  <div class="center">
    <nav class="tabs" role="tablist" :aria-label="tx('风险指挥中心')">
      <button type="button" role="tab" :aria-selected="tab === 'live'" @click="tab = 'live'"><i class="dot" />{{ tx('现场会诊') }}</button>
      <button type="button" role="tab" :aria-selected="tab === 'replay'" @click="tab = 'replay'"><i class="dot" />{{ tx('历史回放') }}</button>
    </nav>
    <LiveDesk v-show="tab === 'live'" />
    <Replay v-if="tab === 'replay' && visible" embedded />
  </div>
</template>

<style scoped>
.center { flex: 1; min-width: 0; min-height: 0; display: flex; flex-direction: column; }
nav { flex: none; padding: 4px 22px; border-bottom: 1px solid var(--line); }
</style>
