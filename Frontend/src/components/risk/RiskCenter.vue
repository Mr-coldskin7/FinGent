<script setup lang="ts">
/** 风险指挥中心：默认是现场会诊；历史事件回放是另一个标签，只在打开时加载。 */
import { defineAsyncComponent, onActivated, onDeactivated, ref } from 'vue';
import LiveDesk from './LiveDesk.vue';

const Replay = defineAsyncComponent(() => import('../../replay/Replay.vue'));
const tab = ref<'live' | 'replay'>('live');
const visible = ref(true);
onActivated(() => (visible.value = true));
onDeactivated(() => (visible.value = false));
</script>

<template>
  <div class="center">
    <nav role="tablist" aria-label="风险指挥中心">
      <button type="button" role="tab" :aria-selected="tab === 'live'" @click="tab = 'live'">现场会诊</button>
      <button type="button" role="tab" :aria-selected="tab === 'replay'" @click="tab = 'replay'">历史回放</button>
    </nav>
    <LiveDesk v-show="tab === 'live'" />
    <Replay v-if="tab === 'replay' && visible" embedded />
  </div>
</template>

<style scoped>
.center { flex: 1; min-width: 0; min-height: 0; display: flex; flex-direction: column; }
nav { display: flex; gap: 1.25rem; padding: 0.75rem 1.25rem 0; border-bottom: 1px solid rgba(255, 255, 255, 0.08); }
nav button { padding: 0.4rem 0 0.65rem; border: 0; border-bottom: 2px solid transparent; background: none; color: rgba(255, 255, 255, 0.5); font: inherit; font-size: 0.92rem; cursor: pointer; }
nav button[aria-selected='true'] { color: #fff; border-color: #fbbf24; }
nav button:focus-visible { outline: 2px solid #fbbf24; }
</style>
