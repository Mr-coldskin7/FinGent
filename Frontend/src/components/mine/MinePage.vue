<script setup lang="ts">
/** 我的：股票、关注的主题、收藏的内容。 */
import { computed, onMounted } from 'vue';
import { tx } from '../../utils/i18n';
import { loadMine, mineError, mineTab, stars, topics } from '../../utils/mine';
import HoldingsPanel from '../HoldingsPanel.vue';
import StarList from './StarList.vue';
import TopicList from './TopicList.vue';

const emit = defineEmits<{ consult: [event: Record<string, unknown>, title: string]; analyze: [symbol: string, name: string]; alert: [id: string]; macro: [] }>();
const tab = mineTab;
type Tab = typeof mineTab.value;
const tabs = computed<[Tab, string, number][]>(() => [['stocks', '股票', 0], ['topics', '关注的主题', topics.value.length], ['stars', '收藏', stars.value.length]]);
onMounted(loadMine);
</script>

<template>
  <div class="view">
    <div class="pad">
      <div class="tabs main-tabs" role="tablist" :aria-label="tx('我的')">
        <button v-for="[id, name, n] in tabs" :key="id" type="button" role="tab" :aria-selected="tab === id" @click="tab = id">{{ tx(name) }}<span v-if="n" class="small mute">{{ n }}</span></button>
      </div>
      <p v-if="mineError" class="fault" role="alert">{{ mineError }}</p>
      <HoldingsPanel v-if="tab === 'stocks'" bare @consult="(e, t) => emit('consult', e, t)" @analyze="(s, n) => emit('analyze', s, n)" />
      <TopicList v-else-if="tab === 'topics'" @consult="(e, t) => emit('consult', e, t)" @macro="emit('macro')" />
      <StarList v-else @alert="emit('alert', $event)" @macro="emit('macro')" />
    </div>
  </div>
</template>

<style scoped>
.main-tabs { gap: 26px; margin-bottom: 18px; border-bottom: 1px solid var(--line); }
.main-tabs button { gap: 6px; font: 400 20px/1.3 var(--serif); min-height: 44px; margin-bottom: -1px; border-bottom: 2px solid transparent; }
.main-tabs [aria-selected="true"] { border-color: var(--fg); }
.fault { margin-bottom: 14px; }
</style>
