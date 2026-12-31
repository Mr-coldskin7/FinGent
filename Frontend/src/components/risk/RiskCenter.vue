<script setup lang="ts">
/** 风险指挥中心：预警和它的会诊链路在一页；数据来源和历史回放是旁边的辅助页。 */
import { defineAsyncComponent, onActivated, onDeactivated, ref, watch } from 'vue';
import { tx } from '../../utils/i18n';
import { opened, requested } from '../../utils/risk';
import { SOURCES } from '../../utils/workflow';
import Workspace from './Workspace.vue';

const Replay = defineAsyncComponent(() => import('../../replay/Replay.vue'));
const SourcePanel = defineAsyncComponent(() => import('./SourcePanel.vue'));
const emit = defineEmits<{ studio: [] }>();
const page = ref<'desk' | 'sources' | 'replay'>('desk');
const kind = ref('payment');
watch([requested, opened], ([r, o]) => { if (r || o) page.value = 'desk'; });
const visible = ref(true);
onActivated(() => (visible.value = true));
onDeactivated(() => (visible.value = false));
</script>

<template>
  <div class="center">
    <nav class="flex">
      <template v-if="page === 'desk'">
        <button type="button" class="btn slim push" @click="page = 'sources'">{{ tx('设置与导入') }}</button>
        <button type="button" class="quiet small" @click="page = 'replay'">{{ tx('历史回放') }}</button>
      </template>
      <template v-else><button type="button" class="quiet" @click="page = 'desk'">{{ tx('返回会诊') }}</button><b>{{ page === 'sources' ? tx('设置与导入') : tx('历史回放') }}</b></template>
    </nav>
    <Workspace v-show="page === 'desk'" @rules="(page = 'sources'), (kind = 'grading')" :shown="page === 'desk' && visible" @studio="emit('studio')" />
    <div v-if="page === 'sources'" class="sources">
      <aside role="tablist" :aria-label="tx('设置与导入')">
        <button v-for="(s, id) in SOURCES" :key="id" type="button" role="tab" :aria-selected="kind === id" @click="kind = id">{{ tx(s.label) }}</button>
        <button type="button" role="tab" :aria-selected="kind === 'grading'" @click="kind = 'grading'">{{ tx('分级规则') }}</button>
      </aside>
      <!-- 切走后保留没提交的备注和没保存的信息源 -->
      <div class="view"><KeepAlive><SourcePanel :key="kind" :kind="kind" /></KeepAlive></div>
    </div>
    <Replay v-if="page === 'replay' && visible" embedded />
  </div>
</template>

<style scoped>
.center { flex: 1; min-width: 0; min-height: 0; display: flex; flex-direction: column; }
nav { flex: none; padding: 8px 22px; border-bottom: 1px solid var(--line); }
nav b { font-weight: 500; }
.sources { flex: 1; min-height: 0; display: flex; }
aside { width: 180px; flex: none; display: flex; flex-direction: column; gap: 2px; padding: 18px 12px; border-right: 1px solid var(--line); }
aside button { padding: 9px 14px; border-radius: 10px; text-align: left; white-space: nowrap; }
aside button:hover, aside [aria-selected="true"] { background: var(--soft); }
@media (max-width: 860px) {
  .sources { flex-direction: column; }
  aside { width: auto; flex-direction: row; overflow-x: auto; border: 0; border-bottom: 1px solid var(--line); padding: 8px 12px; }
}
</style>
