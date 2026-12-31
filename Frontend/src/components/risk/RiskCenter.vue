<script setup lang="ts">
/** 风险指挥中心：首页是一次审查的整条链；逐条的预警、规则和历史回放是旁边的页，导入是弹窗。 */
import { defineAsyncComponent, onActivated, onDeactivated, ref, watch } from 'vue';
import { tx } from '../../utils/i18n';
import { opened, requested } from '../../utils/risk';
import ImportDialog from './ImportDialog.vue';
import ReviewBoard from './ReviewBoard.vue';
import Workspace from './Workspace.vue';

const Replay = defineAsyncComponent(() => import('../../replay/Replay.vue'));
const SourcePanel = defineAsyncComponent(() => import('./SourcePanel.vue'));
const emit = defineEmits<{ studio: [] }>();
type Page = 'review' | 'desk' | 'rules' | 'replay';
const PAGES: [Page, string][] = [['review', '审查'], ['desk', '预警'], ['rules', '规则与数据'], ['replay', '历史回放']];
const KINDS: [string, string][] = [['grading', '分级规则'], ['transaction', '银行流水'], ['payment', '付款指令'], ['financials', '经营监测']];
const page = ref<Page>('review');
const kind = ref('grading');
const importing = ref(false);
const desk = ref<InstanceType<typeof Workspace>>();
watch([requested, opened], ([r, o]) => { if (!r && !o) return; page.value = 'desk'; importing.value = false; });
function list(category: string) {
  page.value = 'desk';
  desk.value?.only(category);
}
const visible = ref(true);
onActivated(() => (visible.value = true));
onDeactivated(() => (visible.value = false));
</script>

<template>
  <div class="center">
    <nav class="flex" :aria-label="tx('风险指挥中心')">
      <button v-for="[id, name] in PAGES" :key="id" type="button" class="page" :aria-current="page === id ? 'page' : undefined" @click="page = id">{{ tx(name) }}</button>
      <button v-if="page === 'desk'" type="button" class="btn slim push" @click="desk?.home()">{{ tx('新会诊') }}</button>
      <button type="button" class="btn slim main" :class="{ push: page !== 'desk' }" @click="importing = true">{{ tx('导入') }}</button>
    </nav>
    <ReviewBoard v-show="page === 'review'" :shown="page === 'review' && visible && !importing" @import="importing = true" @list="list" @open="opened = $event" @rules="(page = 'rules'), (kind = 'grading')" />
    <Workspace ref="desk" v-show="page === 'desk'" @rules="(page = 'rules'), (kind = 'grading')" :shown="page === 'desk' && visible && !importing" @studio="emit('studio')" />
    <div v-if="page === 'rules'" class="sources">
      <aside role="tablist" :aria-label="tx('规则与数据')">
        <button v-for="[id, name] in KINDS" :key="id" type="button" role="tab" :aria-selected="kind === id" @click="kind = id">{{ tx(name) }}</button>
      </aside>
      <!-- 切走后保留没提交的备注 -->
      <div class="view"><KeepAlive><SourcePanel :key="kind" :kind="kind" /></KeepAlive></div>
    </div>
    <Replay v-if="page === 'replay' && visible" embedded />
    <ImportDialog v-if="importing" @close="importing = false" />
  </div>
</template>

<style scoped>
.center { flex: 1; min-width: 0; min-height: 0; display: flex; flex-direction: column; }
nav { flex: none; padding: 8px 22px; border-bottom: 1px solid var(--line); }
.page { padding: 6px 14px; border-radius: 16px; color: var(--mute); }
.page:hover { color: var(--fg); }
.page[aria-current] { background: var(--soft); color: var(--fg); font-weight: 500; }
.sources { flex: 1; min-height: 0; display: flex; }
aside { width: 180px; flex: none; display: flex; flex-direction: column; gap: 2px; padding: 18px 12px; border-right: 1px solid var(--line); }
aside button { padding: 9px 14px; border-radius: 10px; text-align: left; white-space: nowrap; }
aside button:hover, aside [aria-selected="true"] { background: var(--soft); }
@media (max-width: 860px) {
  .sources { flex-direction: column; }
  aside { width: auto; flex-direction: row; overflow-x: auto; border: 0; border-bottom: 1px solid var(--line); padding: 8px 12px; }
}
</style>
