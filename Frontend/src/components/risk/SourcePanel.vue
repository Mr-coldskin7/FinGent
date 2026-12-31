<script setup lang="ts">
/** 一个数据源的设置和内容，或者分级规则（kind = grading）。编排页的侧栏和风险指挥中心的“数据来源”用的是同一个。 */
import { defineAsyncComponent, ref } from 'vue';
import { tx } from '../../utils/i18n';
import { SOURCES } from '../../utils/workflow';
import ImportPanel from './ImportPanel.vue';
import RulesForm from './RulesForm.vue';

const AmlPanel = defineAsyncComponent(() => import('./AmlPanel.vue'));
const PaymentPanel = defineAsyncComponent(() => import('./PaymentPanel.vue'));
const FinancialsPanel = defineAsyncComponent(() => import('./FinancialsPanel.vue'));
const RssPanel = defineAsyncComponent(() => import('./RssPanel.vue'));
defineProps<{ kind: string }>();
/** 导入或删除之后重新读取下面的内容 */
const round = ref(0);
</script>

<template>
  <div class="panel">
    <div class="own">
      <p v-if="SOURCES[kind]" class="mute">{{ tx(SOURCES[kind]!.about) }}</p>
      <template v-if="kind === 'grading'"><p class="mute">{{ tx('会诊结束后按这些规则加分，再按总分定等级。只影响你的账号。') }}</p><RulesForm section="grading" /></template>
      <ImportPanel v-else-if="kind === 'transaction'" kind="transactions" @changed="round++" />
      <ImportPanel v-else-if="kind === 'payment'" kind="payments" @changed="round++" />
      <template v-else-if="kind === 'note'"><ImportPanel kind="companies" /><ImportPanel kind="holdings" /></template>
      <p v-else-if="kind === 'alert'" class="small mute">{{ tx('由哨兵巡检、导入的数据和你的信息源自动产生，不需要设置。会诊时取最近 30 天内相关的。') }}</p>
      <p v-else-if="kind === 'relation'" class="small mute">{{ tx('来自公司年报里披露的供应关系，保存在 config/relations.yaml。') }}</p>
      <details v-if="kind === 'transaction' || kind === 'payment'" class="fold"><summary>{{ tx('修改报警规则') }}</summary><RulesForm class="form" :section="kind === 'payment' ? 'payments' : 'aml'" @saved="round++" /></details>
    </div>
    <AmlPanel v-if="kind === 'transaction'" :key="round" />
    <PaymentPanel v-else-if="kind === 'payment'" :key="round" />
    <FinancialsPanel v-else-if="kind === 'financials'" />
    <RssPanel v-else-if="kind === 'feed'" />
  </div>
</template>

<style scoped>
.panel { container-type: inline-size; }
.own { display: flex; flex-direction: column; gap: 26px; max-width: 760px; padding: 18px 32px 8px; }
.form { padding: 14px 0; }
.panel :deep(.pad) { padding-top: 18px; }
@container (max-width: 560px) {
  .own { padding-inline: 20px; }
  .panel :deep(.pad) { padding-inline: 20px; }
}
</style>
