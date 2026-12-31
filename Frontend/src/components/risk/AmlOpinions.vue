<script setup lang="ts">
/** 可疑交易会诊的结论：建议、带交易编号的理由，以及每个角色的意见。没有买卖投票。 */
import { tr, tx } from '../../utils/i18n';
import type { AmlResult } from '../../utils/risk';

defineProps<{ result: AmlResult }>();
</script>

<template>
  <div class="aml-result" data-testid="aml-result">
    <p><b>{{ tx(result.recommendation) }}</b> <span class="mute">{{ tr(result.summary) }}</span></p>
    <ul><li v-for="(r, i) in result.reasons" :key="i">{{ r.text }} <span class="small mute">{{ r.tx_ids.join(tx('、')) }}</span></li></ul>
    <template v-if="result.missing.length"><p class="small mute">{{ tx('还需要的资料') }}</p><ul><li v-for="m in result.missing" :key="m">{{ m }}</li></ul></template>
    <details v-for="o in result.opinions" :key="o.agent" class="fold">
      <summary><i class="dot" :class="o.recommendation ? 'on' : 'off'" /> {{ tr(o.agent_label) }}{{ tx('，') }}{{ o.recommendation ? tx(o.recommendation) : tx('没有完成') }}</summary>
      <p v-if="!o.recommendation" class="fault">{{ tr(o.error) }}</p>
      <template v-else>
        <p>{{ o.summary }}</p>
        <ul><li v-for="(r, i) in o.reasons" :key="i">{{ r.text }} <span class="small mute">{{ r.tx_ids.join(tx('、')) }}</span></li></ul>
        <p v-if="o.rejected_tx_ids.length" class="small mute">{{ tx('引用了不在案例中的交易，相关理由已去掉：{0}', o.rejected_tx_ids.join(tx('、'))) }}</p>
      </template>
    </details>
    <p class="small mute">{{ tx('会诊只给建议。风险等级由规则决定，是否上报由人决定。') }}</p>
  </div>
</template>

<style scoped>
.aml-result { display: flex; flex-direction: column; gap: 10px; overflow-wrap: anywhere; }
ul { padding-left: 18px; }
summary .dot { margin-right: 6px; }
</style>
