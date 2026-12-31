<script setup lang="ts">
/** 预警列表，只负责显示。 */
import { tx } from '../../utils/i18n';
import { plainTitle, statusText, type Alert } from '../../utils/risk';
import RiskDots from '../dots/RiskDots.vue';

defineProps<{ alerts: Alert[] }>();
defineEmits<{ open: [id: string] }>();
</script>

<template>
  <ul class="alerts">
    <li v-for="a in alerts" :key="a.alert_id">
      <button type="button" data-testid="alert-row" @click="$emit('open', a.alert_id)">
        <RiskDots :level="a.risk_level" />
        <span class="grow">
          <b>{{ plainTitle(a) }}</b>
          <span class="small mute">{{ tx(a.category_label ?? '其他') }} · {{ a.created_at.slice(0, 16).replace('T', ' ') }} · {{ a.consulted ? tx('已会诊') : tx('未会诊') }}</span>
        </span>
        <span v-if="a.is_simulated" class="tag">{{ tx('模拟数据') }}</span>
        <span class="small state" :class="{ mute: a.status !== 'pending' }">{{ tx(statusText(a)) }}</span>
      </button>
    </li>
  </ul>
</template>

<style scoped>
.alerts { list-style: none; }
button { display: flex; align-items: center; gap: 14px; width: 100%; padding: 13px 0; border-bottom: 1px solid var(--line); }
button:hover b { text-decoration: underline; text-underline-offset: 4px; }
.grow { flex: 1; min-width: 0; }
b { display: block; font-weight: 500; overflow-wrap: anywhere; }
.tag { padding: 1px 8px; border: 1px solid var(--fg); border-radius: 999px; font-size: 12px; font-weight: 600; white-space: nowrap; }
@media (max-width: 720px) {
  button { flex-wrap: wrap; gap: 8px 12px; }
  .grow { flex-basis: calc(100% - 60px); }
}
</style>
