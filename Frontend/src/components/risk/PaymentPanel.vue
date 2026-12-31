<script setup lang="ts">
/** 付款指令：执行前的检查结果。官网没有后端，用 demo 传入数据。 */
import { computed, onActivated, onMounted, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { tr, tx } from '../../utils/i18n';
import { PAYMENT_STATUS, opened, type Level } from '../../utils/risk';
import { call } from '../../utils/studio';
import RiskDots from '../dots/RiskDots.vue';

interface Payment { payment_id: string; payer: string; payee: string; payee_account: string; amount_hkd: number; submitted_at: string; memo: string }
interface Row {
  payment: Payment; held: boolean; risk_level: Level; pressure_words: string[];
  findings: { rule_code: string; label: string; detail: string }[];
  alert_id: string | null; decision: string | null;
}
export interface Checks { disclaimer: string; rules: { rule_code: string; label: string; description: string }[]; payments: Row[] }

const props = defineProps<{ demo?: Checks }>();
const found = ref<Checks | null>(null);
const error = ref('');
const held = computed(() => found.value?.payments.filter((p) => p.held).length ?? 0);

async function load() {
  if (props.demo) { found.value = props.demo; return; }
  try {
    found.value = await call<Checks>('/aml/payments');
    error.value = '';
  } catch (e) {
    error.value = friendlyError(e);
  }
}
const state = (r: Row): string => (r.held ? PAYMENT_STATUS[r.decision ?? ''] ?? '已暂缓，待核实' : '检查通过');
onMounted(load);
// A decision made in the overview must show here.
onActivated(load);
</script>

<template>
  <div class="view">
    <div class="pad">
      <div class="flex"><h2>{{ tx('付款指令') }}</h2><span class="tag">{{ tx('模拟数据') }}</span></div>
      <p class="mute">{{ tx('付款执行之前先检查，有疑点的先暂缓，等人核实后再决定。') }}</p>
      <p v-if="error" class="fault" role="alert">{{ error }}</p>
      <template v-if="found">
        <p class="small mute" role="status">{{ tx('{0} 笔待执行，{1} 笔有疑点', found.payments.length, held) }}</p>
        <article v-for="r in found.payments" :key="r.payment.payment_id" data-testid="payment">
          <div class="flex">
            <h3>{{ r.payment.payee }}</h3><span class="num">HK${{ r.payment.amount_hkd.toLocaleString('en-US') }}</span>
            <span class="push flex"><RiskDots v-if="r.held" :level="r.risk_level" text />{{ tx(state(r)) }}</span>
          </div>
          <p class="small mute">{{ r.payment.payment_id }} · {{ r.payment.submitted_at.slice(0, 16).replace('T', ' ') }} · {{ r.payment.payee_account }}<template v-if="r.payment.memo"> · {{ tx('备注：{0}', r.payment.memo) }}</template></p>
          <ul v-if="r.findings.length"><li v-for="f in r.findings" :key="f.rule_code"><b>{{ tx(f.label) }}</b> <span class="mute">{{ tr(f.detail) }}</span></li></ul>
          <button v-if="r.alert_id && !demo" type="button" class="btn slim" @click="opened = r.alert_id">{{ tx('会诊和处理') }}</button>
        </article>
        <details class="fold"><summary>{{ tx('检查规则') }}</summary><p v-for="x in found.rules" :key="x.rule_code"><b>{{ tx(x.label) }}</b> <span class="mute">{{ tx(x.description) }}</span></p></details>
        <p class="small mute">{{ tx(found.disclaimer) }}</p>
      </template>
    </div>
  </div>
</template>

<style scoped>
article { padding: 18px 0; border-bottom: 1px solid var(--line); display: flex; flex-direction: column; gap: 8px; align-items: flex-start; overflow-wrap: anywhere; }
article .flex { width: 100%; flex-wrap: wrap; }
article .push { width: auto; }
ul { padding-left: 18px; }
.fold { margin: 20px 0 12px; }
.tag { padding: 1px 8px; border: 1px solid var(--fg); border-radius: 999px; font-size: 12px; font-weight: 600; white-space: nowrap; }
</style>
