<script setup lang="ts">
/** 一条预警的完整内容和人工确认。只负责显示：结论交给传入的 decide 保存，没有传就不能操作。 */
import { trend } from '../../utils/theme';
import { tr, tx } from '../../utils/i18n';
import { computed, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { voteLabel } from '../../utils/chat';
import { brief, isCase, plainTitle, statusText, type Alert, type Decision } from '../../utils/risk';
import HundredDots from '../dots/HundredDots.vue';
import RiskDots from '../dots/RiskDots.vue';
import AmlOpinions from './AmlOpinions.vue';
import VoteGrid, { type VoteRow } from '../dots/VoteGrid.vue';

const props = defineProps<{ alert: Alert; withSteps?: boolean; bare?: boolean; decide?: (d: Decision) => Promise<void> }>();

const checked = ref<string[]>(props.alert.human_confirm_items.filter((i) => i.checked).map((i) => i.id));
const note = ref('');
const busy = ref(false);
const error = ref('');
const bankCase = computed(() => isCase(props.alert));
const payment = computed(() => props.alert.category === 'payment');
const ready = computed(() => props.alert.human_confirm_items.every((i) => checked.value.includes(i.id)));
/** 规则基线不是会诊角色，不能当成一票显示 */
const votes = computed(() => props.alert.agent_votes.filter((v) => v.agent !== 'sentinel-rule'));
const rows = computed<VoteRow[]>(() =>
  votes.value.map((v) => ({ name: v.agent, label: v.agent_label, vote: v.vote, status: v.degraded ? 'error' : 'done' })),
);
/** 每个组合一张百点图，直接与间接持有的权重分别相加 */
const exposure = computed(() => {
  const byId = new Map<string, { name: string; direct: number; indirect: number; items: Alert['affected_holdings'] }>();
  for (const h of props.alert.affected_holdings) {
    const p = byId.get(h.portfolio_id) ?? { name: h.portfolio_name || h.portfolio_id, direct: 0, indirect: 0, items: [] };
    p[h.relation === 'direct' ? 'direct' : 'indirect'] += h.weight;
    p.items.push(h);
    byId.set(h.portfolio_id, p);
  }
  return [...byId.values()];
});
const pct = (v: number) => `${(v * 100).toFixed(0)}%`;
const safe = (url: string) => (/^https?:\/\//.test(url) ? url : '');

async function submit(action: Decision['action'], decision?: Decision['decision']) {
  busy.value = true;
  error.value = '';
  try {
    await props.decide!({ action, decision, checked: checked.value, note: note.value });
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <article>
    <h2 v-if="!bare">{{ plainTitle(alert) }}</h2>
    <div v-if="!bare" class="flex">
      <RiskDots :level="alert.risk_level" text />
      <span v-if="alert.is_simulated" class="tag">{{ tx('模拟数据') }}</span>
      <span class="mute">{{ tx(statusText(alert)) }}{{ tx('，') }}{{ alert.created_at.slice(0, 16).replace('T', ' ') }}<template v-if="alert.risk_score !== undefined && !bankCase">{{ tx('，风险分 {0}', alert.risk_score) }}</template></span>
    </div>

    <section><h3>{{ tx('影响分析') }}</h3><p>{{ tr(alert.impact_analysis) }}</p></section>
    <section v-if="alert.risk_drivers?.length"><h3>{{ tx('定级依据') }}</h3><ul><li v-for="d in alert.risk_drivers" :key="d">{{ tr(d) }}</li></ul></section>

    <section v-if="alert.aml_panel"><h3>{{ tx('会诊意见') }}</h3><AmlOpinions :result="alert.aml_panel" /></section>
    <section v-if="rows.length"><h3>{{ tx('各角色意见') }}</h3>
      <VoteGrid :rows="rows">
        <template #default="{ index }">
          <details><summary>{{ votes[index]!.degraded ? tx('未完成，按观望计') : tx('{0}，看理由', voteLabel(votes[index]!.vote)) }}</summary><p>{{ votes[index]!.summary }}</p></details>
        </template>
      </VoteGrid>
    </section>

    <section v-if="alert.action_recommendations.length"><h3>{{ tx('建议动作') }}</h3><ul><li v-for="a in alert.action_recommendations" :key="a">{{ tr(a) }}</li></ul></section>

    <section class="review"><h3>{{ alert.status === 'pending' ? tx('你来决定') : tx('处理结果') }}</h3>
      <slot name="consult" />
      <label v-for="i in alert.human_confirm_items" :key="i.id" class="tick"><input v-model="checked" type="checkbox" :value="i.id" :disabled="alert.status !== 'pending' || !decide" />{{ tr(i.text) }}</label>
      <p v-if="alert.status === 'pending' && !decide" class="mute">{{ tx('待确认') }}</p>
      <template v-else-if="alert.status === 'pending'">
        <input v-model="note" class="field note" maxlength="500" :placeholder="tx('备注（可选）')" :aria-label="tx('备注')" />
        <p v-if="error" class="fault" role="alert">{{ error }}</p>
        <div v-if="bankCase" class="flex">
          <button type="button" class="btn main" :disabled="busy" @click="submit('confirm', 'confirmed_suspicious')">{{ tx(payment ? '拒绝付款' : '确认可疑') }}</button>
          <button type="button" class="btn" :disabled="busy" @click="submit('confirm', 'escalated')">{{ tx(payment ? '升级处理' : '升级合规上报') }}</button>
          <button type="button" class="btn" :disabled="busy" @click="submit('ignore')">{{ tx(payment ? '核实无误，放行' : '标记误报') }}</button>
        </div>
        <div v-else class="flex">
          <button type="button" class="btn main" :disabled="busy || !ready" @click="submit('confirm')">{{ tx('确认预警') }}</button>
          <button type="button" class="btn" :disabled="busy" @click="submit('ignore')">{{ tx('忽略') }}</button>
          <span v-if="!ready" class="small mute">{{ tx('逐条核对后才能确认') }}</span>
        </div>
      </template>
      <p v-else class="mute">{{ tx(statusText(alert)) }}<template v-if="alert.resolution">{{ tx('，') }}{{ alert.resolution.resolved_at.slice(0, 16).replace('T', ' ') }} {{ alert.resolution.note || alert.resolution.reason }}</template></p>
      <slot name="next" />
    </section>

    <section v-if="!bankCase"><h3>{{ tx('受影响的仓位') }}</h3>
      <p v-if="!exposure.length" class="mute">{{ tx('样例组合没有直接或间接持有。') }}</p>
      <div v-for="p in exposure" :key="p.name" class="expo">
        <HundredDots :direct="p.direct" :indirect="p.indirect" />
        <div>
          <p>{{ tr(p.name) }}</p>
          <p class="key"><i class="dot on" />{{ tx('直接持有') }} <span class="num">{{ pct(p.direct) }}</span></p>
          <p class="key"><i class="dot" />{{ tx('间接关联') }} <span class="num">{{ pct(p.indirect) }}</span></p>
        </div>
        <details class="small"><summary class="mute">{{ tx('涉及 {0} 只持仓', p.items.length) }}</summary>
          <p v-for="h in p.items" :key="h.symbol">{{ h.symbol }}{{ tx('，') }}{{ h.relation === 'direct' ? tx('直接') : tx('间接') }} {{ pct(h.weight) }} <span class="mute">{{ tr(h.impact_note) }}</span></p>
        </details>
      </div>
      <p v-if="exposure.length" class="small mute">{{ tx('每个圆点代表组合的 1%。') }}</p>
    </section>

    <section v-if="alert.stress_tests?.length"><h3>{{ tx('压力测试') }}</h3>
      <div v-for="s in alert.stress_tests" :key="s.portfolio_name + s.scenario" class="stress">
        <span>{{ tx('{0}：{1}', tr(s.portfolio_name), tr(s.scenario)) }}<small v-if="s.impacts.length && s.not_counted.length" class="mute">{{ tx('未计入 {0}', s.not_counted.join(tx('、'))) }}</small></span>
        <span class="num move" :class="s.impacts.length ? trend(s.portfolio_impact_pct) : ''">{{ s.impacts.length ? `${s.portfolio_impact_pct < 0 ? '−' : ''}${Math.abs(s.portfolio_impact_pct * 100).toFixed(1)}%` : tx('数据不足') }}</span>
      </div>
    </section>

    <section v-if="alert.evidence.length"><h3>{{ tx('证据') }}</h3>
      <details v-for="e in alert.evidence" :key="e.id" class="fold"><summary>[{{ e.id }}] {{ tr(e.title) || e.source_type }}</summary><p class="mute">{{ e.excerpt }}</p><a v-if="safe(e.url)" :href="e.url" target="_blank" rel="noopener noreferrer">{{ tx('查看来源') }}</a></details>
    </section>

    <section v-if="withSteps && alert.consultation_steps.length"><details class="fold"><summary>{{ alert.consulted === false ? tx('处理过程，{0} 步', alert.consultation_steps.length) : tx('会诊过程，{0} 步', alert.consultation_steps.length) }}</summary>
      <p v-for="(s, i) in alert.consultation_steps" :key="i" class="small"><time class="mute">{{ s.timestamp.slice(11, 19) }}</time> {{ tr(s.agent_label) }}{{ tx('，') }}{{ brief(s).title }} <span class="mute">{{ tr(s.detail) }}</span></p></details>
    </section>

  </article>
</template>

<style scoped>
article { overflow-wrap: anywhere; }
h2 { margin-bottom: 10px; }
h3 { margin-bottom: 12px; }
section { margin-top: 32px; }
section:first-of-type { margin-top: 0; }
.review { padding: 20px 22px; border: 1px solid var(--line); border-radius: 18px; }
ul { padding-left: 18px; }
.tag { padding: 1px 8px; border: 1px solid var(--fg); border-radius: 999px; font-size: 12px; font-weight: 600; white-space: nowrap; }
summary { cursor: pointer; }
.expo { display: flex; flex-wrap: wrap; align-items: center; gap: 12px 32px; margin-bottom: 20px; }
.expo details { flex-basis: 100%; }
.key { display: flex; align-items: center; gap: 10px; }
.stress { display: flex; align-items: center; justify-content: space-between; gap: 20px; padding: 8px 0; border-bottom: 1px solid var(--line); }
.stress small { display: block; font-size: 13px; }
.stress .num { white-space: nowrap; }
.note { width: 100%; max-width: 460px; margin: 10px 0 16px; }
</style>
