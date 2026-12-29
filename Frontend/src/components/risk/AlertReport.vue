<script setup lang="ts">
/** 一条预警的完整内容，以及写回预警库的人工确认。 */
import { computed, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { VOTES, type Alert } from '../../utils/risk';
import { call } from '../../utils/studio';
import HundredDots from '../dots/HundredDots.vue';
import RiskDots from '../dots/RiskDots.vue';
import VoteGrid, { type VoteRow } from '../dots/VoteGrid.vue';

const props = defineProps<{ alert: Alert; withSteps?: boolean }>();
const emit = defineEmits<{ reviewed: [a: Alert] }>();

const checked = ref<string[]>(props.alert.human_confirm_items.filter((i) => i.checked).map((i) => i.id));
const note = ref('');
const busy = ref(false);
const error = ref('');
const ready = computed(() => props.alert.human_confirm_items.every((i) => checked.value.includes(i.id)));
const STATUS = { pending: '待确认', confirmed: '已确认', ignored: '已忽略' };
const rows = computed<VoteRow[]>(() =>
  props.alert.agent_votes.map((v) => ({ name: v.agent, label: v.agent_label, vote: v.vote, status: v.degraded ? 'error' : 'done' })),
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

async function decide(action: 'confirm' | 'ignore') {
  busy.value = true;
  error.value = '';
  try {
    const { alert } = await call<{ alert: Alert }>(
      `/alerts/${encodeURIComponent(props.alert.alert_id)}/${action}`, 'POST',
      action === 'confirm' ? { checked_item_ids: checked.value, note: note.value } : { reason: note.value },
    );
    emit('reviewed', alert);
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <article>
    <h2>{{ alert.title }}</h2>
    <div class="flex">
      <RiskDots :level="alert.risk_level" text />
      <span class="mute">{{ STATUS[alert.status] }}，{{ alert.created_at.slice(0, 16).replace('T', ' ') }}<template v-if="alert.risk_score !== undefined">，风险分 {{ alert.risk_score }}</template></span>
    </div>

    <section><h3>影响分析</h3><p>{{ alert.impact_analysis }}</p></section>
    <section v-if="alert.risk_drivers?.length"><h3>定级依据</h3><ul><li v-for="d in alert.risk_drivers" :key="d">{{ d }}</li></ul></section>

    <section v-if="rows.length"><h3>各角色意见</h3>
      <VoteGrid :rows="rows">
        <template #default="{ index }">
          <details><summary>{{ alert.agent_votes[index]!.degraded ? '未完成，按观望计' : `${VOTES[alert.agent_votes[index]!.vote] ?? alert.agent_votes[index]!.vote}，看理由` }}</summary><p>{{ alert.agent_votes[index]!.summary }}</p></details>
        </template>
      </VoteGrid>
    </section>

    <section><h3>受影响的仓位</h3>
      <p v-if="!exposure.length" class="mute">样例组合没有直接或间接持有。</p>
      <div v-for="p in exposure" :key="p.name" class="expo">
        <HundredDots :direct="p.direct" :indirect="p.indirect" />
        <div>
          <p>{{ p.name }}</p>
          <p class="key"><i class="dot on" />直接持有 <span class="num">{{ pct(p.direct) }}</span></p>
          <p class="key"><i class="dot" />间接关联 <span class="num">{{ pct(p.indirect) }}</span></p>
        </div>
        <details class="small"><summary class="mute">涉及 {{ p.items.length }} 只持仓</summary>
          <p v-for="h in p.items" :key="h.symbol">{{ h.symbol }}，{{ h.relation === 'direct' ? '直接' : '间接' }} {{ pct(h.weight) }} <span class="mute">{{ h.impact_note }}</span></p>
        </details>
      </div>
      <p v-if="exposure.length" class="small mute">每个圆点代表组合的 1%。</p>
    </section>

    <section v-if="alert.stress_tests?.length"><h3>压力测试</h3>
      <div v-for="s in alert.stress_tests" :key="s.portfolio_name + s.scenario" class="stress">
        <span>{{ s.portfolio_name }}：{{ s.scenario }}<small v-if="s.impacts.length && s.not_counted.length" class="mute">未计入 {{ s.not_counted.join('、') }}</small></span>
        <span class="num">{{ s.impacts.length ? `${s.portfolio_impact_pct < 0 ? '−' : ''}${Math.abs(s.portfolio_impact_pct * 100).toFixed(1)}%` : '数据不足' }}</span>
      </div>
    </section>

    <section v-if="alert.action_recommendations.length"><h3>建议动作</h3><ul><li v-for="a in alert.action_recommendations" :key="a">{{ a }}</li></ul></section>

    <section v-if="alert.evidence.length"><h3>证据</h3>
      <details v-for="e in alert.evidence" :key="e.id" class="fold"><summary>[{{ e.id }}] {{ e.title || e.source_type }}</summary><p class="mute">{{ e.excerpt }}</p><a v-if="safe(e.url)" :href="e.url" target="_blank" rel="noopener noreferrer">查看来源</a></details>
    </section>

    <section v-if="withSteps && alert.consultation_steps.length"><details class="fold"><summary>会诊过程，{{ alert.consultation_steps.length }} 步</summary>
      <p v-for="(s, i) in alert.consultation_steps" :key="i" class="small"><time class="mute">{{ s.timestamp.slice(11, 19) }}</time> {{ s.agent_label }}，{{ s.title }} <span class="mute">{{ s.detail }}</span></p></details>
    </section>

    <section class="review"><h3>人工确认</h3>
      <label v-for="i in alert.human_confirm_items" :key="i.id" class="tick"><input v-model="checked" type="checkbox" :value="i.id" :disabled="alert.status !== 'pending'" />{{ i.text }}</label>
      <template v-if="alert.status === 'pending'">
        <input v-model="note" class="field note" maxlength="500" placeholder="备注（可选）" aria-label="备注" />
        <p v-if="error" class="fault" role="alert">{{ error }}</p>
        <div class="flex">
          <button type="button" class="btn main" :disabled="busy || !ready" @click="decide('confirm')">确认预警</button>
          <button type="button" class="btn" :disabled="busy" @click="decide('ignore')">忽略</button>
          <span v-if="!ready" class="small mute">逐条核对后才能确认</span>
        </div>
      </template>
      <p v-else class="mute">{{ STATUS[alert.status] }}<template v-if="alert.resolution">，{{ alert.resolution.resolved_at.slice(0, 16).replace('T', ' ') }} {{ alert.resolution.note || alert.resolution.reason }}</template></p>
    </section>
  </article>
</template>

<style scoped>
article { overflow-wrap: anywhere; }
h2 { margin-bottom: 10px; }
h3 { margin-bottom: 12px; }
section { margin-top: 36px; }
ul { padding-left: 18px; }
summary { cursor: pointer; }
.expo { display: flex; flex-wrap: wrap; align-items: center; gap: 12px 32px; margin-bottom: 20px; }
.expo details { flex-basis: 100%; }
.key { display: flex; align-items: center; gap: 10px; }
.stress { display: flex; justify-content: space-between; gap: 20px; padding: 8px 0; border-bottom: 1px solid var(--line); }
.stress small { display: block; font-size: 13px; }
.stress .num { white-space: nowrap; }
.note { width: 100%; max-width: 460px; margin: 10px 0 16px; }
</style>
