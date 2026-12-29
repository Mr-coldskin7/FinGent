<script setup lang="ts">
/** 一条预警的完整内容，以及写回预警库的人工确认。 */
import { computed, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { LEVELS, VOTES, type Alert } from '../../utils/risk';
import { call } from '../../utils/studio';
import AgentAvatar from '../studio/AgentAvatar.vue';

const props = defineProps<{ alert: Alert; withSteps?: boolean }>();
const emit = defineEmits<{ reviewed: [a: Alert] }>();

const checked = ref<string[]>(props.alert.human_confirm_items.filter((i) => i.checked).map((i) => i.id));
const note = ref('');
const busy = ref(false);
const error = ref('');
const ready = computed(() => props.alert.human_confirm_items.every((i) => checked.value.includes(i.id)));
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
    <header>
      <span class="level" :class="alert.risk_level">{{ LEVELS[alert.risk_level] }}</span>
      <div><h2>{{ alert.title }}</h2>
        <small>{{ alert.created_at.slice(0, 16).replace('T', ' ') }}<template v-if="alert.risk_score !== undefined"> · 风险分 {{ alert.risk_score }}</template></small></div>
    </header>
    <p class="lead">{{ alert.impact_analysis }}</p>

    <section v-if="alert.risk_drivers?.length"><h3>定级依据</h3><ul><li v-for="d in alert.risk_drivers" :key="d">{{ d }}</li></ul></section>

    <section><h3>各角色意见</h3>
      <div v-for="v in alert.agent_votes" :key="v.agent" class="vote">
        <AgentAvatar :name="v.agent" :size="38" :mood="v.degraded ? 'sad' : 'idle'" />
        <details><summary><b>{{ v.agent_label }}</b> {{ v.degraded ? '未完成，按观望计' : VOTES[v.vote] ?? v.vote }}</summary><p>{{ v.summary }}</p></details>
      </div>
    </section>

    <section><h3>受影响的客户组合</h3>
      <p v-if="!alert.affected_holdings.length" class="dim">当前样例组合没有直接或间接持有。</p>
      <p v-for="h in alert.affected_holdings" :key="h.portfolio_id + h.symbol"><b>{{ h.portfolio_name || h.portfolio_id }}</b> {{ h.relation === 'direct' ? '直接持有' : '间接关联' }} {{ h.symbol }}（{{ (h.weight * 100).toFixed(0) }}%）
        <small>{{ h.impact_note }}</small></p>
      <p v-for="s in alert.stress_tests" :key="s.portfolio_name + s.scenario" class="stress"><span>{{ s.portfolio_name }}：{{ s.scenario }}<small v-if="s.impacts.length && s.not_counted.length">（未计入 {{ s.not_counted.join('、') }}）</small></span><b>{{ s.impacts.length ? `${(s.portfolio_impact_pct * 100).toFixed(1)}%` : '数据不足' }}</b></p>
    </section>

    <section v-if="alert.action_recommendations.length"><h3>建议动作</h3><ul><li v-for="a in alert.action_recommendations" :key="a">{{ a }}</li></ul></section>

    <section v-if="alert.evidence.length"><h3>证据</h3>
      <details v-for="e in alert.evidence" :key="e.id"><summary>[{{ e.id }}] {{ e.title || e.source_type }}</summary><p>{{ e.excerpt }}</p><a v-if="safe(e.url)" :href="e.url" target="_blank" rel="noopener noreferrer">查看来源</a></details>
    </section>

    <section v-if="withSteps && alert.consultation_steps.length"><details><summary>会诊过程（{{ alert.consultation_steps.length }} 步）</summary>
      <p v-for="(s, i) in alert.consultation_steps" :key="i"><time>{{ s.timestamp.slice(11, 19) }}</time> <b>{{ s.agent_label }}</b> {{ s.title }}<small>{{ s.detail }}</small></p></details>
    </section>

    <section class="review"><h3>人工确认</h3>
      <label v-for="i in alert.human_confirm_items" :key="i.id"><input v-model="checked" type="checkbox" :value="i.id" :disabled="alert.status !== 'pending'" />{{ i.text }}</label>
      <template v-if="alert.status === 'pending'">
        <input v-model="note" class="note" maxlength="500" placeholder="备注（可选）" aria-label="备注" />
        <p v-if="error" class="bad" role="alert">{{ error }}</p>
        <div class="line"><button type="button" class="primary" :disabled="busy || !ready" @click="decide('confirm')">确认预警</button>
          <button type="button" :disabled="busy" @click="decide('ignore')">忽略</button><small v-if="!ready">逐条核对后才能确认</small></div>
      </template>
      <p v-else>{{ alert.status === 'confirmed' ? '已确认' : '已忽略' }}<small v-if="alert.resolution">{{ alert.resolution.resolved_at.slice(0, 16).replace('T', ' ') }} {{ alert.resolution.note || alert.resolution.reason }}</small></p>
    </section>
  </article>
</template>

<style scoped>
article { display: flex; flex-direction: column; gap: 1.3rem; max-width: 860px; line-height: 1.65; }
header { display: flex; gap: 1rem; align-items: center; }
h2 { font-size: 1.15rem; line-height: 1.4; } h3 { font-size: 0.92rem; margin-bottom: 0.45rem; }
.level { padding: 0.3rem 0.8rem; border: 1.5px solid; border-radius: 8px; font-weight: 600; white-space: nowrap; }
.HIGH { color: #f87171; } .MEDIUM { color: #fbbf24; } .LOW { color: #34d399; }
small, .dim, time { color: rgba(255, 255, 255, 0.5); font-size: 0.78rem; }
section small { display: block; }
ul { padding-left: 1.1rem; }
.vote { display: flex; gap: 0.7rem; padding: 0.35rem 0; } .vote details { flex: 1; min-width: 0; padding-top: 0.4rem; }
summary { cursor: pointer; } details p { color: rgba(255, 255, 255, 0.75); padding: 0.3rem 0; overflow-wrap: anywhere; }
.stress { display: flex; justify-content: space-between; max-width: 560px; font-variant-numeric: tabular-nums; }
a { color: #93c5fd; }
.review { border-top: 1px solid rgba(255, 255, 255, 0.12); padding-top: 1.1rem; }
.review label { display: flex; gap: 0.55rem; align-items: baseline; padding: 0.2rem 0; }
.note { width: 100%; max-width: 460px; margin: 0.6rem 0; padding: 0.5rem 0.7rem; border: 1px solid rgba(255, 255, 255, 0.15); border-radius: 8px; background: #1b1b1f; color: inherit; font: inherit; }
.line { display: flex; gap: 0.6rem; align-items: center; }
button { padding: 0.5rem 0.95rem; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.18); background: none; color: inherit; font: inherit; cursor: pointer; }
.primary { background: #fbbf24; border-color: #fbbf24; color: #1a1405; }
button:disabled { opacity: 0.45; cursor: not-allowed; }
button:focus-visible, summary:focus-visible { outline: 2px solid #fbbf24; }
.bad { color: #f87171; }
</style>
