<script setup lang="ts">
/** 审查出来的一件事：走过哪些环节、每个角色查到什么、依据在哪，最后由人决定。 */
import { computed, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { tr, tx } from '../../utils/i18n';
import { SHORT, kindName, type Matter } from '../../utils/review';
import { CASE_STATUS, LEVELS, PAYMENT_STATUS, STATUS, type Decision } from '../../utils/risk';

const props = defineProps<{ matter: Matter; feeds: { id: string; name: string }[]; running?: boolean; decide: (alertId: string, d: Decision) => Promise<unknown> }>();
const emit = defineEmits<{ back: []; decided: []; open: [alertId: string] }>();
const note = ref('');
const busy = ref(false);
const error = ref('');
/** 点开的来源 */
const shown = ref('');
const payment = computed(() => props.matter.kinds.includes('payment'));
const bank = computed(() => payment.value || props.matter.kinds.includes('transaction'));
const open = computed(() => props.matter.open ?? props.matter.alert_ids);
const outcome = computed(() => {
  const d = props.matter.decided;
  return d ? tx((payment.value ? PAYMENT_STATUS : CASE_STATUS)[d.decision ?? ''] ?? STATUS[d.status]) : '';
});
const asks = computed(() => [...new Set(props.matter.opinions.flatMap((o) => o.unknown))]);
const source = computed(() => props.matter.sources[shown.value]);
const safe = (url: string) => (/^https?:\/\//.test(url) ? url : '');

async function settle(action: Decision['action'], decision?: Decision['decision']) {
  busy.value = true;
  error.value = '';
  try {
    for (const id of open.value) await props.decide(id, { action, decision, checked: [], note: note.value.trim() });
    emit('decided');
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <article>
    <button type="button" class="quiet" @click="emit('back')">{{ tx('返回审查') }}</button>
    <p class="trace small flex"><template v-for="k in matter.kinds" :key="k"><span>{{ kindName(k, feeds) }}</span></template><template v-for="o in matter.opinions" :key="o.reviewer"><span class="mute">→</span><span :class="{ mute: o.error }">{{ tr(o.label) }}</span></template><span class="mute">→</span><b>{{ tx(LEVELS[matter.level || matter.rule_level]) }}</b><span class="mute">→</span><span>{{ outcome || tx('等你决定') }}</span></p>
    <h2>{{ tr(matter.title) }}</h2>
    <p>{{ tr(matter.why) }}</p>

    <section><h3>{{ tx('和你的关系') }}</h3>
      <p v-for="r in matter.relation" :key="r">{{ tr(r) }}</p>
      <p v-if="!matter.relation.length" class="mute">{{ bank ? tx('这是付款或流水，不涉及持仓。') : tx('没有找到相关的持仓。') }}</p>
    </section>

    <section><h3>{{ tx('各角色查到了什么') }}</h3>
      <div v-for="o in matter.opinions" :key="o.reviewer" class="say">
        <p><b>{{ tr(o.label) }}</b> <span class="mute small">{{ o.error ? tx('没有完成') : o.level ? tx('判{0}', tx(SHORT[o.level]!)) : tx('不能判断') }}</span></p>
        <p v-if="o.error" class="mute">{{ tr(o.error) }}</p>
        <p>{{ o.summary }}</p>
        <details v-if="o.facts.length"><summary class="small mute">{{ tx('看依据，{0} 条', o.facts.length) }}</summary>
          <ul><li v-for="f in o.facts" :key="f.text">{{ f.text }} <button v-for="s in f.sources" :key="s" type="button" class="cite" :aria-expanded="shown === s" :title="tr(matter.sources[s]?.title ?? '')" @click="shown = shown === s ? '' : s">{{ s }}</button></li></ul>
        </details>
      </div>
      <p v-if="!matter.opinions.length" class="mute">{{ tx('没有角色给出意见。') }}</p>
    </section>
    <aside v-if="source" class="source" :aria-label="tx('来源')">
      <div class="flex"><b>{{ shown }}</b><span class="mute small">{{ source.date }}</span><button type="button" class="quiet small push" @click="shown = ''">{{ tx('关闭') }}</button></div>
      <p>{{ tr(source.title) }}</p>
      <p class="small mute raw">{{ source.detail }}</p>
      <a v-if="safe(source.url)" :href="source.url" target="_blank" rel="noopener noreferrer">{{ tx('查看来源') }}</a>
    </aside>

    <section class="act">
      <h3>{{ outcome ? tx('处理结果') : tx('你来决定') }}</h3>
      <ul v-if="asks.length && !outcome"><li v-for="a in asks.slice(0, 4)" :key="a">{{ a }}</li></ul>
      <p v-if="outcome">{{ outcome }} <span class="mute">{{ matter.decided?.note || matter.decided?.reason }}</span></p>
      <p v-if="running && !outcome" class="mute">{{ tx('审查全部结束后可以处理') }}</p>
      <template v-else-if="open.length">
        <input v-model="note" class="field" maxlength="500" :placeholder="tx('备注（可选）')" :aria-label="tx('备注')" />
        <p v-if="error" class="fault" role="alert">{{ error }}</p>
        <div v-if="bank" class="flex">
          <button type="button" class="btn main" :disabled="busy" @click="settle('confirm', 'confirmed_suspicious')">{{ tx(payment ? '拒绝付款' : '确认可疑') }}</button>
          <button type="button" class="btn" :disabled="busy" @click="settle('confirm', 'escalated')">{{ tx(payment ? '升级处理' : '升级合规上报') }}</button>
          <button type="button" class="btn" :disabled="busy" @click="settle('ignore')">{{ tx(payment ? '核实无误，放行' : '标记误报') }}</button>
        </div>
        <div v-else class="flex">
          <button type="button" class="btn main" :disabled="busy" @click="settle('confirm')">{{ tx('确认风险') }}</button>
          <button type="button" class="btn" :disabled="busy" @click="settle('ignore')">{{ tx('不是风险') }}</button>
        </div>
        <p class="small mute">{{ payment ? tx('这里只记录你的决定，不会动用银行账户。') : open.length > 1 ? tx('会一起处理相关的 {0} 条预警。', open.length) : '' }}</p>
      </template>
      <p class="small flex"><span class="mute">{{ tx('原始预警') }}</span><button v-for="(id, i) in matter.alert_ids" :key="id" type="button" class="quiet small" @click="emit('open', id)">{{ tx('第 {0} 条', i + 1) }}</button></p>
    </section>
  </article>
</template>

<style scoped>
article { display: flex; flex-direction: column; gap: 14px; max-width: 860px; margin: 0 auto; padding: 24px 28px 60px; overflow-wrap: anywhere; }
article > .quiet { align-self: flex-start; }
.trace { padding: 12px 0; border-block: 1px solid var(--line); }
section { display: flex; flex-direction: column; gap: 8px; margin-top: 16px; }
.say { display: flex; flex-direction: column; gap: 4px; padding-bottom: 14px; border-bottom: 1px solid var(--line); }
summary { cursor: pointer; }
ul { display: flex; flex-direction: column; gap: 6px; padding-left: 18px; }
details ul { margin-top: 8px; }
.cite { margin-left: 4px; padding: 0 7px; border: 1px solid var(--off); border-radius: 8px; font-size: 12px; line-height: 20px; }
.cite:hover, .cite[aria-expanded='true'] { border-color: var(--fg); }
.source { display: flex; flex-direction: column; gap: 6px; padding: 16px 18px; border: 1px solid var(--off); border-radius: 14px; }
.raw { max-height: 220px; overflow: auto; white-space: pre-wrap; }
.act { gap: 12px; padding: 20px 22px; border: 1px solid var(--line); border-radius: 18px; }
.act .field { max-width: 460px; }
</style>
