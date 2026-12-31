<script setup lang="ts">
/** 一组可以自己定的规则：分级、付款检查或流水检查。改动先试算，保存后才生效。 */
import { computed, onMounted, ref, watch } from 'vue';
import { agentLabel } from '../../utils/agents';
import { friendlyError } from '../../utils/errors';
import { tr, tx } from '../../utils/i18n';
import { LEVELS } from '../../utils/risk';
import { agents, call, loadAgents } from '../../utils/studio';

type Section = 'grading' | 'payments' | 'aml';
interface Step { at: number; points: number }
type Rules = Record<string, unknown>;
interface Saved { policy: Record<Section, Rules>; defaults: Record<Section, Rules>; version: number; saved_at: string }
interface Preview { checked: number; changes: { title: string; before: string | null; after: string | null }[] }
interface Field { key: string; label: string; unit?: string; share?: boolean; hint?: string }

const props = defineProps<{ section: Section }>();
const emit = defineEmits<{ saved: [] }>();

/** 每项按档加分，只取达到的最高一档 */
const STEPS: Field[] = [
  { key: 'price_move', label: '当日涨跌', unit: '倍日常波动' },
  { key: 'volume', label: '成交量', unit: '倍日均量' },
  { key: 'annual_volatility', label: '年化波动率', share: true },
  { key: 'bearish_share', label: '看空或减仓的角色占比', share: true, hint: '0% 表示有一个角色就算' },
  { key: 'direct_weight', label: '单一组合的直接持仓占比', share: true },
  { key: 'indirect_weight', label: '间接关联的持仓占比', share: true, hint: '直接持仓没有加分时才算' },
];
const FIELDS: Record<Section, Field[]> = {
  grading: [
    { key: 'medium_score', label: '中风险从几分起', unit: '分' },
    { key: 'high_score', label: '高风险从几分起', unit: '分' },
    { key: 'low_confidence', label: '角色置信度低于多少要人工核实', share: true },
    { key: 'severe_stress_loss', label: '压力测试亏损达到多少要人工核实', share: true },
  ],
  payments: [
    { key: 'new_payee_amount_hkd', label: '首次收款，单笔达到', unit: '港元' },
    { key: 'outlier_multiple', label: '超过以往中位数', unit: '倍' },
    { key: 'outlier_min_history', label: '至少有几笔历史才比较', unit: '笔' },
    { key: 'duplicate_hours', label: '同账户同金额算重复的时间', unit: '小时' },
  ],
  aml: [
    { key: 'structuring_threshold_usd', label: '拆分转账：累计达到', unit: '美元' },
    { key: 'structuring_min_ratio', label: '拆分转账：单笔至少是上面金额的', share: true },
    { key: 'structuring_min_count', label: '拆分转账：至少', unit: '笔' },
    { key: 'structuring_window_hours', label: '拆分转账：时间窗', unit: '小时' },
    { key: 'pass_through_min_inflow_usd', label: '快进快出：入账达到', unit: '美元' },
    { key: 'pass_through_min_ratio', label: '快进快出：转出占入账', share: true },
    { key: 'pass_through_window_minutes', label: '快进快出：时间窗', unit: '分钟' },
    { key: 'late_night_min_amount_usd', label: '深夜大额：单笔达到', unit: '美元' },
    { key: 'late_night_avg_multiple', label: '深夜大额：是日间均值的', unit: '倍' },
    { key: 'late_night_start_hour', label: '深夜从几点开始', unit: '点' },
    { key: 'late_night_end_hour', label: '深夜到几点结束', unit: '点' },
  ],
};

const saved = ref<Saved | null>(null);
const draft = ref<Rules>({});
const words = ref('');
const preview = ref<Preview | null>(null);
const problem = ref('');
const error = ref('');
const notice = ref('');
const busy = ref(false);
const checking = ref(false);

const steps = (key: string) => draft.value[key] as Step[];
const weights = computed(() => (draft.value.role_weights ?? {}) as Record<string, number>);
/** 百分比在页面上按 0–100 填 */
const show = (v: unknown, f: Field) => (f.share ? Math.round(Number(v) * 10000) / 100 : Number(v));
const read = (e: Event, f?: Field) => {
  const v = (e.target as HTMLInputElement).valueAsNumber;
  return Number.isFinite(v) ? (f?.share ? Math.round(v * 100) / 10000 : v) : NaN;
};
const body = computed(() => ({
  [props.section]: props.section === 'payments' ? { ...draft.value, pressure_words: words.value.split(/[,，、\n]/).map((w) => w.trim()).filter(Boolean) } : draft.value,
}));
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const dirty = computed(() => !!saved.value && !same(body.value[props.section], saved.value.policy[props.section]));
const custom = computed(() => !!saved.value && !same(body.value[props.section], saved.value.defaults[props.section]));
const empty = computed(() => JSON.stringify(draft.value).includes('null'));
const level = (l: string | null) => (l ? tx(LEVELS[l as keyof typeof LEVELS]) : tx('不报警'));

function fill(rules: Rules) {
  draft.value = JSON.parse(JSON.stringify(rules));
  words.value = ((rules.pressure_words ?? []) as string[]).join('、');
}
function weigh(role: string, value: number) {
  const next = { ...weights.value, [role]: value };
  if (value === 1) delete next[role];
  // The same order as the server, so that an undone change is no change.
  draft.value.role_weights = Object.fromEntries(Object.entries(next).sort(([a], [b]) => (a < b ? -1 : 1)));
}
async function attempt(work: () => Promise<void>) {
  busy.value = true;
  error.value = notice.value = '';
  try {
    await work();
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = false;
  }
}
const load = () => attempt(async () => {
  if (props.section === 'grading' && !agents.value.length) await loadAgents().catch(() => {});
  saved.value = await call<Saved>('/risk/policy');
  fill(saved.value.policy[props.section]);
});
const save = () => attempt(async () => {
  saved.value = await call<Saved>('/risk/policy', 'PUT', body.value);
  fill(saved.value.policy[props.section]);
  notice.value = props.section === 'grading' ? tx('已保存，下一次会诊起使用') : tx('已保存，预警列表已按新规则更新');
  emit('saved');
});

let turn = 0;
let timer: ReturnType<typeof setTimeout> | undefined;
watch([body, dirty], () => {
  clearTimeout(timer);
  const mine = ++turn;
  preview.value = null;
  problem.value = '';
  checking.value = dirty.value && !empty.value;
  if (!checking.value) return;
  notice.value = '';
  timer = setTimeout(async () => {
    try {
      const found = await call<Preview>('/risk/policy/preview', 'POST', body.value);
      if (mine === turn) preview.value = found;
    } catch (e) {
      if (mine === turn) problem.value = friendlyError(e);
    } finally {
      if (mine === turn) checking.value = false;
    }
  }, 400);
}, { deep: true });
onMounted(load);
</script>

<template>
  <form class="rules" @submit.prevent="save">
    <p v-if="!saved && !error" class="mute" role="status"><i class="dot run" /> {{ tx('加载中') }}</p>
    <template v-if="saved">
      <p class="small mute">{{ tx('默认值只是起点，没有用历史样本校准过。请按你们自己的风险偏好来定。') }}</p>

      <template v-if="section === 'grading'">
        <fieldset v-for="f in STEPS" :key="f.key">
          <legend>{{ tx(f.label) }}<span v-if="f.hint" class="small mute"> {{ tx(f.hint) }}</span></legend>
          <div v-for="(s, i) in steps(f.key)" :key="i" class="line">
            <span class="mute">{{ tx('达到') }}</span>
            <input type="number" class="field" min="0" step="any" required :value="show(s.at, f)" :aria-label="tx('{0}，第 {1} 档界线', tx(f.label), i + 1)" @input="s.at = read($event, f)" />
            <span class="mute unit">{{ f.share ? '%' : tx(f.unit!) }}</span>
            <span class="mute">{{ tx('加') }}</span>
            <input type="number" class="field short" min="0" max="10" step="1" required :value="s.points" :aria-label="tx('{0}，第 {1} 档分数', tx(f.label), i + 1)" @input="s.points = read($event)" />
            <span class="mute">{{ tx('分') }}</span>
          </div>
        </fieldset>
      </template>

      <fieldset>
        <legend v-if="section === 'grading'">{{ tx('等级和人工核实') }}</legend>
        <label v-for="f in FIELDS[section]" :key="f.key" class="line">
          <span class="grow">{{ tx(f.label) }}</span>
          <input type="number" class="field" min="0" step="any" required :value="show(draft[f.key], f)" @input="draft[f.key] = read($event, f)" />
          <span class="mute unit">{{ f.share ? '%' : tx(f.unit!) }}</span>
        </label>
        <label v-if="section === 'grading'" class="line tick"><input v-model="draft.strong_sell_is_high" type="checkbox" />{{ tx('最终决策为强烈卖出时，直接定为高风险') }}</label>
        <label v-if="section === 'payments'" class="words">{{ tx('催促或保密用语，用顿号分开。只会提高已命中项的等级，不单独报警。') }}<textarea v-model="words" class="field" rows="2" /></label>
      </fieldset>

      <fieldset v-if="section === 'grading' && agents.length">
        <legend>{{ tx('角色权重') }}<span class="small mute"> {{ tx('1 是普通，2 相当于两票') }}</span></legend>
        <label v-for="a in agents" :key="a.name" class="line">
          <span class="grow">{{ agentLabel(a.name) }}</span>
          <input type="number" class="field short" min="0.1" max="5" step="0.1" required :value="weights[a.name] ?? 1" @input="weigh(a.name, read($event))" />
        </label>
      </fieldset>

      <p v-if="section === 'grading'" class="small mute">{{ tx('有两条不能改：没有任何有效分析时不会定为低风险；高风险必须由人确认。') }}</p>
      <p v-else-if="section === 'payments'" class="small mute">{{ tx('收款账户变更总会报警，没有可以调的数字。') }}</p>

      <div class="bar">
      <div v-if="dirty" class="try" role="status">
        <p v-if="checking" class="mute"><i class="dot run" /> {{ tx('正在用已有的预警试算') }}</p>
        <p v-else-if="problem" class="fault">{{ problem }}</p>
        <template v-else-if="preview">
          <p>{{ preview.checked ? tx('用已有的 {0} 条预警试算，{1} 条会变。', preview.checked, preview.changes.length) : tx('还没有可以试算的预警。') }}</p>
          <ul><li v-for="c in preview.changes.slice(0, 8)" :key="c.title" class="small"><span class="mute">{{ level(c.before) }} → </span><b>{{ level(c.after) }}</b> {{ tr(c.title) }}</li></ul>
          <p v-if="preview.changes.some((c) => !c.after)" class="small mute">{{ tx('保存后，不再报警的会从列表移除。会诊过或已有人工结论的保留。') }}</p>
          <p v-if="section === 'grading' && preview.changes.length" class="small mute">{{ tx('已有的预警不会改，重新会诊才会用新规则。') }}</p>
        </template>
      </div>
      <div class="flex">
        <button type="submit" class="btn main" :disabled="busy || !dirty || checking || !!problem || empty">{{ tx('保存') }}</button>
        <button v-if="dirty" type="button" class="quiet small" :disabled="busy" @click="fill(saved.policy[section])">{{ tx('放弃修改') }}</button>
        <button v-if="custom" type="button" class="quiet small" :disabled="busy" @click="fill(saved.defaults[section])">{{ tx('填回默认值') }}</button>
        <span class="small mute">{{ notice || (saved.version ? tx('当前是第 {0} 版，{1}', saved.version, saved.saved_at.slice(5, 16).replace('T', ' ')) : tx('当前是默认规则')) }}</span>
      </div>
      </div>
    </template>
    <p v-if="error" class="fault" role="alert">{{ error }}</p>
  </form>
</template>

<style scoped>
.rules { display: flex; flex-direction: column; gap: 20px; max-width: 560px; }
fieldset { border: 0; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 8px; min-width: 0; }
legend { padding: 0 0 8px; font-weight: 500; }
legend span { font-weight: 400; margin-left: 8px; }
.line { display: flex; align-items: center; gap: 10px; }
.line { white-space: nowrap; }
.line .grow { white-space: normal; }
.line .field { width: 100px; height: 36px; padding-inline: 14px 8px; flex: none; }
.line .short { width: 66px; }
.unit { min-width: 34px; }
.rules { container-type: inline-size; }
@container (max-width: 400px) { .line { gap: 7px; } .line .field { width: 78px; } .line .short { width: 58px; } }
.grow { flex: 1; min-width: 0; }
.words { display: flex; flex-direction: column; gap: 8px; margin-top: 6px; }
.try { padding: 14px 16px; border-radius: 14px; background: var(--soft); }
.try ul { margin: 8px 0; }
.try li { list-style: none; padding: 3px 0; overflow-wrap: anywhere; }
b { font-weight: 500; }
.bar { position: sticky; bottom: 0; display: flex; flex-direction: column; gap: 12px; padding: 12px 0; background: var(--bg); border-top: 1px solid var(--line); }
.bar .flex { flex-wrap: wrap; }
.try { max-height: 220px; overflow: auto; }
</style>
