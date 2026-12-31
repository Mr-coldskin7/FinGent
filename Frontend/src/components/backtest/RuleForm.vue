<script setup lang="ts">
/** 自己逐条设置买卖条件，不调用模型。能不能运行由后端检查。 */
import { reactive, watch } from 'vue';
import { tx } from '../../utils/i18n';

interface Operand { indicator: string; days?: number; of?: 'stock' | 'index'; times?: number }
interface Condition { left: Operand; op: string; right: Operand | number }
interface Group { match: 'all' | 'any'; conditions: Condition[] }
interface Row { left: Operand; op: string; against: string; right: Operand; number: number | '' }
interface Side { match: 'all' | 'any'; rows: Row[] }

const props = defineProps<{ spec: Record<string, unknown> | null }>();
const emit = defineEmits<{ change: [spec: Record<string, unknown>] }>();

const PRICE = 'price';
/** 单位相同的指标才能互相比较；days 是默认天数，没有表示不用填 */
const INDICATORS: Record<string, { label: string; unit: string; days?: number; number: number }> = {
  price: { label: '收盘价', unit: PRICE, number: 100 },
  sma: { label: '均线', unit: PRICE, days: 20, number: 100 },
  ema: { label: '指数均线', unit: PRICE, days: 20, number: 100 },
  highest: { label: '前几日最高收盘价', unit: PRICE, days: 60, number: 100 },
  lowest: { label: '前几日最低收盘价', unit: PRICE, days: 60, number: 100 },
  rsi: { label: 'RSI', unit: 'rsi', days: 14, number: 30 },
  change: { label: '近几日涨跌幅', unit: 'percent', days: 20, number: 5 },
  volatility: { label: '年化波动率', unit: 'percent', days: 20, number: 30 },
  drawdown: { label: '从高点的跌幅', unit: 'percent', days: 20, number: 10 },
  volume_ratio: { label: '成交量是均量的几倍', unit: 'ratio', days: 20, number: 1.5 },
  macd: { label: 'MACD 柱', unit: 'macd', number: 0 },
};
const OPS: Record<string, string> = { above: '高于', below: '低于', crosses_above: '上穿', crosses_below: '下穿' };
const unit = (o: Operand) => INDICATORS[o.indicator]!.unit;
const peers = (r: Row) => Object.keys(INDICATORS).filter((k) => INDICATORS[k]!.unit === unit(r.left));
const percent = (o: Operand) => unit(o) === 'percent';
const round = (n: number) => +n.toFixed(6);

const row = (left: string, op: string, right?: string, days?: number): Row => ({
  left: { indicator: left, days: INDICATORS[left]!.days, of: 'stock' },
  op,
  against: right ?? '',
  right: { indicator: right ?? left, days: days ?? INDICATORS[right ?? left]!.days, of: 'stock', times: 1 },
  number: INDICATORS[left]!.number,
});
function toRow(c: Condition): Row {
  const base = row(c.left.indicator, c.op);
  base.left = { of: 'stock', ...c.left };
  if (typeof c.right === 'number') base.number = percent(c.left) ? round(c.right * 100) : c.right;
  else Object.assign(base, { against: c.right.indicator, right: { of: 'stock', times: 1, ...c.right } });
  return base;
}
const toSide = (g: unknown, start: Row[]): Side => {
  const group = g as Group | undefined;
  return group ? { match: group.match ?? 'all', rows: group.conditions.map(toRow) } : { match: 'all', rows: start };
};

const given = props.spec;
const form = reactive({
  buy: toSide(given?.buy, [row('price', 'crosses_above', 'sma', 20)]),
  sell: toSide(given?.sell, given ? [] : [row('price', 'crosses_below', 'sma', 20)]),
  position: round(((given?.position as number) ?? 1) * 100) as number | '',
  stop: given?.stop_loss ? round((given.stop_loss as number) * 100) : ('' as number | ''),
  profit: given?.take_profit ? round((given.take_profit as number) * 100) : ('' as number | ''),
});

function operand(o: Operand): Operand {
  const out: Operand = { indicator: o.indicator, of: o.of };
  if (INDICATORS[o.indicator]!.days) out.days = o.days;
  if (o.times && o.times !== 1) out.times = o.times;
  return out;
}
const group = (s: Side) => ({
  match: s.match,
  conditions: s.rows.map((r) => ({
    left: operand(r.left),
    op: r.op,
    right: r.against ? operand(r.right) : r.number === '' ? null : percent(r.left) ? round(r.number / 100) : r.number,
  })),
});
const part = (v: number | '') => (v === '' ? null : round(v / 100));
const build = () => ({
  buy: group(form.buy),
  sell: form.sell.rows.length ? group(form.sell) : null,
  position: part(form.position),
  stop_loss: part(form.stop),
  take_profit: part(form.profit),
});
watch(form, () => emit('change', build()), { deep: true, immediate: true });

/** 换了指标：天数用常见值，单位不同就不能再和原来的比 */
function leftChanged(r: Row) {
  const now = INDICATORS[r.left.indicator]!;
  r.left.days = now.days;
  r.number = now.number;
  if (r.against && INDICATORS[r.against]!.unit !== now.unit) r.against = '';
}
function rightChanged(r: Row) {
  if (r.against) r.right = { indicator: r.against, days: INDICATORS[r.against]!.days, of: r.left.of, times: 1 };
}
</script>

<template>
  <div class="rule-form">
    <fieldset v-for="side in (['buy', 'sell'] as const)" :key="side" :data-test="side">
      <legend>{{ side === 'buy' ? tx('什么时候买入') : tx('什么时候全部卖出') }}</legend>
      <label v-if="form[side].rows.length > 1" class="small mute">
        <select v-model="form[side].match" class="field"><option value="all">{{ tx('全部条件都满足') }}</option><option value="any">{{ tx('满足任意一条') }}</option></select>
      </label>
      <div v-for="(r, i) in form[side].rows" :key="i" class="row">
        <select v-model="r.left.of" class="field" :aria-label="tx('看哪个')"><option value="stock">{{ tx('这只股票') }}</option><option value="index">{{ tx('大盘') }}</option></select>
        <select v-model="r.left.indicator" class="field wide" :aria-label="tx('指标')" @change="leftChanged(r)"><option v-for="(d, k) in INDICATORS" :key="k" :value="k">{{ tx(d.label) }}</option></select>
        <label v-if="INDICATORS[r.left.indicator]!.days" class="n"><input v-model.number="r.left.days" class="field" type="number" min="2" max="250" :aria-label="tx('天数')" />{{ tx('日') }}</label>
        <select v-model="r.op" class="field" :aria-label="tx('怎么比较')"><option v-for="(name, k) in OPS" :key="k" :value="k">{{ tx(name) }}</option></select>
        <select v-model="r.against" class="field wide" :aria-label="tx('和什么比')" @change="rightChanged(r)"><option value="">{{ tx('一个数值') }}</option><option v-for="k in peers(r)" :key="k" :value="k">{{ tx(INDICATORS[k]!.label) }}</option></select>
        <label v-if="!r.against" class="n"><input v-model.number="r.number" class="field" type="number" step="any" :aria-label="tx('数值')" />{{ percent(r.left) ? '%' : '' }}</label>
        <span v-else class="n">
          <label v-if="INDICATORS[r.against]!.days" class="n"><input v-model.number="r.right.days" class="field" type="number" min="2" max="250" :aria-label="tx('对比的天数')" />{{ tx('日') }}</label>
          <select v-model="r.right.of" class="field" :aria-label="tx('对比看哪个')"><option value="stock">{{ tx('这只股票') }}</option><option value="index">{{ tx('大盘') }}</option></select>
        </span>
        <button v-if="side === 'sell' || form.buy.rows.length > 1" type="button" class="quiet small" @click="form[side].rows.splice(i, 1)">{{ tx('移除') }}</button>
      </div>
      <p v-if="!form[side].rows.length" class="small mute">{{ tx('没有卖出条件，只按止损和止盈卖出。') }}</p>
      <button v-if="form[side].rows.length < 6" type="button" class="btn slim add" @click="form[side].rows.push(row('rsi', side === 'buy' ? 'below' : 'above'))">{{ tx('添加条件') }}</button>
    </fieldset>
    <div class="row">
      <label class="n">{{ tx('买入仓位') }}<input v-model.number="form.position" class="field" type="number" min="5" max="100" />%</label>
      <label class="n">{{ tx('止损') }}<input v-model.number="form.stop" class="field" type="number" min="0.5" max="90" step="any" :placeholder="tx('不设')" />%</label>
      <label class="n">{{ tx('止盈') }}<input v-model.number="form.profit" class="field" type="number" min="0.5" max="1000" step="any" :placeholder="tx('不设')" />%</label>
    </div>
  </div>
</template>

<style scoped>
.rule-form { display: flex; flex-direction: column; gap: 20px; }
fieldset { border: 0; min-width: 0; display: flex; flex-direction: column; gap: 10px; }
legend { margin-bottom: 8px; font-weight: 600; }
.row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.row .field { height: 36px; padding-left: 12px; font-size: 14px; }
.n { display: inline-flex; align-items: center; gap: 6px; font-size: 14px; white-space: nowrap; }
.n input.field { width: 84px; padding-right: 8px; }
.wide { max-width: 190px; }
.add { align-self: flex-start; }
</style>
