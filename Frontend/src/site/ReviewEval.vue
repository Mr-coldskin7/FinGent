<script setup lang="ts">
import { computed } from 'vue';
import { lang } from '../utils/i18n';
import type { Text } from './content';
import data from './review-eval.json';

/** Written by Eval/review_chain/publish.py from the frozen questions and the scores. */
type Name = 'A' | 'B' | 'C' | 'D' | 'E' | 'G' | 'O';
type Rate = 'false_positive_rate' | 'false_negative_rate' | 'precision' | 'link_precision' | 'link_recall';
type Row = Record<Rate, number | null>;
type Span = Record<Rate, number[] | null>;
interface Published {
  sha256: string; model: string; companies: number; batches: number; alerts: number; links: number;
  rates: Partial<Record<Name, Row>>; renamed: Partial<Record<Name, Row>>; spans: Partial<Record<Name, Span>>;
  filings: { batch: string; symbol: string; company: string; date: string; url: string; press: string; held: boolean; alert: boolean; reaction: number[]; said: number[] }[];
}
const d = data as unknown as Published;
const t = (pair: Text) => pair[lang.value === 'en' ? 1 : 0];
const names: Record<Name, Text> = {
  D: ['审查链路（现在）', 'Review chain (now)'],
  O: ['审查链路（改进前）', 'Review chain (before)'],
  E: ['审查链路，去掉反方复核', 'Review chain without the sceptic'],
  B: ['单个大模型', 'One model, one question'],
  C: ['单个大模型，5 次投票', 'One model, vote of five'],
  G: ['单个大模型＋持仓规则', 'One model + holding rule'],
  A: ['关键词和事项规则', 'Keyword and item rules'],
};
const order = (Object.keys(names) as Name[]).filter((k) => d.rates[k]);
const columns: [Rate, Text][] = [
  ['false_positive_rate', ['误报率', 'False alarms']], ['false_negative_rate', ['漏报率', 'Missed']], ['precision', ['报警准确率', 'Alarm precision']],
  ['link_precision', ['联系准确率', 'Link precision']], ['link_recall', ['联系找全率', 'Link recall']],
];
const pct = (n: number | null | undefined) => (n == null ? '—' : `${Math.round(n * 100)}%`);
const span = (k: Name, c: Rate) => { const s = d.spans[k]?.[c]; return s ? `${pct(s[0])}–${pct(s[1])}` : ''; };
const held = computed(() => d.filings.filter((f) => f.held));
const signed = (n: number) => `${n > 0 ? '+' : ''}${n.toFixed(1)}`;
const intro: Text = [
      `${d.batches} 批、${d.companies} 份真实的 SEC 公告，由程序抽取。客户持有这家公司，而且公告后股价明显跑输大盘，才算应该报警，共 ${d.alerts} 件。所有方法用同一个模型（${d.model}）和同一份原文。`,
      `${d.companies} real SEC filings in ${d.batches} batches, drawn by a program. An alarm is right when the client holds the company and its shares clearly lagged the market after the filing: ${d.alerts} cases. Every method uses the same model (${d.model}) and the same original text.`];
const headline = computed(() => {
  const { D, O, B } = d.rates;
  return [
    { label: t(['误报率 · 改进前 → 现在', 'False alarms · before → now']), value: `${pct(O?.false_positive_rate)} → ${pct(D?.false_positive_rate)}`, note: t([`单个大模型 ${pct(B?.false_positive_rate)}`, `One model: ${pct(B?.false_positive_rate)}`]) },
    { label: t(['漏报率', 'Missed']), value: pct(D?.false_negative_rate), note: t([`单个大模型 ${pct(B?.false_negative_rate)}`, `One model: ${pct(B?.false_negative_rate)}`]) },
    { label: t(['报警准确率', 'Alarm precision']), value: pct(D?.precision), note: t([`单个大模型 ${pct(B?.precision)}`, `One model: ${pct(B?.precision)}`]) },
  ];
});
</script>

<template>
  <section>
    <h2>{{ t(['审查链路对比评测', 'Review chain comparison']) }}</h2>
    <p class="mute">{{ t(intro) }}</p>
    <div class="highlights">
      <div v-for="h in headline" :key="h.label"><small>{{ h.label }}</small><strong>{{ h.value }}</strong><small>{{ h.note }}</small></div>
    </div>
    <div class="scroll" tabindex="0">
      <table>
        <thead><tr><th>{{ t(['方法', 'Method']) }}</th><th v-for="[k, label] in columns" :key="k">{{ t(label) }}</th></tr></thead>
        <tbody>
          <tr v-for="k in order" :key="k" :class="{ ours: k === 'D' }">
            <th scope="row">{{ t(names[k]) }}</th>
            <td v-for="[c] in columns" :key="c">{{ pct(d.rates[k]![c]) }}<small>{{ span(k, c) }}</small></td>
          </tr>
        </tbody>
      </table>
    </div>
    <p class="small mute">{{ t(['小字是 95% 误差范围。关键词规则没有漏报，是因为你持有的公司它全都报警。客户、持仓和付款是模拟的，公告和股价是真实的。', 'Small figures are 95% ranges. The keyword rules miss nothing because they alarm for every company held. The client, holdings and payments are simulated; filings and prices are real.']) }}</p>
    <p class="again">{{ t(['怎么看这张表', 'How to read this']) }}
      <span class="small">{{ t([
        '误报少，主要靠一条规则：你没有持有、也没有往来的公司不报警。单个大模型加上这条规则后，误报和审查链路差不多。审查链路剩下的优势是漏报更少，但差距刚好在误差范围边上。它找联系没有单个大模型全。加规则的这一行是看到成绩后补做的对照。',
        'Most of the drop in false alarms comes from one rule: no alarm for a company you neither hold nor deal with. With that rule a single model raises about as few. What remains is that the chain misses less, though the gap only just reaches the edge of the error range. It finds fewer of the links. The row with the rule was added after the results were seen.']) }}</span>
    </p>
    <p v-if="d.renamed.D" class="again">{{ t(['把公司名、代码和日期换成虚构的再跑一遍', 'Run again with invented names, tickers and dates']) }}
      <span class="small">{{ t(['审查链路', 'Review chain']) }}: {{ t(['误报率', 'false alarms']) }} {{ pct(d.renamed.D.false_positive_rate) }}, {{ t(['漏报率', 'missed']) }} {{ pct(d.renamed.D.false_negative_rate) }}</span>
    </p>
    <details>
      <summary>{{ t(['客户持有的公司，逐件看原文', 'Every company the client holds, with the original filing']) }}</summary>
      <article v-for="f in held" :key="f.batch + f.symbol">
        <span>{{ f.symbol }}<small>{{ f.date }}</small></span>
        <div>
          <p><a :href="f.url" target="_blank" rel="noopener">{{ f.company }} · 8-K</a><template v-if="f.press"> · <a :href="f.press" target="_blank" rel="noopener">{{ t(['新闻稿', 'Press release']) }}</a></template></p>
          <div class="flex small mute">
            <span>{{ f.alert ? t(['应该报警', 'Should alarm']) : t(['不该报警', 'Should stay quiet']) }}</span>
            <span>{{ t(['5 个交易日相对大盘', 'Against the market in 5 days']) }} {{ signed(f.reaction[1]!) }}%</span>
            <span>{{ t(['审查链路报警', 'Chain alarmed']) }} {{ f.said[0] }}/{{ f.said[1] }}</span>
          </div>
        </div>
      </article>
    </details>
    <p class="small mute">{{ t(['题目指纹', 'Question hash']) }} · {{ d.sha256.slice(0, 12) }}</p>
  </section>
</template>

<style scoped>
section { margin-bottom: 42px; padding-top: 26px; border-top: 1px solid var(--line); }
h2 { font-size: clamp(25px, 3vw, 36px); }
section > p { margin-top: 10px; }
small { display: block; font-size: 13px; color: var(--mute); font-weight: 400; }
.scroll { overflow: auto; margin: 14px 0; }
table { width: 100%; border-collapse: collapse; font-size: 14px; white-space: nowrap; }
th, td { padding: 13px 9px; border-bottom: 1px solid var(--line); text-align: right; }
th { font-weight: 500; }
thead th { font-size: 13px; color: var(--mute); }
th:first-child { position: sticky; left: 0; text-align: left; padding-left: 0; background: var(--bg); }
.again { padding-left: 14px; border-left: 2px solid var(--fg); }
.again span { display: block; }
details, h3 { margin-top: 28px; }
summary { cursor: pointer; }
article { display: grid; grid-template-columns: 140px 1fr; gap: 14px; padding: 16px 0; border-bottom: 1px solid var(--line); }
article p + * { margin-top: 5px; }
@media (max-width: 640px) {
  article { grid-template-columns: 1fr; gap: 6px; }
  th small { white-space: normal; max-width: 136px; overflow-wrap: anywhere; }
}
.ours th, .ours td { background: var(--soft); font-weight: 600; }
.flex { display: flex; flex-wrap: wrap; gap: 4px 16px; }
.highlights { display: grid; grid-template-columns: 1.5fr 1fr 1fr; margin: 24px 0 4px; background: var(--soft); border-radius: 16px; padding: 22px 0; }
.highlights div { padding: 0 24px; border-left: 1px solid var(--line); }
.highlights div:first-child { border: 0; }
strong { font: 400 clamp(28px, 4vw, 46px)/1.3 var(--serif); white-space: nowrap; }
@media (max-width: 640px) { .highlights { grid-template-columns: 1fr; gap: 14px; } .highlights div { border: 0; } }
</style>
