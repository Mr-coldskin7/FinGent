<script setup lang="ts">
/** The figures a visitor should see first; the whole comparison is in ReviewEval.vue. */
import { computed } from 'vue';
import { lang } from '../utils/i18n';
import type { Text } from './content';
import data from './review-eval.json';

defineEmits<{ more: [] }>();
const t = (pair: Text) => pair[lang.value === 'en' ? 1 : 0];
const pct = (n: number) => `${Math.round(n * 100)}%`;
const headline = computed(() => {
  const { D, O, B } = data.rates;
  return [
    { label: t(['误报率 · 改进前 → 现在', 'False alarms · before → now']), value: `${pct(O.false_positive_rate)} → ${pct(D.false_positive_rate)}`, note: t([`单个大模型 ${pct(B.false_positive_rate)}`, `One model: ${pct(B.false_positive_rate)}`]) },
    { label: t(['漏报率', 'Missed']), value: pct(D.false_negative_rate), note: t([`单个大模型 ${pct(B.false_negative_rate)}`, `One model: ${pct(B.false_negative_rate)}`]) },
    { label: t(['报警准确率', 'Alarm precision']), value: pct(D.precision), note: t([`单个大模型 ${pct(B.precision)}`, `One model: ${pct(B.precision)}`]) },
  ];
});
const about = computed(() => t([
  `用 ${data.companies} 份真实的 SEC 公告测出来的，其中 ${data.alerts} 件应该报警；先定好题目和答案，再跑模型。误报少，主要靠“没有持仓、也没有往来就不报警”这条规则。`,
  `Measured on ${data.companies} real SEC filings, ${data.alerts} of which should raise an alarm; questions and answers were fixed before any model ran. Most of the drop in false alarms comes from one rule: no alarm for a company you neither hold nor deal with.`]));
</script>

<template>
  <section class="numbers" :aria-label="t(['评测成绩', 'Evaluation'])">
    <div class="highlights">
      <div v-for="h in headline" :key="h.label"><small>{{ h.label }}</small><strong>{{ h.value }}</strong><small>{{ h.note }}</small></div>
    </div>
    <p class="small mute">{{ about }} <button type="button" class="quiet" @click="$emit('more')">{{ t(['看完整成绩和每份原文', 'Full results and every filing']) }}</button></p>
  </section>
</template>

<style scoped>
.numbers { margin-bottom: 30px; }
small { display: block; font-size: 13px; color: var(--mute); }
.highlights { display: grid; grid-template-columns: 1.5fr 1fr 1fr; margin: 0 0 12px; background: var(--soft); border-radius: 16px; padding: 22px 0; }
.highlights div { padding: 0 24px; border-left: 1px solid var(--line); }
.highlights div:first-child { border: 0; }
strong { font: 400 clamp(28px, 4vw, 46px)/1.3 var(--serif); white-space: nowrap; }
@media (max-width: 640px) { .highlights { grid-template-columns: 1fr; gap: 14px; } .highlights div { border: 0; } }
</style>
