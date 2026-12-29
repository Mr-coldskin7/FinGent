<script setup lang="ts">
/** 财报依据：引用摘要 + 本条回答实际引用到的有效证据（点击打开证据弹窗）。DecisionCard 与 MessageBubble 共用。 */
import { computed } from 'vue';
import type { CitationReport } from '../utils/citations';
import { citationSummary, openEvidence } from '../utils/citations';

const props = defineProps<{ citations: CitationReport }>();

const summary = computed(() => citationSummary(props.citations));
const citedEvidence = computed(() =>
  (props.citations.valid ?? [])
    .map((id) => ({ id, detail: props.citations.evidence?.[id] }))
    .filter((x) => x.detail)
);
</script>

<template>
  <div v-if="summary" class="evidence-box" :class="{ warn: summary.warn }">
    <div class="evidence-summary">{{ summary.text }}</div>
    <div v-if="citedEvidence.length" class="evidence-chips">
      <button
        v-for="item in citedEvidence"
        :key="item.id"
        type="button"
        class="evidence-chip"
        :title="item.detail?.header"
        @click="openEvidence(item.id, props.citations)"
      >
        <span class="chip-id">{{ item.id }}</span>
        <span class="chip-label">{{ item.detail?.ticker }} · Item {{ item.detail?.section }} · {{ item.detail?.filed_at?.slice(0, 4) }}</span>
      </button>
    </div>
  </div>
</template>

<style scoped>
.evidence-box { margin-top: 12px; }
.evidence-summary { font-size: 13px; color: var(--mute); }
.warn .evidence-summary { color: var(--fg); border-left: 3px solid var(--fg); padding-left: 10px; }
.evidence-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
.evidence-chip { display: inline-flex; align-items: center; gap: 8px; min-height: 32px; padding: 0 14px; border-radius: 16px; border: 1px solid var(--line); font-size: 13px; }
.evidence-chip:hover { border-color: var(--fg); }
.chip-id { font-family: var(--serif); }
</style>
