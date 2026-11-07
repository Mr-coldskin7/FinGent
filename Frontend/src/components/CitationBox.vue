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
.evidence-box {
  margin-top: 0.9rem;
  padding: 0.6rem 0.8rem;
  border-radius: 8px;
  border: 1px solid rgba(251, 191, 36, 0.25);
  background: rgba(251, 191, 36, 0.05);
}

.evidence-box.warn {
  border-color: rgba(248, 113, 113, 0.35);
  background: rgba(248, 113, 113, 0.05);
}

.evidence-summary {
  font-size: 0.78rem;
  color: rgba(255, 255, 255, 0.6);
}

.evidence-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin-top: 0.5rem;
}

.evidence-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.2rem 0.55rem;
  border-radius: 999px;
  border: 1px solid rgba(251, 191, 36, 0.3);
  background: transparent;
  color: rgba(255, 255, 255, 0.8);
  font-size: 0.75rem;
  cursor: pointer;
}

.evidence-chip:hover {
  background: rgba(251, 191, 36, 0.12);
}

.chip-id {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  color: #fbbf24;
}
</style>
