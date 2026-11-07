<script setup lang="ts">
import { computed, watch, onMounted, onBeforeUnmount } from 'vue';
import { activeEvidence, closeEvidence, safeUrl } from '../utils/citations';

const detail = computed(() => {
  const a = activeEvidence.value;
  if (!a) return null;
  return a.citations.evidence?.[a.id] ?? null;
});

const link = computed(() => safeUrl(detail.value?.source_url));

function onKey(e: KeyboardEvent) {
  if (e.key === 'Escape') closeEvidence();
}

// 弹窗打开时锁定背景滚动，关闭后恢复
watch(activeEvidence, (v) => {
  document.body.style.overflow = v ? 'hidden' : '';
});

onMounted(() => window.addEventListener('keydown', onKey));
onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKey);
  document.body.style.overflow = '';
});
</script>

<template>
  <Transition name="fade">
    <div v-if="activeEvidence" class="evidence-overlay" @click.self="closeEvidence">
      <div class="evidence-dialog" role="dialog" aria-modal="true" :aria-label="`证据 ${activeEvidence.id}`">
        <header class="evidence-head">
          <span class="evidence-id">{{ activeEvidence.id }}</span>
          <button class="evidence-close" type="button" aria-label="关闭" @click="closeEvidence">✕</button>
        </header>

        <template v-if="detail">
          <h3 class="evidence-title">{{ detail.ticker }} 10-K · FY{{ detail.fiscal_year }} · Item {{ detail.section }} {{ detail.section_title }}</h3>
          <p class="evidence-meta">披露日期 {{ detail.filed_at }}</p>
          <blockquote class="evidence-text">{{ detail.text }}</blockquote>
          <a v-if="link" class="evidence-source" :href="link" target="_blank" rel="noopener noreferrer">
            在 SEC 打开原文 ↗
          </a>
          <p class="evidence-note">原文段落来自本次检索结果。回答只能依据这段内容；若回答中的数字或结论在段落里找不到，请以原文为准。</p>
        </template>
        <p v-else class="evidence-missing">
          未找到 {{ activeEvidence.id }} 的详情。它可能不在本次检索结果中，回答引用的编号需要与检索结果一致。
        </p>
      </div>
    </div>
  </Transition>
</template>

<style scoped>
.evidence-overlay {
  position: fixed;
  inset: 0;
  z-index: 1000;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 1rem;
  background: rgba(0, 0, 0, 0.7);
}

.evidence-dialog {
  width: min(680px, 100%);
  max-height: 85vh;
  overflow: auto;
  padding: 1.25rem 1.5rem;
  border-radius: 12px;
  border: 1px solid rgba(251, 191, 36, 0.35);
  background: #0a0a0a;
  color: rgba(255, 255, 255, 0.88);
  box-shadow: 0 20px 60px rgba(0, 0, 0, 0.6);
}

.evidence-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 0.75rem;
}

.evidence-id {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.85rem;
  padding: 0.15rem 0.5rem;
  border-radius: 6px;
  color: #fbbf24;
  background: rgba(251, 191, 36, 0.12);
}

.evidence-close {
  background: none;
  border: none;
  color: rgba(255, 255, 255, 0.5);
  cursor: pointer;
  font-size: 1rem;
}

.evidence-close:hover {
  color: #fff;
}

.evidence-title {
  font-size: 1rem;
  font-weight: 600;
  color: #e4e4e7;
}

.evidence-meta {
  margin-top: 0.25rem;
  font-size: 0.8rem;
  color: rgba(255, 255, 255, 0.45);
}

.evidence-text {
  margin: 0.9rem 0;
  padding: 0.75rem 1rem;
  border-left: 3px solid #fbbf24;
  background: rgba(255, 255, 255, 0.03);
  white-space: pre-wrap;
  line-height: 1.7;
  font-size: 0.9rem;
  max-height: 45vh;
  overflow: auto;
}

.evidence-source {
  display: inline-block;
  color: #60a5fa;
  font-size: 0.9rem;
  text-decoration: none;
}

.evidence-source:hover {
  text-decoration: underline;
}

.evidence-note {
  margin-top: 0.9rem;
  font-size: 0.75rem;
  color: rgba(255, 255, 255, 0.4);
}

.evidence-missing {
  color: #f87171;
  font-size: 0.9rem;
}

.fade-enter-active,
.fade-leave-active {
  transition: opacity 0.15s ease;
}

.fade-enter-from,
.fade-leave-to {
  opacity: 0;
}
</style>
