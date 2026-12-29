<script setup lang="ts">
import { tx } from '../utils/i18n';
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
      <div class="evidence-dialog" role="dialog" aria-modal="true" :aria-label="tx('证据 {0}', activeEvidence.id)">
        <header class="evidence-head">
          <span class="evidence-id">{{ activeEvidence.id }}</span>
          <button class="evidence-close" type="button" :aria-label="tx('关闭')" @click="closeEvidence">✕</button>
        </header>

        <template v-if="detail">
          <h3 class="evidence-title">{{ detail.ticker }} 10-K · FY{{ detail.fiscal_year }} · Item {{ detail.section }} {{ detail.section_title }}</h3>
          <p class="evidence-meta">{{ tx('披露日期 {0}', detail.filed_at) }}</p>
          <blockquote class="evidence-text">{{ detail.text }}</blockquote>
          <a v-if="link" class="evidence-source" :href="link" target="_blank" rel="noopener noreferrer">
            {{ tx('在 SEC 打开原文 ↗') }}
          </a>
          <p class="evidence-note">{{ tx('原文段落来自本次检索结果。回答只能依据这段内容；若回答中的数字或结论在段落里找不到，请以原文为准。') }}</p>
        </template>
        <p v-else class="evidence-missing">
          {{ tx('未找到 {0} 的详情。它可能不在本次检索结果中，回答引用的编号需要与检索结果一致。', activeEvidence.id) }}
        </p>
      </div>
    </div>
  </Transition>
</template>

<style scoped>
.evidence-overlay { position: fixed; inset: 0; z-index: 50; display: flex; align-items: center; justify-content: center; padding: 16px; background: rgba(0, 0, 0, 0.7); }
.evidence-dialog { width: min(680px, 100%); max-height: 85vh; overflow: auto; padding: 22px 26px; border-radius: 18px; border: 1px solid var(--line); background: var(--bg); }
.evidence-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; }
.evidence-id { font: 400 22px/1.3 var(--serif); }
.evidence-close { width: 34px; height: 34px; border-radius: 50%; text-align: center; }
.evidence-close:hover { background: var(--soft); }
.evidence-meta, .evidence-note { margin-top: 6px; font-size: 13px; color: var(--mute); }
.evidence-text { margin: 16px 0; padding-left: 16px; border-left: 2px dotted var(--mute); white-space: pre-wrap; overflow-wrap: anywhere; max-height: 45vh; overflow: auto; }
.fade-enter-active, .fade-leave-active { transition: opacity 0.15s ease; }
.fade-enter-from, .fade-leave-to { opacity: 0; }
</style>
