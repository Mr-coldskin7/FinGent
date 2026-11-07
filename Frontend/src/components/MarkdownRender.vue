<script setup lang="ts">
import { computed } from 'vue';
import { marked } from 'marked';
import DOMPurify from 'dompurify';
import { linkifyCitations, openEvidence, type CitationReport } from '../utils/citations';

interface Props {
  content: string;
  /** 财报引用校验结果；提供时 [E#] 变成可点击的证据链接 */
  citations?: CitationReport | null;
}

const props = defineProps<Props>();

// 配置 marked
marked.setOptions({
  breaks: true,
  gfm: true,
});

// 模型输出与联网搜索内容都可能含有恶意 HTML/脚本。渲染前必须清洗，否则可通过 XSS 读取
// localStorage 中的 API 访问令牌（见 docs/AUTH.md）。
const renderedHtml = computed(() => {
  const source = linkifyCitations(props.content, props.citations);
  return DOMPurify.sanitize(marked.parse(source) as string);
});

// 证据链接是 #evidence-E# 锚点：拦截点击，打开弹窗而不是跳转页面
function onClick(e: MouseEvent) {
  const target = (e.target as HTMLElement | null)?.closest?.('a[href^="#evidence-"]') as HTMLAnchorElement | null;
  if (!target || !props.citations) return;
  e.preventDefault();
  openEvidence(target.getAttribute('href')!.replace('#evidence-', ''), props.citations);
}
</script>

<template>
  <div class="markdown-body" v-html="renderedHtml" @click="onClick"></div>
</template>

<style scoped>
.markdown-body {
  color: rgba(255,255,255,0.85);
  font-size: 0.9375rem;
  line-height: 1.8;
}

.markdown-body :deep(h1),
.markdown-body :deep(h2),
.markdown-body :deep(h3),
.markdown-body :deep(h4) {
  color: #e4e4e7;
  margin-top: 1.5rem;
  margin-bottom: 0.75rem;
  font-weight: 600;
}

.markdown-body :deep(h1) {
  font-size: 1.5rem;
  border-bottom: 1px solid rgba(255,255,255,0.08);
  padding-bottom: 0.5rem;
}

.markdown-body :deep(h2) {
  font-size: 1.25rem;
}

.markdown-body :deep(h3) {
  font-size: 1.125rem;
}

.markdown-body :deep(h4) {
  font-size: 1rem;
}

.markdown-body :deep(p) {
  margin-bottom: 1rem;
}

.markdown-body :deep(strong) {
  color: #60a5fa;
  font-weight: 600;
}

.markdown-body :deep(em) {
  color: #fbbf24;
  font-style: italic;
}

/* 财报证据链接：有效引用可点，无效引用标红 */
.markdown-body :deep(a[href^="#evidence-"]) {
  color: #fbbf24;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.8em;
  text-decoration: none;
  padding: 0 0.15em;
  border-radius: 4px;
  background: rgba(251, 191, 36, 0.1);
  cursor: pointer;
}

.markdown-body :deep(a[href^="#evidence-"]:hover) {
  background: rgba(251, 191, 36, 0.22);
  text-decoration: underline;
}

.markdown-body :deep(.cite-invalid) {
  color: #f87171;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.8em;
  text-decoration: line-through;
}

.markdown-body :deep(hr) {
  border: none;
  border-top: 1px solid rgba(255,255,255,0.08);
  margin: 1.5rem 0;
}

.markdown-body :deep(ul),
.markdown-body :deep(ol) {
  margin-left: 1.5rem;
  margin-bottom: 1rem;
}

.markdown-body :deep(li) {
  margin-bottom: 0.5rem;
}

.markdown-body :deep(code) {
  background: rgba(255,255,255,0.05);
  padding: 0.2rem 0.4rem;
  border-radius: 0.25rem;
  font-family: monospace;
  font-size: 0.875em;
  color: #fbbf24;
}

.markdown-body :deep(pre) {
  background: rgba(255,255,255,0.05);
  padding: 1rem;
  border-radius: 0.5rem;
  overflow-x: auto;
  margin-bottom: 1rem;
}

.markdown-body :deep(pre code) {
  background: none;
  padding: 0;
  color: rgba(255,255,255,0.8);
}

.markdown-body :deep(blockquote) {
  border-left: 3px solid #3b82f6;
  padding-left: 1rem;
  margin-left: 0;
  margin-bottom: 1rem;
  color: rgba(255,255,255,0.7);
}

.markdown-body :deep(a) {
  color: #60a5fa;
  text-decoration: none;
}

.markdown-body :deep(a:hover) {
  text-decoration: underline;
}

.markdown-body :deep(table) {
  width: 100%;
  border-collapse: collapse;
  margin-bottom: 1rem;
}

.markdown-body :deep(th),
.markdown-body :deep(td) {
  padding: 0.625rem;
  text-align: left;
  border-bottom: 1px solid rgba(255,255,255,0.08);
}

.markdown-body :deep(th) {
  color: rgba(255,255,255,0.6);
  font-weight: 600;
}
</style>
