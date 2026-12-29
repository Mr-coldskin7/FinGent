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
.markdown-body { overflow-wrap: anywhere; }
.markdown-body :deep(:is(h1, h2, h3, h4)) { margin: 22px 0 8px; font: 400 22px/1.35 var(--serif); }
.markdown-body :deep(:is(h3, h4)) { font: 600 15px/1.5 var(--sans); }
.markdown-body :deep(:is(p, ul, ol, pre, blockquote, table)) { margin-bottom: 12px; }
.markdown-body :deep(> :first-child) { margin-top: 0; }
.markdown-body :deep(> :last-child) { margin-bottom: 0; }
.markdown-body :deep(:is(ul, ol)) { padding-left: 20px; }
.markdown-body :deep(li) { margin-bottom: 4px; }
.markdown-body :deep(hr) { border: 0; border-top: 2px dotted var(--off); margin: 22px 0; }
.markdown-body :deep(code) { font: 0.88em ui-monospace, Menlo, monospace; background: var(--soft); padding: 2px 6px; border-radius: 6px; }
.markdown-body :deep(pre) { background: var(--soft); padding: 12px 16px; border-radius: 12px; overflow-x: auto; }
.markdown-body :deep(pre code) { background: none; padding: 0; }
.markdown-body :deep(blockquote) { border-left: 2px dotted var(--mute); padding-left: 14px; color: var(--mute); }
.markdown-body :deep(table) { display: block; max-width: 100%; overflow-x: auto; border-collapse: collapse; }
.markdown-body :deep(:is(th, td)) { padding: 8px 14px 8px 0; border-bottom: 1px solid var(--line); text-align: left; overflow-wrap: normal; }
.markdown-body :deep(th) { font-weight: 400; color: var(--mute); }
.markdown-body :deep(a[href^="#evidence-"]) { font-size: 0.86em; padding: 0 2px; }
.markdown-body :deep(.cite-invalid) { font-size: 0.86em; color: var(--mute); text-decoration: line-through; }
</style>
