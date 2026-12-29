/**
 * 财报证据（RAG）的前端工具：
 *  - 思维链里把 search_filings 调用/结果写成可读的步骤；
 *  - 把回答中的 [E#] 替换成可点击的证据链接（无效编号标红）；
 *  - 证据弹窗的开关状态（全局一个，由 App 挂载 EvidenceModal）。
 *
 * 后端协议（RAG/citations.py::check_citations）：
 *   citations = { retrieved, cited, valid, invalid, valid_rate, used_evidence, evidence: { E#: {...} } }
 */
import { tx } from './i18n';
import { ref } from 'vue';

export interface EvidenceDetail {
  header: string;
  ticker: string;
  fiscal_year: number;
  section: string;
  section_title: string;
  filed_at: string;
  source_url: string;
  text: string;
}

export interface CitationReport {
  retrieved: string[];
  cited: string[];
  valid: string[];
  invalid: string[];
  valid_rate: number | null;
  used_evidence: boolean;
  evidence?: Record<string, EvidenceDetail>;
}

export const FILINGS_TOOL = 'search_filings';

// ── 思维链文案 ─────────────────────────────────────────────────────

/** search_filings 的调用：返回思维链步骤的标题与内容；其它工具返回 null。 */
export function describeFilingsCall(name: string, args: any): { title: string; content: string } | null {
  if (name !== FILINGS_TOOL) return null;
  const ticker = String(args?.ticker ?? '').toUpperCase() || '?';
  const sections: string[] = Array.isArray(args?.sections) && args.sections.length
    ? args.sections.map((s: string) => `Item ${s}`)
    : [tx('全部章节')];
  const asOf = args?.as_of ? tx(' · 截至 {0}', args.as_of) : '';
  return {
    title: tx('检索年报 · {0}', ticker),
    content: tx('{0}{1} · 查询：{2}', sections.join(' / '), asOf, args?.query ?? ''),
  };
}

/** 工具返回的标题。search_filings 的结果以固定前缀开头，据此识别（内容在 tool_chain 中已截断到 80 字，前缀足够）。 */
export function describeToolResultTitle(content: string): string {
  const hit = /^检索到 (\d+) 段/.exec(content || '');
  if (hit) return tx('年报检索 · 命中 {0} 段', hit[1]);
  if ((content || '').startsWith('[资料不足]')) return tx('年报检索 · 资料不足');
  if ((content || '').startsWith('[检索不可用]')) return tx('年报检索 · 不可用');
  return tx('工具返回结果');
}

// ── 回答中的引用标记 ───────────────────────────────────────────────

// 与 RAG/citations.py 保持一致：方括号或全角方括号内含 E# 的都算引用组
const BRACKET = /\[([^\]\n]{1,80})\]|【([^】\n]{1,80})】/g;
const EID = /\bE(\d{1,5})\b/gi;

/**
 * 把回答中的 [E#] 替换为 markdown 链接 `[E#](#evidence-E#)`（有效）或红色标记（无效）。
 * 没有引用报告（citations 为空）时原样返回：此时没有检索，编号没有对应的证据。
 */
export function linkifyCitations(text: string, citations?: CitationReport | null): string {
  // 校验本身出错时（graph.py 写入 { error }）没有 valid 列表，不能把所有引用都标成无效
  if (!text || !citations || !Array.isArray(citations.valid)) return text;
  const valid = new Set(citations.valid.map((x) => x.toUpperCase()));
  return text.replace(BRACKET, (whole: string, a?: string, b?: string) => {
    const inner = a ?? b ?? '';
    // 每个编号单独输出为 [\[E#\]](#evidence-E#)：转义方括号保证显示为 [E#]，
    // 且相邻引用 [E1][E2] 不会被 markdown 误解析成引用式链接。
    const tokens: string[] = [];
    const replaced = inner.replace(EID, (_m, num: string) => {
      const id = `E${Number(num)}`;
      const token = valid.has(id)
        ? `[\\[${id}\\]](#evidence-${id})`
        : `<span class="cite-invalid" title="未在本次检索结果中">[${id}]</span>`;
      tokens.push(token);
      return token;
    });
    if (!tokens.length) return whole; // 没有编号，如 [E2E tests]
    // 纯引用组 [E1, E2] 拆成相邻链接；混有其它文字的 [Item 1A, E12] 保留原文，只替换编号
    if (!inner.replace(EID, '').replace(/[\s,，;；、/]/g, '')) return tokens.join('');
    return a !== undefined ? `\\[${replaced}\\]` : `【${replaced}】`;
  });
}

// ── 证据弹窗状态 ──────────────────────────────────────────────────

export const activeEvidence = ref<{ id: string; citations: CitationReport } | null>(null);

export function openEvidence(id: string, citations: CitationReport) {
  activeEvidence.value = { id: id.toUpperCase(), citations };
}

export function closeEvidence() {
  activeEvidence.value = null;
}

/** 只允许 http(s) 链接，防止 javascript: 等协议。 */
export function safeUrl(url: string | undefined): string | null {
  if (!url) return null;
  try {
    const u = new URL(url);
    return u.protocol === 'http:' || u.protocol === 'https:' ? u.href : null;
  } catch {
    return null;
  }
}

/** 引用摘要：有效率与依据段数。 */
export function citationSummary(c?: CitationReport | null): { text: string; warn: boolean } | null {
  if (!c || !c.retrieved?.length) return null;
  const used = c.valid?.length ?? 0;
  const inv = c.invalid?.length ?? 0;
  const rate = c.valid_rate == null ? tx('未引用') : tx('引用有效 {0}/{1}', used, used + inv);
  return { text: tx('年报依据：检索 {0} 段 · {1}', c.retrieved.length, rate), warn: inv > 0 || used === 0 };
}
