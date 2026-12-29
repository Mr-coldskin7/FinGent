import { describe, expect, it } from 'vitest';
import {
  activeEvidence,
  citationSummary,
  closeEvidence,
  describeFilingsCall,
  describeToolResultTitle,
  linkifyCitations,
  openEvidence,
  safeUrl,
  type CitationReport,
} from '../../src/utils/citations';

const report = (over: Partial<CitationReport> = {}): CitationReport => ({
  retrieved: ['E1', 'E2', 'E3'],
  cited: ['E1', 'E9'],
  valid: ['E1', 'E2'],
  invalid: ['E9'],
  valid_rate: 0.5,
  used_evidence: true,
  ...over,
});

describe('linkifyCitations', () => {
  it('有效编号变成证据链接，无效编号标红', () => {
    const out = linkifyCitations('营收增长 [E1]，但 [E9] 不存在', report());
    expect(out).toContain('[\\[E1\\]](#evidence-E1)');
    expect(out).toContain('<span class="cite-invalid"');
    expect(out).toContain('[E9]</span>');
  });

  it('纯引用组 [E1, E2] 拆成相邻链接', () => {
    expect(linkifyCitations('[E1, E2]', report())).toBe('[\\[E1\\]](#evidence-E1)[\\[E2\\]](#evidence-E2)');
  });

  it('全角括号与编号前导零', () => {
    expect(linkifyCitations('【E01】', report())).toBe('[\\[E1\\]](#evidence-E1)');
  });

  it('混有其它文字的括号保留原文，只替换编号', () => {
    expect(linkifyCitations('[Item 1A, E1]', report())).toBe('\\[Item 1A, [\\[E1\\]](#evidence-E1)\\]');
  });

  it('不含编号的方括号不动（如 [E2E tests]）', () => {
    expect(linkifyCitations('see [E2E tests]', report())).toBe('see [E2E tests]');
  });

  it('没有引用报告或报告出错时原样返回', () => {
    expect(linkifyCitations('[E1]', null)).toBe('[E1]');
    expect(linkifyCitations('[E1]', { error: 'x' } as unknown as CitationReport)).toBe('[E1]');
  });
});

describe('思维链文案', () => {
  it('search_filings 调用', () => {
    expect(describeFilingsCall('search_filings', { ticker: 'nvda', sections: ['1A', '7'], query: '风险', as_of: '2025-01-01' })).toEqual({
      title: '检索年报 · NVDA',
      content: 'Item 1A / Item 7 · 截至 2025-01-01 · 查询：风险',
    });
    expect(describeFilingsCall('search_filings', {})?.content).toBe('全部章节 · 查询：');
    expect(describeFilingsCall('get_stock_price', {})).toBeNull();
  });

  it('工具返回标题', () => {
    expect(describeToolResultTitle('检索到 4 段相关内容')).toBe('年报检索 · 命中 4 段');
    expect(describeToolResultTitle('[资料不足] ...')).toBe('年报检索 · 资料不足');
    expect(describeToolResultTitle('[检索不可用] ...')).toBe('年报检索 · 不可用');
    expect(describeToolResultTitle('')).toBe('工具返回结果');
  });
});

describe('safeUrl', () => {
  it('只放行 http(s)', () => {
    expect(safeUrl('https://sec.gov/a')).toBe('https://sec.gov/a');
    expect(safeUrl('javascript:alert(1)')).toBeNull();
    expect(safeUrl('data:text/html,x')).toBeNull();
    expect(safeUrl('not a url')).toBeNull();
    expect(safeUrl(undefined)).toBeNull();
  });
});

describe('citationSummary', () => {
  it('有无效引用时告警', () => {
    expect(citationSummary(report())).toEqual({ text: '年报依据：检索 3 段 · 引用有效 2/3', warn: true });
  });
  it('全部有效不告警；未引用告警', () => {
    expect(citationSummary(report({ invalid: [], valid_rate: 1 }))?.warn).toBe(false);
    expect(citationSummary(report({ valid: [], invalid: [], valid_rate: null }))).toEqual({
      text: '年报依据：检索 3 段 · 未引用',
      warn: true,
    });
  });
  it('没有检索时不显示', () => {
    expect(citationSummary(report({ retrieved: [] }))).toBeNull();
    expect(citationSummary(null)).toBeNull();
  });
});

describe('证据弹窗状态', () => {
  it('打开时编号转大写，关闭后清空', () => {
    openEvidence('e2', report());
    expect(activeEvidence.value?.id).toBe('E2');
    closeEvidence();
    expect(activeEvidence.value).toBeNull();
  });
});
