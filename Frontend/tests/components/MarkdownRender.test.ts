// @vitest-environment jsdom
// DOMPurify 依赖真实的 DOM 行为；happy-dom 下它会漏清 javascript: 链接、误删标题，结论不可信，所以这里用 jsdom。
import { mount } from '@vue/test-utils';
import { afterEach, describe, expect, it } from 'vitest';
import MarkdownRender from '../../src/components/MarkdownRender.vue';
import { activeEvidence, closeEvidence, type CitationReport } from '../../src/utils/citations';

const citations: CitationReport = {
  retrieved: ['E1', 'E2'],
  cited: ['E1', 'E7'],
  valid: ['E1'],
  invalid: ['E7'],
  valid_rate: 0.5,
  used_evidence: true,
};

afterEach(() => closeEvidence());

describe('MarkdownRender：XSS 清洗（模型输出与搜索内容不可信）', () => {
  it.each([
    ['<script>window.__pwned = 1</script>', 'script'],
    ['<img src=x onerror="window.__pwned=1">', 'onerror'],
    ['[点我](javascript:alert(1))', 'javascript:'],
    ['<a href="javascript:alert(1)">x</a>', 'javascript:'],
    ['<iframe src="https://evil.example"></iframe>', 'iframe'],
    ['<svg><script>alert(1)</script></svg>', 'script'],
  ])('%s 被清洗掉', (payload, forbidden) => {
    const w = mount(MarkdownRender, { props: { content: payload } });
    expect(w.html().toLowerCase()).not.toContain(forbidden);
    expect((window as any).__pwned).toBeUndefined();
  });

  it('正常 markdown 正常渲染', () => {
    const w = mount(MarkdownRender, { props: { content: '## 结论\n\n**买入**，仓位 `30%`' } });
    expect(w.find('h2').text()).toBe('结论');
    expect(w.find('strong').text()).toBe('买入');
    expect(w.find('code').text()).toBe('30%');
  });
});

describe('MarkdownRender：财报引用', () => {
  it('有效引用渲染成链接，点击打开证据弹窗而不是跳转', async () => {
    const w = mount(MarkdownRender, { props: { content: '毛利率提升 [E1]', citations } });
    const link = w.find('a[href="#evidence-E1"]');
    expect(link.exists()).toBe(true);
    expect(link.text()).toBe('[E1]');
    await link.trigger('click');
    expect(activeEvidence.value?.id).toBe('E1');
  });

  it('无效引用标红，不可点击', () => {
    const w = mount(MarkdownRender, { props: { content: '见 [E7]', citations } });
    expect(w.find('.cite-invalid').text()).toBe('[E7]');
    expect(w.find('a[href="#evidence-E7"]').exists()).toBe(false);
  });

  it('没有引用报告时 [E1] 原样显示，点击不会打开弹窗', async () => {
    const w = mount(MarkdownRender, { props: { content: '[E1]' } });
    expect(w.text()).toContain('[E1]');
    await w.trigger('click');
    expect(activeEvidence.value).toBeNull();
  });
});
