import { mount } from '@vue/test-utils';
import { afterEach, describe, expect, it } from 'vitest';
import CitationBox from '../../src/components/CitationBox.vue';
import { activeEvidence, closeEvidence, type CitationReport, type EvidenceDetail } from '../../src/utils/citations';

const ev = (section: string): EvidenceDetail => ({
  header: `NVDA 10-K 2025 Item ${section}`,
  ticker: 'NVDA',
  fiscal_year: 2025,
  section,
  section_title: 'Risk Factors',
  filed_at: '2025-02-26',
  source_url: 'https://www.sec.gov/x',
  text: '...',
});

afterEach(() => closeEvidence());

describe('CitationBox', () => {
  it('显示摘要与被引用的有效证据，点击打开对应证据', async () => {
    const citations: CitationReport = {
      retrieved: ['E1', 'E2', 'E3'],
      cited: ['E1', 'E3'],
      valid: ['E1', 'E3'],
      invalid: [],
      valid_rate: 1,
      used_evidence: true,
      evidence: { E1: ev('1A'), E3: ev('7') },
    };
    const w = mount(CitationBox, { props: { citations } });
    expect(w.text()).toContain('年报依据：检索 3 段 · 引用有效 2/2');
    expect(w.find('.evidence-box').classes()).not.toContain('warn');
    const chips = w.findAll('.evidence-chip');
    expect(chips.map((c) => c.find('.chip-id').text())).toEqual(['E1', 'E3']);
    expect(chips[1]!.text()).toContain('NVDA · Item 7 · 2025');
    await chips[1]!.trigger('click');
    expect(activeEvidence.value?.id).toBe('E3');
  });

  it('有效编号缺证据详情时不出现空按钮；有无效引用时告警', () => {
    const citations: CitationReport = {
      retrieved: ['E1'],
      cited: ['E1', 'E5'],
      valid: ['E1'],
      invalid: ['E5'],
      valid_rate: 0.5,
      used_evidence: true,
      evidence: {},
    };
    const w = mount(CitationBox, { props: { citations } });
    expect(w.findAll('.evidence-chip')).toHaveLength(0);
    expect(w.find('.evidence-box').classes()).toContain('warn');
  });

  it('没有检索时整个组件不渲染', () => {
    const w = mount(CitationBox, {
      props: { citations: { retrieved: [], cited: [], valid: [], invalid: [], valid_rate: null, used_evidence: false } },
    });
    expect(w.find('.evidence-box').exists()).toBe(false);
  });
});
