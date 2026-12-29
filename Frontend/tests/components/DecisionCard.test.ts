import { mount } from '@vue/test-utils';
import { describe, expect, it } from 'vitest';
import DecisionCard from '../../src/components/DecisionCard.vue';
import type { Decision } from '../../src/types/index';

const decision = (over: Partial<Decision> = {}): Decision => ({
  symbol: 'NVDA',
  vote: 'BUY',
  reason: '量价配合良好',
  target_position_pct: 0.4,
  confidence: 0.8,
  ...over,
});

describe('DecisionCard', () => {
  it.each([
    ['STRONG_BUY', '强烈买入'],
    ['BUY', '买入'],
    ['HOLD', '持有观望'],
    ['REDUCE', '减仓'],
    ['SELL', '卖出'],
    ['STRONG_SELL', '强烈卖出'],
  ] as const)('投票 %s 显示为「%s」', (vote, label) => {
    const w = mount(DecisionCard, { props: { decision: decision({ vote }) } });
    expect(w.text()).toContain(label);
  });

  it('REDUCE 不能被显示成持有', () => {
    const w = mount(DecisionCard, { props: { decision: decision({ vote: 'REDUCE' }) } });
    expect(w.text()).not.toContain('持有观望');
  });

  it('仓位与置信度按百分比显示，超过 1 的值封顶 100%', () => {
    const w = mount(DecisionCard, { props: { decision: decision({ target_position_pct: 0.35, confidence: 1.7 }) } });
    expect(w.text()).toContain('35');
    expect(w.text()).toContain('100');
  });
});
