import { describe, expect, it } from 'vitest';
import { agentColor, agentCssClass, agentFullName, agentLabel, canonicalAgentKey } from '../../src/utils/agents';

describe('canonicalAgentKey', () => {
  it.each([
    ['technical-nerd', 'technical-nerd'],
    ['TECHNICAL_NERD', 'technical-nerd'],
    ['TechnicalNerd', 'technical-nerd'],
    ['RiskManager', 'risk-manager'],
    ['Morefit', 'morefit'],
  ])('%s → %s', (input, expected) => {
    expect(canonicalAgentKey(input)).toBe(expected);
  });

  it('未知名字原样返回，空值返回空串', () => {
    expect(canonicalAgentKey('my-new-agent')).toBe('my-new-agent');
    expect(canonicalAgentKey(null)).toBe('');
    expect(canonicalAgentKey(undefined)).toBe('');
  });
});

describe('元数据查找', () => {
  it('已知 agent 返回标签/全名/颜色/样式类', () => {
    expect(agentLabel('risk-manager')).toBe('风控分析');
    expect(agentFullName('TECHNICAL_NERD')).toBe('技术面分析师');
    expect(agentColor('morefit')).toBe('#60a5fa');
    expect(agentCssClass('sentiment-analyzer')).toBe('sentimentanalyzer');
  });

  it('未知 agent 回落到名字本身与默认样式', () => {
    expect(agentLabel('custom-x')).toBe('custom-x');
    expect(agentColor('custom-x')).toBe('#6b7280');
    expect(agentCssClass('custom-x')).toBe('default');
  });
});
