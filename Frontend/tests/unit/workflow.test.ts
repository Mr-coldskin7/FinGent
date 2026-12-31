import { describe, expect, it } from 'vitest';
import { agentAvatar, agentLabel, setAgentProfiles } from '../../src/utils/agents';
import { SHAPES, botValue, defaultBot, parseBot } from '../../src/utils/bot';
import { arrange, connectError, fullCanvas, isSource, levels, toGraph, type Edge } from '../../src/utils/workflow';

const chain: Edge[] = [['a', 'b'], ['b', 'c']];

describe('工作流', () => {
  it('按最长依赖分层，识别循环', () => {
    expect(levels(['a', 'b', 'c', 'd'], [...chain, ['a', 'c']])).toEqual({ a: 0, b: 1, c: 2, d: 0 });
    expect(levels(['a', 'b', 'c'], [...chain, ['c', 'a']])).toBeNull();
  });

  it.each([
    ['a', 'a', '自己'],
    ['a', 'b', '已经'],
    ['c', 'a', '循环'],
    ['a', 'c', ''],
  ])('%s → %s', (a, b, text) => {
    const error = connectError(['a', 'b', 'c'], chain, a, b);
    if (text) expect(error).toContain(text);
    else expect(error).toBe('');
  });

  it('限制链的长度', () => {
    const names = [...'abcdef'];
    const edges = names.slice(0, 4).map((n, i) => [n, names[i + 1]!] as Edge);
    expect(connectError(names, edges, 'e', 'f')).toContain('最多 5');
  });

  it('数据源只能作为起点，不占角色的链长，发送时和角色分开', () => {
    const names = ['source:payment', 'a', 'b'];
    expect(connectError(names, [], 'a', 'source:payment')).toContain('起点');
    expect(connectError(names, [], 'source:payment', 'b')).toBe('');
    expect(toGraph(names, [['source:payment', 'a'], ['a', 'b']])).toEqual({ nodes: ['a', 'b'], edges: [['a', 'b']], inputs: [['payment', 'a']] });
    expect(toGraph(['a'], [])).not.toHaveProperty('inputs');
    const { nodes } = fullCanvas(['a', 'b'], [['a', 'b']]);
    expect(nodes.filter((n) => n.x === 0).every((n) => isSource(n.agent))).toBe(true);
    expect(new Set(nodes.map((n) => `${n.x},${n.y}`)).size).toBe(nodes.length);
  });

  it('自动排列从左到右，且不重叠', () => {
    const out = arrange(['c', 'b', 'a', 'd'].map((agent) => ({ agent, x: 9, y: 9 })), chain);
    const x = Object.fromEntries(out.map((n) => [n.agent, n.x]));
    expect(x.a!).toBeLessThan(x.b!);
    expect(x.b!).toBeLessThan(x.c!);
    expect(new Set(out.map((n) => `${n.x},${n.y}`)).size).toBe(4);
  });
});

it('自定义名称和头像优先于内置名称', () => {
  setAgentProfiles([{ name: 'morefit', display_name: '老价值', avatar: '🐻' }]);
  expect([agentLabel('morefit'), agentAvatar('MOREFIT')]).toEqual(['老价值', '🐻']);
  setAgentProfiles([]);
  expect(agentLabel('morefit')).toBe('基本面分析');
});

it('机器人头像：同名固定，格式可还原，非法值不采用', () => {
  expect(defaultBot('custom-1')).toBe(defaultBot('custom-1'));
  for (const n of ['custom-1', 'morefit', '', '估值']) expect(botValue(parseBot(defaultBot(n))!)).toBe(defaultBot(n));
  expect([parseBot('🐻'), parseBot(`bot:${SHAPES.length}-0`)]).toEqual([null, null]);
});
