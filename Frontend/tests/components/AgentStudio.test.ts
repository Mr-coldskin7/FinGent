import { flushPromises, mount } from '@vue/test-utils';
import { afterEach, expect, it, vi } from 'vitest';

vi.mock('@vue-flow/core', () => import('../setup-flow'));
vi.mock('../../src/components/risk/SourcePanel.vue', () => ({ __esModule: true, default: { props: ['kind'], template: '<div :data-panel="kind" />' } }));
import AgentStudio from '../../src/components/studio/AgentStudio.vue';
import { agents, riskFlow, workflows, type AgentInfo } from '../../src/utils/studio';

afterEach(() => {
  vi.unstubAllGlobals();
  agents.value = [];
  workflows.value = [];
  riskFlow.value = null;
});

it('风控会诊模式预先摆好数据源和固定环节，保存后可以去风险指挥中心运行', async () => {
  const roles = ['anomaly-attribution', 'risk-manager'].map((name) => ({ name, display_name: name }) as AgentInfo);
  const saved: Record<string, unknown>[] = [];
  vi.stubGlobal('fetch', vi.fn(async (_url: string, init?: RequestInit) => {
    if (init?.method === 'POST') saved.push({ id: 'w1', ...JSON.parse(String(init.body)) });
    return Response.json({ agents: roles, workflows: saved, workflow: saved[0], tools: [] });
  }));
  riskFlow.value = 'older';
  const w = mount(AgentStudio, { props: { loading: false, progress: [] } as never });
  await flushPromises();
  await w.findAll('button').find((b) => b.text().startsWith('默认风险会诊'))!.trigger('click');
  await flushPromises();
  const ids = w.findAll('[data-node]').map((n) => n.attributes('data-node'));
  expect(ids).toEqual(expect.arrayContaining(['source:payment', 'source:financials', 'risk-manager', '预警', '人工确认', '推送']));
  await w.get('[aria-label="工作流名称"]').setValue('比赛风控');
  await w.findAll('button').find((b) => b.text() === '保存')!.trigger('click');
  await flushPromises();
  const sent = saved[0] as { mode: string; nodes: { agent: string }[] };
  expect(sent.mode).toBe('risk');
  // The fixed steps are only drawn, never saved.
  expect(sent.nodes.map((n) => n.agent)).not.toContain('预警');
  await w.findAll('button').find((b) => b.text() === '去风险指挥中心运行')!.trigger('click');
  expect(riskFlow.value).toBe('w1');
  expect(w.emitted('open-risk')).toHaveLength(1);
});

it('先看到全部工作流；空白画布里什么都没有，改过没保存时返回要确认', async () => {
  const roles = [{ name: 'morefit', display_name: 'morefit' } as AgentInfo];
  const mine = { id: 'w1', name: '早会', nodes: [{ agent: 'morefit', x: 0, y: 0 }], edges: [], mode: 'chat' };
  vi.stubGlobal('fetch', vi.fn(async () => Response.json({ agents: roles, workflows: [mine], tools: [] })));
  const w = mount(AgentStudio, { props: { loading: false, progress: [] } as never });
  await flushPromises();
  const button = (text: string) => w.findAll('button').find((b) => b.text().startsWith(text))!;
  expect(w.get('[data-testid="workflow"]').text()).toContain('早会');
  expect(w.find('.canvas').exists()).toBe(false);
  await button('空白画布').trigger('click');
  expect(w.findAll('[data-node]')).toHaveLength(0);
  await w.get('.palette .pick').trigger('click');
  await button('返回').trigger('click');
  expect(w.get('[role="alert"]').text()).toContain('还没保存');
  await button('放弃修改').trigger('click');
  await w.get('[data-testid="workflow"]').trigger('click');
  expect((w.get('[aria-label="工作流名称"]').element as HTMLInputElement).value).toBe('早会');
  expect(w.findAll('[data-node]').map((n) => n.attributes('data-node'))).toEqual(['morefit']);
});
