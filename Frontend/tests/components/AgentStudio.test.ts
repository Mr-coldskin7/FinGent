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
  await w.get('[aria-label="选择工作流"]').setValue('risk');
  await flushPromises();
  const ids = w.findAll('[data-node]').map((n) => n.attributes('data-node'));
  expect(ids).toEqual(expect.arrayContaining(['source:payment', 'source:financials', 'risk-manager', '发现', '人工确认', '推送']));
  await w.get('[aria-label="工作流名称"]').setValue('比赛风控');
  await w.findAll('button').find((b) => b.text() === '保存')!.trigger('click');
  await flushPromises();
  const sent = saved[0] as { mode: string; nodes: { agent: string }[] };
  expect(sent.mode).toBe('risk');
  // The fixed steps are only drawn, never saved.
  expect(sent.nodes.map((n) => n.agent)).not.toContain('发现');
  await w.findAll('button').find((b) => b.text() === '去风险指挥中心运行')!.trigger('click');
  expect(riskFlow.value).toBe('w1');
  expect(w.emitted('open-risk')).toHaveLength(1);
});
