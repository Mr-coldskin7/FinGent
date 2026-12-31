import { flushPromises, mount } from '@vue/test-utils';
import { expect, it, vi } from 'vitest';
import RunsPage from '../../src/components/runs/RunsPage.vue';
import { openedRun } from '../../src/utils/runs';

const SEAT = { name: 'morefit', start_ms: 1000, end_ms: 9000, vote: 'BUY' };
const SUMMARY = { id: 'run_1', title: 'NVDA 怎么样', created_at: '2026-12-31T01:00:00+00:00', source: 'chat', status: 'done', ms: 10000, result: '', agents: [SEAT], tools: 1, steps: 3, thread_id: 't1' };
const STEPS = [
  { t_ms: 0, kind: 'stage', agent: '', title: '决定由谁回答', text: '指定了股票' },
  { t_ms: 1200, ms: 80, kind: 'tool', agent: 'morefit', title: '获取股价', input: 'NVDA', text: '100' },
  { t_ms: 8000, kind: 'report', agent: 'morefit', title: '提交结论', vote: 'BUY', text: '便宜' },
];

it('显示每一步，能只看一个角色、回到某一步、跳到对话、关闭保存', async () => {
  const sent: { url: string; method: string; body?: any }[] = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit = {}) => {
    sent.push({ url, method: init.method ?? 'GET', body: init.body && JSON.parse(String(init.body)) });
    const body = url.includes('/runs/run_1') ? { ...SUMMARY, steps: STEPS } : url.includes('/runs') ? { runs: [SUMMARY] } : { topics: [], stars: [], preferences: { save_runs: false } };
    return new Response(JSON.stringify(body));
  }));
  openedRun.value = 'run_1';
  const w = mount(RunsPage, { props: { userId: 'u' }, global: { stubs: { AgentAvatar: true } } });
  await flushPromises();
  expect(openedRun.value).toBe('');
  expect(w.findAll('[data-test=step]')).toHaveLength(3);
  expect(w.text()).toContain('100');

  await w.findAll('.lane')[1]!.trigger('click');
  expect(w.findAll('[data-test=step]')).toHaveLength(2);
  await w.get('input[type=range]').setValue(1);
  expect(w.findAll('[data-test=step]')[1]!.classes()).toContain('later');

  await w.findAll('.acts button')[0]!.trigger('click');
  expect(w.emitted('chat')).toEqual([['t1']]);

  await w.get('[data-test=save-runs]').setValue(false);
  await flushPromises();
  expect(sent[sent.length - 1]).toMatchObject({ method: 'PUT', body: { save_runs: false } });
  expect(w.text()).toContain('新的运行不会留下记录');
  w.unmount();
});
