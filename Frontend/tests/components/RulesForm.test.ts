import { flushPromises, mount } from '@vue/test-utils';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import RulesForm from '../../src/components/risk/RulesForm.vue';
import { agents, type AgentInfo } from '../../src/utils/studio';

const step = (at: number, points: number) => ({ at, points });
const grading = {
  price_move: [step(2, 1), step(3, 2)], volume: [step(2, 1)], annual_volatility: [step(0.4, 1)], bearish_share: [step(0, 1), step(0.5, 2)],
  direct_weight: [step(0.05, 1), step(0.2, 2)], indirect_weight: [step(0.05, 1)], medium_score: 3, high_score: 5, strong_sell_is_high: true,
  role_weights: {}, low_confidence: 0.5, severe_stress_loss: 0.05,
};
const sent: { url: string; method: string; body: any }[] = [];

beforeEach(() => {
  vi.useFakeTimers();
  sent.length = 0;
  agents.value = [{ name: 'risk-manager', display_name: '风控分析' } as AgentInfo];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const body = init?.body ? JSON.parse(String(init.body)) : null;
    sent.push({ url, method: init?.method ?? 'GET', body });
    if (url.endsWith('/preview')) return Response.json({ checked: 4, changes: [{ title: '英伟达大跌', before: 'MEDIUM', after: 'HIGH' }] });
    return Response.json({ policy: { grading: body?.grading ?? grading }, defaults: { grading }, version: body ? 1 : 0, saved_at: body ? '2026-12-31T18:00:00+08:00' : '' });
  }));
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  agents.value = [];
});

it('改动先试算，保存后成为新的一版；百分比按 0 到 1 发送', async () => {
  const w = mount(RulesForm, { props: { section: 'grading' } });
  await flushPromises();
  const save = () => w.findAll('button').find((b) => b.text() === '保存')!;
  expect(w.text()).toContain('当前是默认规则');
  expect(save().attributes('disabled')).toBeDefined();

  const line = w.get('[aria-label="单一组合的直接持仓占比，第 2 档界线"]');
  expect((line.element as HTMLInputElement).value).toBe('20');
  await line.setValue('15');
  await vi.advanceTimersByTimeAsync(500);
  await flushPromises();
  expect(sent[sent.length - 1]!.body.grading.direct_weight[1]).toEqual({ at: 0.15, points: 2 });
  expect(w.text()).toContain('用已有的 4 条预警试算，1 条会变');
  expect(w.text()).toContain('英伟达大跌');
  expect(sent.some((s) => s.method === 'PUT')).toBe(false);

  await w.get('form').trigger('submit');
  await flushPromises();
  expect(sent[sent.length - 1]!.method).toBe('PUT');
  expect(w.text()).toContain('已保存');
  expect(w.emitted('saved')).toHaveLength(1);
});

it('改回原值不算修改，空着的数字不能保存', async () => {
  const w = mount(RulesForm, { props: { section: 'grading' } });
  await flushPromises();
  const role = w.findAll('label').find((l) => l.text() === '风控分析')!.get('input');
  await role.setValue('2');
  expect(w.text()).toContain('放弃修改');
  await role.setValue('1');
  expect(w.text()).not.toContain('放弃修改');
  await role.setValue('');
  expect(w.findAll('button').find((b) => b.text() === '保存')!.attributes('disabled')).toBeDefined();
  await vi.advanceTimersByTimeAsync(500);
  expect(sent.some((s) => s.url.endsWith('/preview'))).toBe(false);
});
