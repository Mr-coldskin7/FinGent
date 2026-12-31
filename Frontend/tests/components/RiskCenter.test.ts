import { flushPromises, mount } from '@vue/test-utils';
import { nextTick } from 'vue';
import { afterEach, expect, it, vi } from 'vitest';
import { opened, requested } from '../../src/utils/risk';
import { VIEWS } from '../../src/utils/views';

vi.mock('../../src/components/risk/LiveDesk.vue', () => ({ __esModule: true, default: { template: '<div data-live />' } }));
vi.mock('../../src/components/risk/Overview.vue', () => ({ __esModule: true, default: { template: '<div data-overview />' } }));
vi.mock('../../src/components/risk/AmlPanel.vue', () => ({ __esModule: true, default: { template: '<div><input data-note /></div>' } }));
vi.mock('../../src/replay/Replay.vue', () => ({ __esModule: true, default: { template: '<div data-replay />' } }));

import RiskCenter from '../../src/components/risk/RiskCenter.vue';

afterEach(() => {
  requested.value = null;
  opened.value = null;
});

it('可疑交易是风险指挥中心的标签，不再是单独的页面', async () => {
  expect(Object.values(VIEWS)).not.toContain('可疑交易');
  const w = mount(RiskCenter);
  const tab = (name: string) => w.findAll('[role="tab"]').find((b) => b.text() === name)!;
  expect(w.findAll('[role="tab"]').map((b) => b.text())).toEqual(['风险总览', '现场会诊', '可疑交易', '付款指令', '经营监测', '信息源', '历史回放']);
  expect(w.find('[data-overview]').exists()).toBe(true);
  expect(w.find('[data-note]').exists()).toBe(false);

  await tab('可疑交易').trigger('click');
  await flushPromises();
  await vi.waitFor(() => expect(w.find('[data-note]').exists()).toBe(true));
  await w.get('[data-note]').setValue('未提交的备注');

  // Leaving and coming back keeps an unsent note.
  await tab('现场会诊').trigger('click');
  expect(w.find('[data-note]').exists()).toBe(false);
  await tab('可疑交易').trigger('click');
  expect((w.get('[data-note]').element as HTMLInputElement).value).toBe('未提交的备注');

  // A consultation requested elsewhere still opens the live desk.
  requested.value = { event: {}, title: 't' };
  await nextTick();
  expect(tab('现场会诊').attributes('aria-selected')).toBe('true');
  // And an alert opened from another tab leads back to the list.
  opened.value = 'alt_1';
  await nextTick();
  expect(w.find('[data-overview]').exists()).toBe(true);
  w.unmount();
});
