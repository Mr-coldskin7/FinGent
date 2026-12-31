import { flushPromises, mount } from '@vue/test-utils';
import { nextTick } from 'vue';
import { afterEach, expect, it, vi } from 'vitest';
import { opened, requested } from '../../src/utils/risk';

vi.mock('../../src/components/risk/Workspace.vue', () => ({ __esModule: true, default: { template: '<div data-work />' } }));
vi.mock('../../src/components/risk/ReviewBoard.vue', () => ({ __esModule: true, default: { template: '<div data-review />' } }));
vi.mock('../../src/components/risk/SourcePanel.vue', () => ({ __esModule: true, default: { props: ['kind'], template: '<div><i :data-kind="kind" /><input data-note /></div>' } }));
vi.mock('../../src/replay/Replay.vue', () => ({ __esModule: true, default: { template: '<div data-replay />' } }));
import RiskCenter from '../../src/components/risk/RiskCenter.vue';

afterEach(() => {
  requested.value = null;
  opened.value = null;
});

it('首页是整条审查链路，逐条预警和规则在旁边，切换时不丢没提交的内容', async () => {
  const w = mount(RiskCenter);
  const click = async (name: string) => {
    await w.findAll('button').find((b) => b.text() === name)!.trigger('click');
    await flushPromises();
  };
  expect(w.get('[data-review]').attributes('style')).toBeUndefined();
  expect(w.get('[data-work]').attributes('style')).toContain('none');
  expect(w.findAll('[role=tab]')).toHaveLength(0);
  await click('规则与数据');
  await vi.waitFor(() => expect(w.find('[data-kind=grading]').exists()).toBe(true));
  await w.get('[data-note]').setValue('没提交');
  await click('付款指令');
  expect(w.find('[data-kind=payment]').exists()).toBe(true);
  await click('分级规则');
  expect((w.get('[data-note]').element as HTMLInputElement).value).toBe('没提交');
  // A consultation or an alert asked for elsewhere leads back to the desk.
  requested.value = { event: {}, title: 't' };
  await nextTick();
  expect(w.find('[data-kind]').exists()).toBe(false);
  expect(w.get('[data-work]').attributes('style') ?? '').not.toContain('none');
  w.unmount();
});
