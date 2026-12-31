import { mount } from '@vue/test-utils';
import { expect, it } from 'vitest';
import Sidebar from '../../src/components/Sidebar.vue';

it('「更多」能展开也能收起；打开里面的页面时自动展开', async () => {
  const w = mount(Sidebar, { props: { current: 'chat', open: false, chats: [], chat: null, username: '' }, global: { stubs: { SentinelState: true } } });
  const more = w.get('[data-test=more]');
  expect(w.text()).not.toContain('评测');
  await more.trigger('click');
  expect(w.text()).toContain('评测');
  expect(more.text()).toBe('收起');
  await more.trigger('click');
  expect(w.text()).not.toContain('评测');
  await w.setProps({ current: 'rules' });
  expect(w.text()).toContain('规则');
  w.unmount();
});
