import { flushPromises, mount } from '@vue/test-utils';
import { expect, it, vi } from 'vitest';
import AgentEditor from '../../src/components/studio/AgentEditor.vue';

const role = (custom: boolean) => ({
  agent: {
    name: 'x', custom, display_name: '老价值', color: '#112233', avatar: '🐻', description: '看估值',
    instructions: '只信现金流', tools: ['get_stock_price'], default_vote: false,
  },
});

function mountEditor(name: string | null, custom = true, save: Response = json({ name: 'custom-1' })) {
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method && init.method !== 'GET') return save;
    return url.endsWith('/tools') ? json({ tools: [{ name: 'get_stock_price', description: '' }] }) : json(role(custom));
  });
  vi.stubGlobal('fetch', fetchMock);
  return { w: mount(AgentEditor, { props: { name } }), sent: () => fetchMock.mock.calls.filter(([, i]) => i?.method !== 'GET') };
}
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

it('新建角色，保存后返回标识', async () => {
  const { w, sent } = mountEditor(null);
  await flushPromises();
  await w.find('input[required]').setValue('怀疑者');
  await w.get('[aria-label="使用头像：小猫"]').trigger('click');
  await w.get('form').trigger('submit');
  await flushPromises();
  const [url, init] = sent()[0]!;
  expect([url.split('/api/v1')[1], init!.method]).toEqual(['/studio/agents', 'POST']);
  expect(JSON.parse(String(init!.body))).toMatchObject({ display_name: '怀疑者', avatar: expect.stringMatching(/^bot:3-\d$/) });
  expect(w.emitted('saved')).toEqual([['custom-1']]);
});

it('内置角色只保存资料；复制后作为新角色提交', async () => {
  const { w, sent } = mountEditor('morefit', false);
  await flushPromises();
  expect(w.find('textarea').exists()).toBe(false);
  await w.findAll('button').find((b) => b.text() === '复制成新角色')!.trigger('click');
  expect(w.get('textarea').element.value).toBe('只信现金流');
  await w.get('form').trigger('submit');
  await flushPromises();
  expect(sent()[0]![1]!.method).toBe('POST');
});

it('删除需要确认；失败时显示后端给的原因', async () => {
  const { w, sent } = mountEditor('custom-1', true, json({ detail: '这个角色还在工作流里使用：早会' }, 400));
  await flushPromises();
  const press = (t: string) => w.findAll('button').find((b) => b.text() === t)!.trigger('click');
  await press('删除');
  expect(sent()).toHaveLength(0);
  await press('确认删除');
  await flushPromises();
  expect(w.get('[role=alert]').text()).toContain('早会');
  expect(w.emitted('deleted')).toBeUndefined();
});
