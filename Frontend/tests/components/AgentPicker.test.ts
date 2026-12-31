import { flushPromises, mount } from '@vue/test-utils';
import { describe, expect, it, vi } from 'vitest';
import AgentPicker from '../../src/components/AgentPicker.vue';
import WhoMenu from '../../src/components/chat/WhoMenu.vue';
import { agents, type AgentInfo } from '../../src/utils/studio';

const AGENTS = {
  agents: [
    { name: 'morefit', description: '基本面', builtin: true },
    { name: 'technical-nerd', description: '技术面', builtin: true },
    { name: 'risk-manager', description: '风控', builtin: true },
  ],
};

function mountWith(response: Response | Error, selected: string[] = []) {
  const fetchMock = response instanceof Error ? vi.fn().mockRejectedValue(response) : vi.fn().mockResolvedValue(response);
  vi.stubGlobal('fetch', fetchMock);
  const w = mount(AgentPicker, {
    props: { selected, 'onUpdate:selected': (v: string[]) => w.setProps({ selected: v }) },
  });
  return { w, fetchMock };
}

const chips = (w: ReturnType<typeof mount>) => w.findAll('button.chip');

describe('AgentPicker', () => {
  it('加载注册表，按中文标签显示；默认是「自动」', async () => {
    const { w, fetchMock } = mountWith(new Response(JSON.stringify(AGENTS)));
    await flushPromises();
    expect(fetchMock.mock.calls[0]![0]).toMatch(/\/api\/v1\/agents$/);
    expect(chips(w).map((c) => c.text())).toEqual(['自动', '基本面分析', '技术面分析', '风控分析']);
    expect(chips(w)[0]!.classes()).toContain('active');
  });

  it('点选为多选；再次点击取消；点「自动」清空', async () => {
    const { w } = mountWith(new Response(JSON.stringify(AGENTS)));
    await flushPromises();
    await chips(w)[1]!.trigger('click');
    await chips(w)[3]!.trigger('click');
    expect(w.props('selected')).toEqual(['morefit', 'risk-manager']);
    expect(w.text()).toContain('已选 2 个');
    await chips(w)[1]!.trigger('click');
    expect(w.props('selected')).toEqual(['risk-manager']);
    await chips(w)[0]!.trigger('click');
    expect(w.props('selected')).toEqual([]);
  });

  it.each([
    ['HTTP 500', new Response('oops', { status: 500 })],
    ['网络失败', new TypeError('Failed to fetch')],
    ['返回非 JSON', new Response('<html>')],
  ])('%s 时显示友好提示，仍可用自动模式', async (_name, res) => {
    const { w } = mountWith(res);
    await flushPromises();
    expect(w.text()).toContain('Agent 列表加载失败（自动模式仍可用）');
    expect(w.text()).not.toContain('Failed to fetch');
    expect(chips(w)).toHaveLength(1);
  });

  it('disabled 时所有按钮禁用', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify(AGENTS))));
    const w = mount(AgentPicker, { props: { selected: [], disabled: true } });
    await flushPromises();
    expect(chips(w).every((c) => c.attributes('disabled') !== undefined)).toBe(true);
  });

  it('选用工作流后不再看单独勾选的角色；点角色则退出工作流', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(AGENTS))));
    const w = mount(AgentPicker, {
      props: { selected: [] as string[], workflow: 'wf_1', 'onUpdate:workflow': (v: string) => w.setProps({ workflow: v }) },
    });
    await flushPromises();
    expect(w.find('.chip.active').exists()).toBe(false);
    await chips(w)[1]!.trigger('click');
    expect(w.props('workflow')).toBe('');
  });
});

it('发送键旁的菜单：选工作流后关上，角色可以多选', async () => {
  agents.value = AGENTS.agents as unknown as AgentInfo[];
  vi.stubGlobal('fetch', vi.fn(async () => Response.json({ workflows: [{ id: 'wf_1', name: '早会', nodes: [], edges: [] }] })));
  const w = mount(WhoMenu, {
    props: {
      label: '', roles: true, selected: [] as string[], workflow: 'gone',
      'onUpdate:selected': (v: string[]) => w.setProps({ selected: v }), 'onUpdate:workflow': (v: string) => w.setProps({ workflow: v }),
    },
  });
  await flushPromises();
  expect(w.props('workflow')).toBe(''); // it was deleted meanwhile
  const item = (text: string) => w.findAll('.menu button').find((b) => b.text().startsWith(text))!;
  await w.get('.pick').trigger('click');
  await item('基本面分析').trigger('click');
  await item('风控分析').trigger('click');
  expect(w.props('selected')).toEqual(['morefit', 'risk-manager']);
  await item('早会').trigger('click');
  expect([w.props('workflow'), w.props('selected')]).toEqual(['wf_1', []]);
  expect(w.find('.menu').exists()).toBe(false);
  w.unmount();
});
