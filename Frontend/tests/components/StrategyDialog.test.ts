import { flushPromises, mount } from '@vue/test-utils';
import { expect, it, vi } from 'vitest';
import BacktestPanel from '../../src/components/BacktestPanel.vue';

const SPEC = { name: '金叉', buy: { conditions: [] } };
const LINES = { zh: ['买入到 100% 仓位：5 日均线 上穿 20 日均线'], en: ['Buy'] };
const builtIn = { name: 'ma_cross', label: '均线交叉', description: '说明', params: [] };
const saved = { name: 'own_1', label: '金叉', description: '', own: true, spec: SPEC, lines: LINES, params: [{ name: 'buy_1_left_days', label: '买入条件 1 天数', default: 5, min: 2, max: 250, integer: true }] };

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

async function setup(draft: () => Response) {
  let list: unknown[] = [builtIn];
  const sent: { url: string; method: string; body: any }[] = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit = {}) => {
    const method = init.method ?? 'GET';
    sent.push({ url, method, body: init.body ? JSON.parse(String(init.body)) : undefined });
    if (url.endsWith('/backtest-options')) return json({ strategies: list, agents: [], default_agents: [], model: 'm', model_cutoff: null, max_model_calls_limit: 1 });
    if (url.endsWith('/strategies/draft')) return draft();
    if (url.endsWith('/strategies/check')) return json({ spec: JSON.parse(String(init.body)), lines: LINES });
    if (url.endsWith('/strategies')) { list = [builtIn, saved]; return json({ name: 'own_1' }); }
    if (method === 'DELETE') { list = [builtIn]; return json({ success: true }); }
    return json({ records: [] });
  }));
  const w = mount(BacktestPanel, { attachTo: document.body, global: { stubs: { BacktestCandleChart: true, EquityDots: true } } });
  await flushPromises();
  await w.get('[data-test=new-strategy]').trigger('click');
  const say = async (text: string) => {
    await w.get('dialog textarea').setValue(text);
    await w.get('dialog .say').trigger('submit');
    await flushPromises();
  };
  return { w, sent, say, last: () => sent[sent.length - 1]! };
}

it('描述 → 看规则 → 保存后直接选中，其他已填内容不变；还能删除', async () => {
  const { w, sent, say } = await setup(() => json({ reply: '选了 5 日和 20 日', spec: SPEC, lines: LINES }));
  await w.get('input[placeholder^=AAPL]').setValue('0700.HK');
  expect(w.find('[data-test=rules]').exists()).toBe(false);
  await say('均线金叉买');
  expect(w.get('[data-test=rules]').text()).toContain('5 日均线 上穿 20 日均线');
  expect(w.get('.thread').text()).toContain('选了 5 日和 20 日');

  await say('改短一点');
  const second = sent.filter((s) => s.url.endsWith('/draft'))[1]!.body;
  expect(second.current).toEqual(SPEC);
  expect(second.turns.map((t: any) => t.role)).toEqual(['user', 'assistant', 'user']);

  await w.get('.keep input').setValue('我的金叉');
  await w.get('.keep').trigger('submit');
  await flushPromises();
  expect(sent.find((s) => s.url.endsWith('/strategies'))!.body.name).toBe('我的金叉');
  expect(w.find('dialog').exists()).toBe(false);
  expect(w.get<HTMLSelectElement>('[data-test=strategy]').element.value).toBe('own_1');
  expect(w.get<HTMLInputElement>('input[placeholder^=AAPL]').element.value).toBe('0700.HK');
  expect(w.get<HTMLInputElement>('[data-test=param]').element.value).toBe('5');

  await w.findAll('.about button').find((b) => b.text() === '删除')!.trigger('click');
  await w.get('[data-test=remove-strategy]').trigger('click');
  await flushPromises();
  expect(w.get<HTMLSelectElement>('[data-test=strategy]').element.value).toBe('ma_cross');
  w.unmount();
});

it('助手反问或出错时，没有规则可保存，输入的内容还在', async () => {
  let n = 0;
  const { w, say } = await setup(() => (n++ ? json({ detail: '模型调用失败：401' }, 502) : json({ reply: '什么时候卖？', spec: null, lines: null })));
  await say('买苹果');
  expect(w.get('.thread').text()).toContain('什么时候卖？');
  await say('跌了就卖');
  expect(w.get('dialog [role=alert]').text()).toContain('401');
  expect(w.get<HTMLTextAreaElement>('dialog textarea').element.value).toBe('跌了就卖');
  expect(w.find('[data-test=rules]').exists()).toBe(false);
  w.unmount();
});

it('自己设置：不调用模型，百分比换成小数，检查通过才能保存', async () => {
  const { w, sent } = await setup(() => json({}, 500));
  await w.get('[data-test=by-hand]').trigger('click');
  const buy = w.get('[data-test=buy]');
  await buy.findAll('select')[1]!.setValue('drawdown');
  await buy.get('input[aria-label=数值]').setValue(12);
  expect(w.find('.keep').exists()).toBe(false);
  await new Promise((r) => setTimeout(r, 350));
  await flushPromises();
  const body = sent.filter((s) => s.url.endsWith('/strategies/check')).pop()!.body;
  expect(body.buy.conditions[0]).toEqual({ left: { indicator: 'drawdown', of: 'stock', days: 20 }, op: 'crosses_above', right: 0.12 });
  expect(sent.some((s) => s.url.endsWith('/draft'))).toBe(false);
  await w.get('.keep input').setValue('抄底');
  await w.get('.keep').trigger('submit');
  await flushPromises();
  expect(sent.find((s) => s.url.endsWith('/strategies'))!.body).toMatchObject({ name: '抄底', position: 1 });
  expect(w.get<HTMLSelectElement>('[data-test=strategy]').element.value).toBe('own_1');
  w.unmount();
});
