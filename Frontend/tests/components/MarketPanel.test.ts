import { flushPromises, mount, type VueWrapper } from '@vue/test-utils';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const row = (symbol: string, change: number | null = 1, market = 'zh') => ({
  market, symbol, name: `名${symbol}`, nameEn: '', price: change === null ? null : 10, change, changePercent: change, volume: 1,
});
const page = (stocks: unknown[], extra = {}) => ({
  success: true, source: 'sina', total: 120, hasMore: true, stale: false, asOf: 1_700_000_000, stocks, ...extra,
});
const reply = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

let answer: (url: URL) => unknown;
let urls: URL[];
let w: VueWrapper;

/** A new module each time: the list cache lives at module level. */
async function open() {
  vi.resetModules();
  const { default: MarketPanel } = await import('../../src/components/MarketPanel.vue');
  w = mount(MarketPanel);
  await flushPromises();
}
async function type(text: string) {
  await w.get('input').setValue(text);
  await vi.advanceTimersByTimeAsync(300);
  await flushPromises();
}
const names = () => w.findAll('.who').map((c) => c.text());
const button = (label: string) => w.findAll('button').find((b) => b.text() === label)!;

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
  urls = [];
  answer = () => page([row('A')]);
  vi.stubGlobal('fetch', vi.fn(async (u: string) => {
    const url = new URL(u);
    urls.push(url);
    const out = await answer(url);
    return out instanceof Response ? out : reply(out);
  }));
});
afterEach(() => {
  w?.unmount();
  vi.useRealTimers();
});

describe('列表', () => {
  it('涨跌幅是带底色的方框，涨跌额不上色，平盘和没有价格的只有边框', async () => {
    answer = () => page([row('A', 1.5), row('B', -2), row('C', 0), row('D', null)]);
    await open();
    const chips = w.findAll('.move');
    expect(chips.map((c) => c.text())).toEqual(['+1.50%', '−2.00%', '0.00%', '无']);
    expect(chips.map((c) => ['up', 'down'].filter((k) => c.classes(k)))).toEqual([['up'], ['down'], [], []]);
    expect(w.findAll('.up, .down')).toHaveLength(2);
  });

  it('再看一些：接在后面，重复的不再出现，到底后按钮消失', async () => {
    answer = (u) => (u.searchParams.get('page') === '1' ? page([row('A'), row('B')]) : page([row('B'), row('C')], { hasMore: false }));
    await open();
    expect(w.text()).toContain('已显示 2 只，共 120 只，按成交额从高到低');
    await button('再看一些').trigger('click');
    await flushPromises();
    expect(names()).toEqual(['名AA', '名BB', '名CC']);
    expect(button('再看一些')).toBeUndefined();
  });

  it('下一页失败时保留已有的行，并可以重试', async () => {
    answer = (u) => (u.searchParams.get('page') === '1' ? page([row('A')]) : { success: false, error: '行情来源暂时连不上，请稍后重试' });
    await open();
    await button('再看一些').trigger('click');
    await flushPromises();
    expect(names()).toEqual(['名AA']);
    expect(w.get('[role=alert]').text()).toContain('行情来源暂时连不上');
    answer = () => page([row('B')]);
    await button('重试').trigger('click');
    await flushPromises();
    expect(names()).toEqual(['名AA', '名BB']);
    expect(w.find('[role=alert]').exists()).toBe(false);
  });

  it('换了市场，前一个市场迟到的结果不会盖上来', async () => {
    let late!: (v: unknown) => void;
    answer = (u) => (u.searchParams.get('market') === 'zh' ? new Promise((r) => (late = r)) : page([row('AAPL', 1, 'us')]));
    await open();
    await button('美股').trigger('click');
    await flushPromises();
    late(page([row('A')]));
    await flushPromises();
    expect(names()).toEqual(['名AAPLAAPL']);
    expect(w.text()).toContain('按市值从高到低');
  });

  it('旧数据和取不到数据都说清楚', async () => {
    answer = () => page([row('A')], { stale: true });
    await open();
    expect(w.get('[role=alert]').text()).toContain('行情来源暂时连不上，下面是');
    answer = () => ({ success: false, error: '行情来源暂时连不上，请稍后重试' });
    await button('美股').trigger('click');
    await flushPromises();
    expect(w.get('[role=alert]').text()).toBe('行情来源暂时连不上，请稍后重试');
    expect(names()).toEqual([]);
  });
});

describe('搜索', () => {
  const search = (fn: (q: string) => unknown) => {
    answer = (u) => (u.pathname.endsWith('/search') ? fn(u.searchParams.get('q')!) : page([row('A')]));
  };

  it('停下来才查一次，结果标出市场，换市场时清空', async () => {
    search(() => ({ success: true, stocks: [row('NVDA', 1, 'us'), row('0700.HK', 1, 'hk')] }));
    await open();
    await w.get('input').setValue('英');
    await w.get('input').setValue('英伟达');
    expect(w.text()).toContain('正在搜索');
    await type('英伟达 ');
    expect(urls.filter((u) => u.pathname.endsWith('/search')).map((u) => u.searchParams.get('q'))).toEqual(['英伟达']);
    expect(names()).toEqual(['名NVDANVDA 美股', '名0700.HK0700.HK 港股']);
    await button('A 股').trigger('click');
    expect(w.get('input').element.value).toBe('');
    expect(names()).toEqual(['名AA']);
  });

  it('迟到的旧结果被丢掉', async () => {
    let late!: (v: unknown) => void;
    search((q) => (q === 'a' ? new Promise((r) => (late = r)) : { success: true, stocks: [row('NEW')] }));
    await open();
    await type('a');
    await type('ab');
    late({ success: true, stocks: [row('OLD')] });
    await flushPromises();
    expect(names()).toEqual(['名NEWNEW A 股']);
  });

  it('没有这只股票、查询失败、没有价格是三种不同的话', async () => {
    search(() => ({ success: true, stocks: [] }));
    await open();
    await type('x');
    expect(w.text()).toContain('都没有找到“x”');

    search(() => ({ success: true, stocks: [], lookupFailed: true }));
    await type('xy');
    expect(w.text()).toContain('不代表这只股票不存在');
    expect(w.text()).not.toContain('都没有找到');

    search(() => reply({ detail: '坏了' }, 500));
    await type('xyz');
    expect(w.get('[role=alert]').text()).toContain('坏了');
    expect(w.text()).not.toContain('没有找到');

    search(() => ({ success: true, stocks: [row('NVDA', null, 'us')], quotesFailed: true }));
    await button('重试').trigger('click');
    await flushPromises();
    expect(w.text()).toContain('价格暂时取不到');
    expect(names()).toHaveLength(1);
  });
});
