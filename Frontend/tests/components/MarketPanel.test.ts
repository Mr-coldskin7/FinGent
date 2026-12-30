import { flushPromises, mount } from '@vue/test-utils';
import { expect, it, vi } from 'vitest';
import MarketPanel from '../../src/components/MarketPanel.vue';

it('涨跌幅是带底色的方框，涨跌额不上色，平盘只有边框', async () => {
  const row = (symbol: string, change: number) => ({ symbol, name: symbol, price: 10, change, changePercent: change, volume: 1 });
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ success: true, stocks: [row('A', 1.5), row('B', -2), row('C', 0)] }))));
  const w = mount(MarketPanel);
  await flushPromises();

  const chips = w.findAll('.move');
  expect(chips.map((c) => c.text())).toEqual(['+1.50%', '−2.00%', '0.00%']);
  expect(chips.map((c) => ['up', 'down'].filter((k) => c.classes(k)))).toEqual([['up'], ['down'], []]);
  expect(w.findAll('.up, .down')).toHaveLength(2);
  vi.unstubAllGlobals();
});
