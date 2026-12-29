import { expect, it } from 'vitest';
import type { BacktestTrade, DailyUpdate } from '../../src/types/backtest';
import { sample, toBars, tradesOn } from '../../src/utils/series';

const day = (date: string, close: number, over: Partial<DailyUpdate> = {}): DailyUpdate =>
  ({ date, close_price: close, portfolio_value: 1, cash: 0, position_size: 0, avg_cost: 0, day_number: 1, ...over });

it('K 线数据按日期去重、升序，坏价格不进图，高低价始终包住开收盘', () => {
  const bars = toBars([
    day('2024-01-03', 12, { open_price: 11, high_price: 11.5, low_price: 11.8 }),
    day('2024-01-02', 10), day('2024-01-02', 10.5), day('2024-01-04', NaN), day('2024-01-05', 0),
  ]);
  expect(bars.map((b) => [b.time, b.close])).toEqual([['2024-01-02', 10.5], ['2024-01-03', 12]]);
  expect(bars[1]).toMatchObject({ high: 12, low: 11 });
});

it('成交标记只留图上有的日子，并按日期排序', () => {
  const t = (date: string) => ({ date, side: 'buy' }) as BacktestTrade;
  expect(tradesOn(toBars([day('2024-01-02', 1), day('2024-01-03', 1)]), [t('2024-01-03'), t('2024-01-02'), t('2023-01-01')]).map((x) => x.date))
    .toEqual(['2024-01-02', '2024-01-03']);
});

it('抽样保留首尾', () => {
  expect(sample(3, 10)).toEqual([0, 1, 2]);
  expect(sample(1000, 5)).toEqual([0, 250, 500, 749, 999]);
});
