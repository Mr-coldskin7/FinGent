/** Price series clean-up shared by the backtest charts. */
import type { BacktestTrade, DailyUpdate } from '../types/backtest';

export interface Bar { time: string; open: number; high: number; low: number; close: number; volume: number }

const good = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v > 0;

/** One valid bar per day in ascending order: the chart library throws or draws garbage otherwise. */
export function toBars(days: DailyUpdate[]): Bar[] {
  const byDay = new Map<string, Bar>();
  for (const d of days) {
    const close = d.close_price;
    if (!good(close)) continue;
    const open = good(d.open_price) ? d.open_price : close;
    const high = Math.max(good(d.high_price) ? d.high_price : 0, open, close);
    const low = Math.min(good(d.low_price) ? d.low_price : Infinity, open, close);
    const time = d.date.slice(0, 10);
    byDay.set(time, { time, open, high, low, close, volume: good(d.volume) ? d.volume : 0 });
  }
  return [...byDay.values()].sort((a, b) => (a.time < b.time ? -1 : 1));
}

/** Trades that fall on a drawn day, in ascending order. */
export function tradesOn(bars: Bar[], trades: BacktestTrade[]): BacktestTrade[] {
  const days = new Set(bars.map((b) => b.time));
  return trades.filter((t) => days.has(t.date.slice(0, 10))).sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0));
}

/** Pick at most `max` evenly spaced indices, always keeping the first and the last. */
export function sample(length: number, max: number): number[] {
  if (length <= max) return Array.from({ length }, (_, i) => i);
  return Array.from({ length: max }, (_, i) => Math.round((i * (length - 1)) / (max - 1)));
}
