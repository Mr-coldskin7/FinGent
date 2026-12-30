/** Real prices for the demo, read by the browser straight from Tencent. All numbers are computed here, not by a model. */
const QUOTE = 'https://qt.gtimg.cn/q=';
const DAILY = 'https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=';

export interface Stock {
  code: string;
  name: string;
  nameEn: string;
  price: number;
  changePct: number;
  currency: string;
  pe: number | null;
  /** in 100 million */
  marketCap: number | null;
  asOf: string;
  closes: number[];
  metrics: Metrics;
}
export interface Metrics {
  change20: number | null;
  change60: number | null;
  change250: number | null;
  sma20: number | null;
  sma60: number | null;
  sma200: number | null;
  rsi14: number | null;
  /** annualised, last 250 days */
  volatility: number;
  /** last 250 days, positive */
  maxDrawdown: number;
  /** one-day loss exceeded on 5% of the last 250 days, positive */
  var95: number;
  volumeRatio20: number | null;
}

/** What people type -> Tencent's code: NVDA, 700, 0700.HK, 600519, 600519.SS. */
export function toCode(text: string): string | null {
  const s = text.trim().toUpperCase();
  let m = /^(?:SH|SZ|BJ)?(\d{6})(?:\.(?:SS|SH|SZ|BJ))?$/.exec(s);
  if (m) return (m[1]![0] === '6' ? 'sh' : /^[489]/.test(m[1]!) ? 'bj' : 'sz') + m[1];
  m = /^(?:HK)?(\d{1,5})(?:\.HK)?$/.exec(s);
  if (m) return `hk${m[1]!.padStart(5, '0')}`;
  return /^[A-Z]{1,6}(?:[.-][A-Z])?$/.test(s) ? `us${s.replace('-', '.')}` : null;
}

const mean = (x: number[]) => x.reduce((a, b) => a + b, 0) / x.length;
const last = (x: number[], n: number) => x.slice(-n);

export function measure(closes: number[], volumes: number[]): Metrics {
  const now = closes[closes.length - 1]!;
  const change = (n: number) => (closes.length > n ? now / closes[closes.length - 1 - n]! - 1 : null);
  const sma = (n: number) => (closes.length >= n ? mean(last(closes, n)) : null);
  const year = last(closes, 251);
  const daily = year.slice(1).map((c, i) => c / year[i]! - 1);
  const avg = mean(daily);
  let top = 0;
  let maxDrawdown = 0;
  for (const c of year) {
    top = Math.max(top, c);
    maxDrawdown = Math.max(maxDrawdown, 1 - c / top);
  }
  let rsi14: number | null = null;
  if (closes.length > 15) {
    const d = closes.slice(1).map((c, i) => c - closes[i]!);
    let up = mean(d.slice(0, 14).map((v) => Math.max(v, 0)));
    let down = mean(d.slice(0, 14).map((v) => Math.max(-v, 0)));
    for (const v of d.slice(14)) {
      up = (up * 13 + Math.max(v, 0)) / 14;
      down = (down * 13 + Math.max(-v, 0)) / 14;
    }
    rsi14 = up + down ? (100 * up) / (up + down) : 50;
  }
  const usual = volumes.length > 20 ? mean(volumes.slice(-21, -1)) : 0;
  return {
    change20: change(20), change60: change(60), change250: change(250),
    sma20: sma(20), sma60: sma(60), sma200: sma(200), rsi14,
    volatility: Math.sqrt((daily.reduce((s, v) => s + (v - avg) ** 2, 0) / (daily.length - 1)) * 252),
    maxDrawdown,
    var95: Math.max(0, -[...daily].sort((a, b) => a - b)[Math.floor(daily.length * 0.05)]!),
    volumeRatio20: usual ? volumes[volumes.length - 1]! / usual : null,
  };
}

export type StockProblem = 'code' | 'missing' | 'source';
export class StockError extends Error {
  why: StockProblem;
  constructor(why: StockProblem) {
    super(why);
    this.why = why;
  }
}

export async function loadStock(text: string, signal?: AbortSignal): Promise<Stock> {
  const code = toCode(text);
  if (!code) throw new StockError('code');
  try {
    const quote = new TextDecoder('gbk').decode(await (await fetch(QUOTE + code, { signal, referrerPolicy: 'no-referrer' })).arrayBuffer());
    const f = (/="([^"]*)"/.exec(quote)?.[1] ?? '').split('~');
    if (f.length < 47 || !(+f[3]! > 0)) throw new StockError('missing');
    const us = code.startsWith('us');
    const id = us ? `us${f[2]}` : code; // daily prices of US stocks need the exchange, as in NVDA.OQ
    const body = await (await fetch(`${DAILY}${id},day,,,320,qfq`, { signal, referrerPolicy: 'no-referrer' })).json();
    const rows: string[][] = body?.data?.[id]?.qfqday ?? body?.data?.[id]?.day ?? [];
    if (rows.length < 30) throw new StockError('missing');
    const closes = rows.map((r) => +r[2]!);
    return {
      code: code.slice(2), name: f[1]!, nameEn: code.startsWith('s') || code.startsWith('b') ? '' : f[46]!,
      price: +f[3]!, changePct: +f[32]! / 100, currency: us ? 'USD' : code.startsWith('hk') ? 'HKD' : 'CNY',
      pe: +f[39]! || null, marketCap: +f[45]! || null, asOf: rows[rows.length - 1]![0]!,
      closes, metrics: measure(closes, rows.map((r) => +r[5]!)),
    };
  } catch (e) {
    if (e instanceof StockError || signal?.aborted) throw e;
    throw new StockError('source');
  }
}

/** The facts every analyst gets. */
export function facts(s: Stock): string {
  const pct = (v: number | null) => (v === null ? 'not available' : `${(v * 100).toFixed(1)}%`);
  const num = (v: number | null) => (v === null ? 'not available' : v.toFixed(2));
  const m = s.metrics;
  const versus = (v: number | null) => (v === null ? 'not available' : `${v.toFixed(2)} (price is ${Math.abs((s.price / v - 1) * 100).toFixed(1)}% ${s.price >= v ? 'above' : 'below'} it)`);
  return [
    `Stock: ${s.name} ${s.nameEn} (${s.code}), prices in ${s.currency}, last daily bar ${s.asOf} (volume of an unfinished day is incomplete)`,
    `Price ${s.price}, today ${pct(s.changePct)}`,
    `Change: 20 days ${pct(m.change20)}, 60 days ${pct(m.change60)}, 250 days ${pct(m.change250)}`,
    `Average close: 20 days ${versus(m.sma20)}, 60 days ${versus(m.sma60)}, 200 days ${versus(m.sma200)}`,
    `RSI(14) ${num(m.rsi14)} (30 or less is oversold, 70 or more overbought); volume relative to its 20-day average ${num(m.volumeRatio20)}`,
    `Last 250 days: annualised volatility ${pct(m.volatility)}, largest fall from a high ${pct(m.maxDrawdown)}, one-day 95% value at risk ${pct(m.var95)}`,
    `Price/earnings ${num(s.pe)}; market value ${s.marketCap === null ? 'not available' : `${s.marketCap.toFixed(0)} x 100 million ${s.currency}`}`,
    `Last 30 closes: ${s.closes.slice(-30).join(', ')}`,
  ].join('\n');
}
