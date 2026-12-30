/** 我的持仓、关注的股票，以及它们的消息。 */
import { ref } from 'vue';
import { call } from './studio';

export type Currency = 'USD' | 'HKD' | 'CNY';
export interface Stock { symbol: string; name: string; price: number; currency: Currency }
export interface Mine {
  symbol: string;
  name: string;
  /** null = 只关注 */
  shares: number | null;
  price: number | null;
  change_pct: number | null;
  currency: Currency;
  /** 用股票本身的货币 */
  value: number | null;
  /** 占全部持仓市值的比例 */
  weight: number | null;
  agent_sees: boolean;
}
export interface NewsItem {
  id: string;
  kind: 'news' | 'filing';
  symbols: string[];
  title: string;
  url: string;
  published_at: string;
  risk: boolean;
  event: Record<string, unknown>;
}

/** 增删改一次加一；风险指挥中心据此知道要重新扫描 */
export const holdingsVersion = ref(0);

export const listHoldings = async () => (await call<{ holdings: Mine[] }>('/holdings')).holdings;
export const lookUp = (query: string) => call<Stock>(`/holdings/lookup?query=${encodeURIComponent(query)}`);
export async function saveHolding(body: { query: string; shares?: number; amount?: number; agent_sees: boolean }): Promise<void> {
  await call('/holdings', 'PUT', body);
  holdingsVersion.value++;
}
export async function removeHolding(symbol: string): Promise<void> {
  await call(`/holdings/${encodeURIComponent(symbol)}`, 'DELETE');
  holdingsVersion.value++;
}
export const listNews = (refresh = false) =>
  call<{ items: NewsItem[]; failed: string[] }>(`/holdings/news${refresh ? '?refresh=true' : ''}`);

/** '1,200.5' -> 1200.5；空或不是正数时返回 undefined */
export function readNumber(text: string): number | undefined {
  const n = Number(text.replace(/[,，\s]/g, '') || NaN);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}
const SIGN: Record<Currency, string> = { USD: 'US$', HKD: 'HK$', CNY: '¥' };
export const money = (n: number, currency: Currency) =>
  `${SIGN[currency]}${n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
