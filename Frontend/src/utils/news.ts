/** 财经新闻：列表、推送设置，以及「市场动态」当前打开的页签。 */
import { ref } from 'vue';
import { tx } from './i18n';
import { call } from './studio';

export type Why = 'holding' | 'wanted' | 'macro' | 'marked' | '';
export interface News {
  id: string;
  source: string;
  title: string;
  summary: string;
  url: string;
  published_at: string;
  symbols: string[];
  /** 与宏观指标的类别同名 */
  topics: string[];
  /** 命中了哪些关注的主题 */
  follows: string[];
  starred: boolean;
  risk: boolean;
  /** 为什么算重要；空 = 普通新闻 */
  why: Why;
}
export interface NewsPage { items: News[]; total: number; updating: boolean; updated_at: string; failed: string[] }
export interface PushState {
  mode: 'off' | 'instant' | 'daily';
  hour: number;
  channels: string[];
  log: { slot: string; at: string; status: 'sending' | 'sent' | 'failed' | 'dry_run'; error: string | null; items: { title: string }[] }[];
}
export interface Release { macro_id: string; title: string; release_time_bj: string; countdown_label: string }

export type MarketTab = 'news' | 'quotes' | 'macro';
/** 别的页面可以指定打开哪个页签、哪个主题 */
export const marketTab = ref<MarketTab>('news');
export const newsTopic = ref('');

export const listNews = (query: Record<string, string | number | boolean> = {}) =>
  call<NewsPage>(`/news?${new URLSearchParams(Object.entries(query).map(([k, v]) => [k, String(v)]))}`);
export const newsEvent = async (id: string) =>
  (await call<{ event: Record<string, unknown> }>(`/news/${encodeURIComponent(id)}/event`)).event;
export interface MacroNumber { id: string; name: string; value: number | null; change: number | null; unit: string; as_of: string | null }
export const macroNumbers = async () => (await call<{ indicators?: MacroNumber[] }>('/macro/overview')).indicators ?? [];
export const upcoming = async () => (await call<{ upcoming_releases?: Release[] }>('/macro/calendar')).upcoming_releases ?? [];

export function whyText(n: News): string {
  if (n.starred && !n.why) return tx('已收藏');
  if (n.follows.length) return tx('你关注的{0}', n.follows.join(tx('、')));
  if (n.why === 'holding') return tx('你的股票 {0}', n.symbols.slice(0, 3).join(tx('、')));
  if (n.why === 'wanted') return tx('你的关键词');
  if (n.why === 'macro') return n.topics.map((t) => tx(t)).join(tx('、'));
  return n.why ? tx('要闻') : '';
}
/** 今天只写时刻，更早的带日期；官方公告常常只有日期 */
export function newsTime(iso: string): string {
  const today = new Date(Date.now() + 8 * 3600_000).toISOString().slice(0, 10);
  const clock = iso.slice(11, 16);
  if (clock === '00:00') return iso.slice(5, 10);
  return iso.slice(0, 10) === today ? clock : `${iso.slice(5, 10)} ${clock}`;
}

/** 立刻拿到已有的，后台还在取的时候隔几秒再问一次。返回停止函数。 */
export function followNews(query: () => Record<string, string | number | boolean>, got: (p: NewsPage) => void, failed: (e: unknown) => void) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  let run = 0;
  async function load(refresh = false) {
    clearTimeout(timer);
    const mine = ++run;
    let wait = 5 * 60_000;
    try {
      const page = await listNews({ ...query(), ...(refresh ? { refresh } : {}) });
      if (mine !== run) return;
      got(page);
      if (page.updating) wait = 4000;
    } catch (e) {
      if (mine !== run) return;
      failed(e);
    }
    timer = setTimeout(load, wait);
  }
  return { load, stop: () => { run++; clearTimeout(timer); } };
}
