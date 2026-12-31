/** 我关注的主题和收藏的内容；股票在 holdings.ts。 */
import { ref } from 'vue';
import { friendlyError } from './errors';
import { call } from './studio';

export type StarKind = 'news' | 'indicator' | 'release' | 'alert';
export interface StarItem { kind: StarKind; key: string; title: string; source?: string; url?: string; at?: string }
export interface Saved extends StarItem { added_at: string }
interface Mine { topics: string[]; stars: Saved[]; preferences?: Preferences }
/** 首页和推送里可以单独选的新闻种类 */
export const NEWS_KINDS: [string, string][] = [
  ['starred', '我收藏的'], ['holding', '我的股票'], ['wanted', '我关注的主题'],
  ['利率', '利率'], ['通胀', '通胀'], ['就业', '就业'], ['流动性', '流动性'], ['贸易', '贸易'], ['marked', '市场要闻'],
];
export interface Preferences {
  home_news: string[];
  home_alerts: boolean;
  home_release: boolean;
  home_indicators: string[];
  push_news: string[];
  /** 风险指挥中心不检查的股票 */
  risk_skip: string[];
  demo_data: boolean;
  save_runs?: boolean;
}

/** 「我的」当前打开的页签 */
export const mineTab = ref<'stocks' | 'topics' | 'stars'>('stocks');
export const topics = ref<string[]>([]);
export const stars = ref<Saved[]>([]);
export const prefs = ref<Preferences>();
export const mineError = ref('');

async function put(job: Promise<Mine>): Promise<boolean> {
  try {
    const got = await job;
    topics.value = got.topics ?? [];
    stars.value = got.stars ?? [];
    if (got.preferences) prefs.value = got.preferences;
    mineError.value = '';
    return true;
  } catch (e) {
    mineError.value = friendlyError(e);
    return false;
  }
}
export const loadMine = () => put(call<Mine>('/mine'));
export const follow = (word: string) => put(call<Mine>(`/mine/topics?${new URLSearchParams({ word })}`, 'PUT'));
export const unfollow = (word: string) => put(call<Mine>(`/mine/topics?${new URLSearchParams({ word })}`, 'DELETE'));

/** 风险指挥中心要不要检查这一只股票 */
export const setRiskCheck = (symbol: string, on: boolean) => put(call<Mine>(`/mine/risk-check?${new URLSearchParams({ symbol, on: String(on) })}`, 'PUT'));
export const prefer = (change: Partial<Preferences>) => put(call<Mine>('/mine/preferences', 'PUT', change));

export const starred = (kind: StarKind, key: string) => stars.value.some((s) => s.kind === kind && s.key === key);
export function toggleStar(item: StarItem) {
  return starred(item.kind, item.key)
    ? put(call<Mine>(`/mine/stars?${new URLSearchParams({ kind: item.kind, key: item.key })}`, 'DELETE'))
    : put(call<Mine>('/mine/stars', 'PUT', item));
}
