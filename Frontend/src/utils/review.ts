/** 批量审查：信息源 → 查证角色 → 复核 → 定级 → 由人决定。类型、筛选和请求都在这里。 */
import { ref } from 'vue';
import { tx } from './i18n';
import { loadSources } from './inbox';
import { decideAlert, streamEvents, type Decision, type Level } from './risk';
import { call } from './studio';

export type Who = 'party' | 'held' | 'watched' | 'other';
export interface Item { alert_id: string; key: string; symbol: string; title: string; kind: string; level: Level; who: Who; date: string; simulated: boolean }
export interface Skill {
  name: string; label: string; description: string; covers: string[]; tools: string[]; body: string;
  enabled: boolean; builtin: boolean; changed: boolean;
}
export interface Opinion {
  reviewer: string; label: string; headline: string; level: Level | ''; summary: string;
  facts: { text: string; sources: string[] }[]; unknown: string[]; error: string;
}
export interface Matter {
  key: string; title: string; symbol: string; kinds: string[]; alert_ids: string[]; who: Who; date: string; rule_level: Level; simulated: boolean;
  done: boolean; level: Level | ''; why: string; relation: string[]; opinions: Opinion[];
  sources: Record<string, { title: string; detail: string; date: string; url: string; alert_id: string }>;
  /** 只有保存过的审查才有：还没处理的预警，以及已有的结论 */
  open?: string[];
  decided?: { status: 'confirmed' | 'ignored'; decision?: string | null; note?: string; reason?: string } | null;
}
export interface Chain { summary: string; links: { matters: string[]; text: string; sure: boolean }[]; first: string; first_why: string; error: string }
export interface Review { review_id: string; started_at: string; finished: boolean; matters: Matter[]; chain: Chain | null }
export type ReviewMessage =
  | { type: 'plan'; review_id: string; matters: Matter[] }
  | { type: 'work'; reviewer: string; matter: string; doing?: string; done?: boolean; error?: string }
  | { type: 'matter'; matter: Matter }
  | { type: 'done'; review: Review }
  | { type: 'error'; error: string };
export interface Scope { off: string[]; who: '' | Who; days: number }

/** 固定的信息源；自己接入的是 feed:<id> */
export const KINDS: Record<string, string> = { payment: '付款指令', transaction: '银行流水', news: '新闻和公告', filing: '财报', market: '行情异动' };
/** 信息源 -> 预警列表里的来源类别 */
export const CATEGORY: Record<string, string> = { payment: 'payment', transaction: 'aml', news: 'news', filing: 'operations', market: 'market' };
export const WHO: [Scope['who'], string][] = [['', '全部'], ['held', '持仓'], ['party', '交易对手'], ['watched', '监测公司']];
export const DAYS: [number, string][] = [[1, '今天'], [3, '3 天内'], [7, '7 天内'], [0, '全部']];
export const SHORT: Record<string, string> = { HIGH: '高', MEDIUM: '中', LOW: '低' };
export const MAX_MATTERS = 12;

export const isFeed = (kind: string): boolean => kind.startsWith('feed:');
/** 0 查信息源，1 复核别人的结论，2 看整条链 */
export const rank = (s: Skill): number => (s.covers.includes('chain') ? 2 : s.covers.includes('check') ? 1 : 0);
/** 和后端 ReviewSkill.reads 一致：接入的信息源默认交给查新闻的角色 */
export const reads = (s: Skill, kind: string): boolean =>
  s.covers.includes(kind) || (isFeed(kind) && s.covers.includes('news') && !s.covers.includes(`-${kind}`));
/** 连上或断开之后的 covers */
export function wire(s: Skill, kind: string, on: boolean): string[] {
  const rest = s.covers.filter((c) => c !== kind && c !== `-${kind}`);
  const plain = { ...s, covers: rest };
  if (on) return reads(plain, kind) ? rest : [...rest, kind];
  return reads(plain, kind) ? [...rest, `-${kind}`] : rest;
}
export function within(date: string, days: number, today = new Date()): boolean {
  if (!days) return true;
  const from = new Date(today.getFullYear(), today.getMonth(), today.getDate() - days + 1);
  const [y, m, d] = date.split('-').map(Number);
  return new Date(y!, m! - 1, d) >= from;
}
export const pick = (items: Item[], s: Scope, today?: Date): Item[] =>
  items.filter((i) => !s.off.includes(i.kind) && (!s.who || i.who === s.who) && within(i.date, s.days, today));
export const matterCount = (items: Item[]): number => new Set(items.map((i) => i.key)).size;

const KEY = 'fingent.reviewScope';
export function savedScope(): Scope {
  const plain: Scope = { off: [], who: '', days: 7 };
  try {
    const s = JSON.parse(localStorage.getItem(KEY) ?? '{}') as Partial<Scope>;
    return {
      off: Array.isArray(s.off) ? s.off.map(String) : plain.off,
      who: WHO.some(([w]) => w === s.who) ? s.who! : plain.who,
      days: DAYS.some(([d]) => d === s.days) ? s.days! : plain.days,
    };
  } catch {
    return plain;
  }
}
export function saveScope(s: Scope): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(s));
  } catch {
    // 存不住时，下次打开用默认范围
  }
}

export const skills = ref<Skill[]>([]);
export const tools = ref<{ name: string; label: string }[]>([]);
export async function loadSkills(): Promise<void> {
  const body = await call<{ skills: Skill[]; tools: { name: string; label: string }[] }>('/risk/review/skills');
  skills.value = body.skills;
  tools.value = body.tools;
}
export async function saveSkill(s: Skill): Promise<void> {
  await call('/risk/review/skills', 'PUT', s);
  await loadSkills();
}
export async function forgetSkill(name: string): Promise<void> {
  await call(`/risk/review/skills/${encodeURIComponent(name)}`, 'DELETE');
  await loadSkills();
}
export const draftSkill = async (want: string): Promise<Skill> => (await call<{ skill: Skill }>('/risk/review/skills/draft', 'POST', { want })).skill;
export const loadItems = async (): Promise<Item[]> => (await call<{ items: Item[] }>('/risk/review/items')).items;
export const latestReview = async (): Promise<Review | null> => (await call<{ review: Review | null }>('/risk/review/latest')).review;
export const runReview = (ids: string[], hear: (m: ReviewMessage) => void, signal: AbortSignal): Promise<void> =>
  streamEvents('/risk/review/run', { alert_ids: ids }, hear, signal);
/** 审查台从哪里取数：默认连后端，官网用一次录好的审查 */
export interface ReviewSource {
  /** 官网的演示：没有对象和时间筛选，也不记住范围 */
  demo: boolean;
  maxBody: number;
  items: () => Promise<Item[]>;
  latest: () => Promise<Review | null>;
  /** 角色和自己接入的信息源 */
  prepare: () => Promise<unknown>;
  run: typeof runReview;
  decide: (alertId: string, d: Decision) => Promise<unknown>;
  save: (s: Skill) => Promise<unknown>;
  forget: (name: string) => Promise<unknown>;
  draft?: (want: string) => Promise<Skill>;
  /** 开始之前要说明的，或不能开始的原因 */
  plan?: (ids: string[]) => { note?: string; problem?: string };
}
export const backend: ReviewSource = {
  demo: false, maxBody: 8000, save: saveSkill, forget: forgetSkill, draft: draftSkill, items: loadItems, latest: latestReview, run: runReview, decide: decideAlert,
  prepare: () => Promise.all([loadSkills(), loadSources()]),
};
export const emptySkill = (): Skill => ({ name: '', label: '', description: '', covers: [], tools: [], body: '', enabled: true, builtin: false, changed: false });
export const kindName = (kind: string, feeds: { id: string; name: string }[]): string =>
  isFeed(kind) ? feeds.find((f) => `feed:${f.id}` === kind)?.name ?? tx('已删除的信息源') : tx(KINDS[kind] ?? kind);
