/** 接入的来源（订阅、内部系统）和它们送来的消息。 */
import { computed, ref } from 'vue';
import { tx } from './i18n';
import { API_BASE } from './api';
import { call } from './studio';

export type Mode = 'keywords' | 'risk' | 'all';
export interface Source {
  id: string; kind: 'feed' | 'inbox'; name: string; url: string; mode: Mode; keywords: string[]; symbols: string[];
  push: boolean; remind: boolean; paused: boolean; last_checked_at: string | null; last_ok_at: string | null; last_error: string | null;
}
export interface Message {
  title: string; summary: string; url: string; published_at: string; matched: boolean; words: string[];
  source: string; source_id: string; remind: boolean; alert_id: string | null; event: { event_id: string };
}
export interface Suggested { name_zh: string; name_en: string; url: string }

export const MODES: [Mode, string][] = [['keywords', '命中我的关键词'], ['risk', '命中内置风险词'], ['all', '所有新内容']];
export const sources = ref<Source[]>([]);
export const suggested = ref<Suggested[]>([]);
export const messages = ref<Message[]>([]);

const KEY = 'fingent.inboxSeen';
function stored(): string[] | null {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? 'null') as string[] | null;
  } catch {
    return null;
  }
}
/** null = 这个浏览器第一次打开，已有的消息不当成新的 */
const before = stored();
let first = before === null;
const seen = ref(new Set(before ?? []));
export const isNew = (m: Message) => !seen.value.has(m.event.event_id);
/** 要提醒的：命中条件、来源开了提醒、还没看过 */
export const due = computed(() => messages.value.filter((m) => m.remind && m.alert_id && isNew(m)));
export function markSeen() {
  const ids = messages.value.map((m) => m.event.event_id);
  seen.value = new Set(ids);
  try {
    localStorage.setItem(KEY, JSON.stringify(ids));
  } catch {
    // 存不住时，下次打开会再显示为新消息
  }
}

export async function loadMessages() {
  messages.value = (await call<{ items: Message[] }>('/rss/received')).items;
  if (first) markSeen();
  first = false;
}
export async function loadSources() {
  const body = await call<{ sources: Source[]; suggested: Suggested[] }>('/rss/sources');
  sources.value = body.sources;
  suggested.value = body.suggested;
}
export const inboxAddress = (key: string) => `${API_BASE || location.origin}/api/v1/inbox/${key}`;
export const sourceRule = (s: Source) =>
  s.mode === 'keywords' ? tx('关键词：{0}', s.keywords.join(tx('、'))) : tx(MODES.find(([m]) => m === s.mode)![1]);
export const sourceStatus = (s: Source) =>
  s.paused ? tx('已暂停') : s.last_error ? tx('读取失败') : s.kind === 'inbox' ? tx('等待消息') : tx('追踪中');
