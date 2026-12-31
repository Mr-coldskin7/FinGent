/** Saved runs: every step a question or a consultation went through. */
import { ref } from 'vue';
import { tx } from './i18n';
import { call } from './studio';

export interface RunSeat { name: string; start_ms: number; end_ms?: number; vote?: string; confidence?: number; failed?: boolean }
export interface RunSummary {
  id: string; title: string; created_at: string;
  source: 'chat' | 'risk'; status: 'done' | 'error' | 'stopped';
  ms: number; result: string; agents: RunSeat[]; tools: number; steps: number;
  thread_id?: string; alert_id?: string;
}
export interface RunStep {
  t_ms: number; ms?: number; agent: string; title: string; text?: string; input?: string; vote?: string; failed?: boolean;
  kind: string;
}
export type Run = Omit<RunSummary, 'steps'> & { steps: RunStep[] };

const who = (userId: string) => (userId ? `?${new URLSearchParams({ user_id: userId })}` : '');
export const listRuns = async (userId: string) => (await call<{ runs: RunSummary[] }>(`/runs${who(userId)}`)).runs ?? [];
export const getRun = (id: string, userId: string) => call<Run>(`/runs/${encodeURIComponent(id)}${who(userId)}`);
export const removeRun = (id: string, userId: string) => call(`/runs/${encodeURIComponent(id)}${who(userId)}`, 'DELETE');
export const removeAllRuns = (userId: string) => call(`/runs${who(userId)}`, 'DELETE');

/** Set by an answer in the chat to open its run */
export const openedRun = ref('');

export const STATUS: Record<RunSummary['status'], string> = { done: '已完成', error: '出错', stopped: '中途停止' };
export function duration(ms: number): string {
  if (ms < 1000) return tx('{0} 毫秒', ms);
  const s = ms / 1000;
  return s < 60 ? tx('{0} 秒', s.toFixed(s < 10 ? 1 : 0)) : tx('{0} 分 {1} 秒', Math.floor(s / 60), Math.round(s % 60));
}
/** 83000 -> '1:23' */
export const clock = (ms: number): string => `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}`;
