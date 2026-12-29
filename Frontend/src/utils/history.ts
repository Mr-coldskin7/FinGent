/** 存在后端数据库里的历史对话和回测。 */
import { call } from './studio';

export interface Saved { id: string; title: string; created_at: string; updated_at: string }
type Kind = 'chat' | 'backtest';

const owner = (userId: string) => (userId ? `?user_id=${encodeURIComponent(userId)}` : '');

export const listSaved = async (kind: Kind, userId = ''): Promise<Saved[]> =>
  (await call<{ records: Saved[] }>(`/history/${kind}${owner(userId)}`)).records ?? [];
export const getSaved = <T>(kind: Kind, id: string, userId = '') =>
  call<Saved & { items: T[] }>(`/history/${kind}/${encodeURIComponent(id)}${owner(userId)}`);
export const removeSaved = (kind: Kind, id: string, userId = '') =>
  call(`/history/${kind}/${encodeURIComponent(id)}${owner(userId)}`, 'DELETE');

/** '2026-12-30T01:02:03.000+00:00' -> 本地时间 '12-30 09:02' */
export function localTime(iso: string): string {
  const d = new Date(iso);
  const two = (n: number) => String(n).padStart(2, '0');
  return `${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}`;
}
