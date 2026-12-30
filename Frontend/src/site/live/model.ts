/**
 * Calls the visitor's own model provider straight from the browser.
 * The key is an argument and nothing here keeps, logs or sends it anywhere else. site.html also
 * has a content security policy that only allows connections to the hosts below and to the price source.
 */
import { toMessages, type Ask } from './consult';

export interface Provider {
  id: string;
  name: string;
  base: string;
  model: string;
  keys: string;
  /** our own small service with a daily allowance (site-worker/): takes no key */
  free?: boolean;
}
/** Set VITE_FREE_API to the address of site-worker/ when building; without it the free option is not shown. */
const FREE_API: string = import.meta.env.VITE_FREE_API ?? '';
export const freeProvider = (base: string): Provider[] => (base ? [{ id: 'free', name: '', base: base.replace(/\/$/, ''), model: '', keys: '', free: true }] : []);
export const OWN_KEY: Provider[] = [
  { id: 'deepseek', name: 'DeepSeek', base: 'https://api.deepseek.com', model: 'deepseek-v4-flash', keys: 'https://platform.deepseek.com/api_keys' },
  { id: 'qwen', name: '通义千问 Qwen', base: 'https://dashscope.aliyuncs.com/compatible-mode/v1', model: 'qwen-plus', keys: 'https://bailian.console.aliyun.com/' },
  { id: 'kimi', name: 'Kimi', base: 'https://api.moonshot.cn/v1', model: 'kimi-k3', keys: 'https://platform.moonshot.cn/console/api-keys' },
  { id: 'siliconflow', name: '硅基流动 SiliconFlow', base: 'https://api.siliconflow.cn/v1', model: '', keys: 'https://cloud.siliconflow.cn/account/ak' },
  { id: 'openrouter', name: 'OpenRouter', base: 'https://openrouter.ai/api/v1', model: '', keys: 'https://openrouter.ai/keys' },
];
export const PROVIDERS: Provider[] = [...freeProvider(FREE_API), ...OWN_KEY];

export type ModelProblem = 'key' | 'quota' | 'mine' | 'today' | 'model' | 'network' | 'empty' | 'other';
export class ModelError extends Error {
  why: ModelProblem;
  constructor(why: ModelProblem, detail = '') {
    super(detail);
    this.why = why;
  }
}

async function request(p: Provider, key: string, path: string, init: RequestInit): Promise<Response> {
  let r: Response;
  try {
    r = await fetch(p.base + path, {
      ...init,
      headers: p.free ? init.headers : { ...init.headers, Authorization: `Bearer ${key}` },
      referrerPolicy: 'no-referrer',
      credentials: 'omit',
      cache: 'no-store',
    });
  } catch (e) {
    if (init.signal?.aborted) throw e;
    throw new ModelError('network');
  }
  if (r.ok) return r;
  let detail = '';
  if (p.free) {
    const { error } = await r.json().catch(() => ({}));
    throw new ModelError(error === 'mine' || error === 'today' ? error : r.status === 429 ? 'quota' : 'other');
  }
  try {
    const body = await r.json();
    detail = String(body?.error?.message ?? body?.message ?? '').split(key).join('***').slice(0, 200);
  } catch {
    // not JSON: the status says enough
  }
  const why = r.status === 401 || r.status === 403 ? 'key' : r.status === 402 || r.status === 429 ? 'quota' : r.status === 400 || r.status === 404 ? 'model' : 'other';
  throw new ModelError(why, detail || `HTTP ${r.status}`);
}

const NOT_CHAT = /embed|rerank|image|audio|speech|tts|asr|ocr|video|wan\d|flux|bge|whisper|realtime|livetranslate/i;

/** Names of the models this key can use; free ones first. */
export async function listModels(p: Provider, key: string, signal?: AbortSignal): Promise<string[]> {
  const body = await (await request(p, key, '/models', { signal })).json();
  const ids: string[] = (body?.data ?? []).map((m: { id: string }) => m.id).filter((id: string) => id && !NOT_CHAT.test(id));
  const free = (id: string) => (id.endsWith(':free') ? 0 : 1);
  return ids.sort((a, b) => free(a) - free(b) || a.localeCompare(b));
}

export interface Message {
  role: 'system' | 'user';
  content: string;
}

/** Streams one answer; onText gets the whole text so far. */
export async function chat(p: Provider, key: string, model: string, ask: Ask, onText: (text: string) => void, signal?: AbortSignal): Promise<string> {
  const r = await request(p, key, p.free ? '/ask' : '/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(p.free ? ask : { model, messages: toMessages(ask), stream: true }),
    signal,
  });
  const reader = r.body!.getReader();
  const decoder = new TextDecoder();
  let rest = '';
  let text = '';
  const take = (line: string) => {
    if (!line.startsWith('data:')) return;
    const data = line.slice(5).trim();
    if (!data || data === '[DONE]') return;
    let part;
    try {
      part = JSON.parse(data);
    } catch {
      return;
    }
    if (part.error) throw new ModelError('other', String(part.error.message ?? '').split(key).join('***').slice(0, 200));
    const more = part.choices?.[0]?.delta?.content ?? part.response; // the second is Workers AI's own form
    if (more) onText((text += more));
  };
  for (;;) {
    let chunk;
    try {
      chunk = await reader.read();
    } catch (e) {
      if (signal?.aborted) throw e;
      throw new ModelError('network');
    }
    rest += chunk.done ? '\n' : decoder.decode(chunk.value, { stream: true });
    const lines = rest.split(/\r?\n/);
    rest = lines.pop()!;
    lines.forEach(take);
    if (chunk.done) break;
  }
  if (!text.trim()) throw new ModelError('empty');
  return text;
}
