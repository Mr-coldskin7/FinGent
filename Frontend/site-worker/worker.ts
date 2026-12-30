/**
 * The website's free tries: a Cloudflare Worker in front of Workers AI.
 * There is no API key anywhere. On the free plan the model stops at the daily allowance and nothing
 * is billed. It takes an Ask, never a prompt, and counts tries per visitor so one person cannot use up the day.
 */
import { toMessages, type Ask } from '../src/site/live/consult';

interface Counter {
  fetch(url: string): Promise<Response>;
}
export interface Env {
  AI: { run(model: string, input: object): Promise<ReadableStream> };
  QUOTA: { idFromName(name: string): unknown; get(id: unknown): Counter };
  /** comma separated */
  ORIGINS: string;
  MODEL: string;
  CALLS_PER_VISITOR: string;
  CALLS_PER_DAY: string;
}
const MAX_BODY = 30_000;
const MAX_OWN = 2000; // as FREE_OWN in LiveDemo.vue

async function visitor(ip: string, day: string): Promise<string> {
  // An IPv6 user has a whole /64, so count that. Only a hash that changes daily is kept.
  const who = ip.includes(':') ? ip.split(':').slice(0, 4).join(':') : ip;
  const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(`${day} ${who}`));
  return [...new Uint8Array(hash).slice(0, 12)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const origin = request.headers.get('Origin') ?? '';
    if (!env.ORIGINS.split(',').includes(origin)) return new Response('Not allowed', { status: 403 });
    const headers = { 'Access-Control-Allow-Origin': origin, 'Access-Control-Allow-Headers': 'content-type', 'Access-Control-Max-Age': '86400', Vary: 'Origin' };
    const no = (status: number, error: string) => Response.json({ error }, { status, headers });
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers });
    if (request.method !== 'POST' || new URL(request.url).pathname !== '/ask') return no(404, 'path');

    const body = await request.text();
    if (body.length > MAX_BODY) return no(413, 'size');
    let messages;
    try {
      messages = toMessages(JSON.parse(body) as Ask, MAX_OWN);
    } catch {
      messages = null;
    }
    if (!messages) return no(400, 'body');

    const day = new Date().toISOString().slice(0, 10);
    const who = await visitor(request.headers.get('CF-Connecting-IP') ?? '', day);
    const counter = env.QUOTA.get(env.QUOTA.idFromName('all'));
    const verdict = await (await counter.fetch(`https://quota/?day=${day}&who=${who}&mine=${env.CALLS_PER_VISITOR}&all=${env.CALLS_PER_DAY}`)).text();
    if (verdict !== 'ok') return no(429, verdict);

    try {
      const stream = await env.AI.run(env.MODEL, { messages, stream: true, max_tokens: 2000, chat_template_kwargs: { enable_thinking: false } });
      return new Response(stream, { headers: { ...headers, 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store' } });
    } catch (e) {
      const text = String(e);
      console.log('model failed', text.slice(0, 200)); // never the question
      return /neuron|allocation|quota|3036|4006/i.test(text) ? no(429, 'today') : no(502, 'model');
    }
  },
};

interface Storage {
  get<T>(key: string): Promise<T | undefined>;
  put(key: string, value: unknown): Promise<void>;
  deleteAll(): Promise<void>;
}
/** One counter for the whole site. Yesterday's counts are deleted with the first call of a day. */
export class Quota {
  private storage: Storage;
  constructor(state: { storage: Storage }) {
    this.storage = state.storage;
  }
  async fetch(request: Request | string): Promise<Response> {
    const q = new URL(typeof request === 'string' ? request : request.url).searchParams;
    if ((await this.storage.get<string>('day')) !== q.get('day')) {
      await this.storage.deleteAll();
      await this.storage.put('day', q.get('day'));
    }
    const who = `who:${q.get('who')}`;
    const [mine, all] = [(await this.storage.get<number>(who)) ?? 0, (await this.storage.get<number>('all')) ?? 0];
    if (all >= Number(q.get('all'))) return new Response('today');
    if (mine >= Number(q.get('mine'))) return new Response('mine');
    await this.storage.put(who, mine + 1);
    await this.storage.put('all', all + 1);
    return new Response('ok');
  }
}
